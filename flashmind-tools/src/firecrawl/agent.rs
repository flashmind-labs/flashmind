//! Firecrawl v2 autonomous web research and extraction agent (`/agent`).

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use super::client::{FirecrawlApi, PollOutcome, Tags, insert_opt, pretty_capped};

/// Autonomous multi-page web research and structured extraction via `/v2/agent`.
pub struct FirecrawlAgentTool {
    api: FirecrawlApi,
}

impl FirecrawlAgentTool {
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

fn default_agent_action() -> String {
    "run".to_owned()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AgentArgs {
    #[serde(default = "default_agent_action")]
    action: String,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    urls: Option<Vec<String>>,
    #[serde(default)]
    schema: Option<Value>,
    #[serde(default)]
    max_credits: Option<f64>,
    #[serde(default)]
    strict_constrain_to_urls: Option<bool>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    effort: Option<String>,
    #[serde(default)]
    thread_id: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    location: Option<Value>,
    #[serde(default)]
    safe: Option<bool>,
    #[serde(default)]
    zero_data_retention: Option<bool>,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    snapshot_id: Option<String>,
    #[serde(default)]
    before: Option<String>,
}

#[derive(Deserialize)]
struct AgentStartResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    id: String,
    #[serde(rename = "threadId", default)]
    thread_id: Option<String>,
}

#[derive(Deserialize)]
struct AgentStatusResponse {
    #[serde(default)]
    status: String,
    #[serde(default)]
    data: Option<Value>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(rename = "creditsUsed", default)]
    credits_used: Option<f64>,
    #[serde(rename = "threadId", default)]
    thread_id: Option<String>,
    #[serde(rename = "stopReason", default)]
    stop_reason: Option<String>,
}

#[async_trait]
impl Tool for FirecrawlAgentTool {
    fn name(&self) -> &str {
        "firecrawl_agent"
    }

    fn description(&self) -> &str {
        "Run Firecrawl's autonomous web agent (/v2/agent) to navigate sites and extract structured data from complex sources. Defaults to action='run' (submit and wait); also supports start, status, cancel, list, trace, and snapshot."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run", "start", "status", "cancel", "list", "trace", "snapshot"],
                    "description": "Operation to perform (default: 'run')"
                },
                "prompt": { "type": "string", "description": "Natural language extraction or research task (required for run/start)" },
                "urls": { "type": "array", "items": { "type": "string" }, "description": "Optional starting or constraining URLs" },
                "schema": { "type": "object", "description": "Optional JSON Schema for the extracted output" },
                "max_credits": { "type": "number", "description": "Optional credit budget cap" },
                "strict_constrain_to_urls": { "type": "boolean", "description": "Restrict agent navigation strictly to the provided URLs" },
                "model": { "type": "string", "enum": ["spark-2", "spark-1-mini", "spark-1-pro"], "description": "Agent model (default: spark-2)" },
                "effort": { "type": "string", "enum": ["low", "medium", "high"], "description": "Reasoning/exploration effort" },
                "thread_id": { "type": "string", "description": "Continue a previous agent conversation thread" },
                "mode": { "type": "string", "enum": ["extract", "chat"], "description": "Agent mode (default: extract)" },
                "location": { "type": "object", "description": "Geo-location settings ({country, languages})" },
                "safe": { "type": "boolean", "description": "Enable SafeSearch filtering" },
                "zero_data_retention": { "type": "boolean", "description": "Enable zero data retention" },
                "job_id": { "type": "string", "description": "Agent job ID (required for status, cancel, trace, snapshot)" },
                "snapshot_id": { "type": "string", "description": "Snapshot ID (required for snapshot)" },
                "before": { "type": "string", "description": "Pagination cursor for list" }
            }
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        Some(180)
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: AgentArgs = ctx.parse_args(self.name())?;
        let tags = Tags {
            error: "firecrawl_agent",
            log: "firecrawl_agent",
        };

        match args.action.as_str() {
            "run" | "start" => {
                let prompt = args.prompt.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_agent: 'prompt' is required for {}", args.action)
                })?;
                let mut body = Map::new();
                body.insert("prompt".into(), json!(prompt));
                insert_opt(&mut body, "urls", args.urls);
                insert_opt(&mut body, "schema", args.schema);
                insert_opt(&mut body, "maxCredits", args.max_credits);
                insert_opt(
                    &mut body,
                    "strictConstrainToURLs",
                    args.strict_constrain_to_urls,
                );
                insert_opt(&mut body, "model", args.model);
                insert_opt(&mut body, "effort", args.effort);
                insert_opt(&mut body, "threadId", args.thread_id);
                insert_opt(&mut body, "mode", args.mode);
                insert_opt(&mut body, "location", args.location);
                insert_opt(&mut body, "safe", args.safe);
                insert_opt(&mut body, "zeroDataRetention", args.zero_data_retention);

                let body_text = match self
                    .api
                    .post("/agent", &Value::Object(body), tags, "POST /agent".into())
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                };

                let start: AgentStartResponse = serde_json::from_str(&body_text)
                    .map_err(|e| anyhow::anyhow!("firecrawl_agent: {e}"))?;
                if !start.success || start.id.is_empty() {
                    return Ok(ToolResult::failure(
                        ctx.tool_call_id,
                        "Firecrawl did not start the agent job.",
                    ));
                }

                if args.action == "start" {
                    return Ok(ToolResult::success(
                        ctx.tool_call_id,
                        serde_json::to_string_pretty(&json!({
                            "job_id": start.id,
                            "thread_id": start.thread_id,
                            "status": "processing"
                        }))?,
                    ));
                }

                match self
                    .api
                    .poll(
                        "/agent",
                        &start.id,
                        tags,
                        ctx.cancel_token(),
                        |r: &AgentStatusResponse| &r.status,
                    )
                    .await?
                {
                    PollOutcome::Completed(resp) => {
                        let out = format_agent_result(&start.id, &resp);
                        Ok(ToolResult::success(ctx.tool_call_id, out))
                    }
                    PollOutcome::Failed(resp) => {
                        let reason = resp
                            .error
                            .or(resp.message)
                            .unwrap_or_else(|| "Agent job failed.".into());
                        Ok(ToolResult::failure(
                            ctx.tool_call_id,
                            format!("Agent job {} failed: {reason}", start.id),
                        ))
                    }
                    PollOutcome::TimedOut => Ok(ToolResult::failure(
                        ctx.tool_call_id,
                        format!(
                            "Agent job {} is still running after 120s. Check later with firecrawl_agent(action=\"status\", job_id=\"{}\") or cancel it.",
                            start.id, start.id
                        ),
                    )),
                    PollOutcome::Cancelled => {
                        self.api.cancel_best_effort("/agent", &start.id, tags).await;
                        Ok(ToolResult::failure(
                            ctx.tool_call_id,
                            format!("Agent job {} was cancelled.", start.id),
                        ))
                    }
                }
            }
            "status" => {
                let id = require_job_id(args.job_id, "status")?;
                let path = format!("/agent/{id}");
                let body_text = match self
                    .api
                    .get(&path, &[], tags, format!("GET {path}"))
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                };
                let val: Value = serde_json::from_str(&body_text)
                    .map_err(|e| anyhow::anyhow!("firecrawl_agent: {e}"))?;
                Ok(ToolResult::success(ctx.tool_call_id, pretty_capped(&val)))
            }
            "cancel" => {
                let id = require_job_id(args.job_id, "cancel")?;
                let path = format!("/agent/{id}");
                let body_text = match self
                    .api
                    .delete(&path, tags, format!("DELETE {path}"))
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                };
                Ok(ToolResult::success(ctx.tool_call_id, body_text))
            }
            "list" => {
                let mut query = Vec::new();
                if let Some(before) = args.before {
                    query.push(("before", before));
                }
                let body_text = match self
                    .api
                    .get("/agent", &query, tags, "GET /agent".into())
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                };
                let val: Value = serde_json::from_str(&body_text)
                    .map_err(|e| anyhow::anyhow!("firecrawl_agent: {e}"))?;
                Ok(ToolResult::success(ctx.tool_call_id, pretty_capped(&val)))
            }
            "trace" => {
                let id = require_job_id(args.job_id, "trace")?;
                let path = format!("/agent/{id}/trace");
                let body_text = match self
                    .api
                    .get(&path, &[], tags, format!("GET {path}"))
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                };
                let val: Value = serde_json::from_str(&body_text)
                    .map_err(|e| anyhow::anyhow!("firecrawl_agent: {e}"))?;
                Ok(ToolResult::success(ctx.tool_call_id, pretty_capped(&val)))
            }
            "snapshot" => {
                let id = require_job_id(args.job_id, "snapshot")?;
                let snap = args.snapshot_id.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_agent: 'snapshot_id' is required for snapshot")
                })?;
                let path = format!("/agent/{id}/snapshots/{snap}");
                let body_text = match self
                    .api
                    .get(&path, &[], tags, format!("GET {path}"))
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                };
                let val: Value = serde_json::from_str(&body_text)
                    .map_err(|e| anyhow::anyhow!("firecrawl_agent: {e}"))?;
                Ok(ToolResult::success(ctx.tool_call_id, pretty_capped(&val)))
            }
            other => anyhow::bail!("firecrawl_agent: unsupported action '{other}'"),
        }
    }

    fn humanize(&self, args: &Value) -> String {
        let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("run");
        if let Some(prompt) = args.get("prompt").and_then(|v| v.as_str()) {
            let short: String = prompt.chars().take(60).collect();
            format!("Running Firecrawl agent: {short}")
        } else {
            format!("Firecrawl agent ({action})")
        }
    }
}

fn require_job_id(job_id: Option<String>, action: &str) -> anyhow::Result<String> {
    job_id.ok_or_else(|| anyhow::anyhow!("firecrawl_agent: 'job_id' is required for {action}"))
}

fn format_agent_result(job_id: &str, resp: &AgentStatusResponse) -> String {
    let mut out = format!("# Firecrawl Agent Result (job: {job_id})\n\n");
    if let Some(ref thread_id) = resp.thread_id {
        out.push_str(&format!("**Thread ID:** {thread_id}\n"));
    }
    if let Some(credits) = resp.credits_used {
        out.push_str(&format!("**Credits used:** {credits}\n"));
    }
    if let Some(ref reason) = resp.stop_reason {
        out.push_str(&format!("**Stop reason:** {reason}\n"));
    }
    if let Some(ref msg) = resp.message {
        out.push_str(&format!("\n{msg}\n"));
    }
    if let Some(ref data) = resp.data {
        out.push_str(&format!("\n```json\n{}\n```\n", pretty_capped(data)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firecrawl::client::test_support::MockServer;

    #[test]
    fn agent_args_rejects_unknown_fields() {
        let err = serde_json::from_value::<AgentArgs>(json!({"bogus": 1}))
            .err()
            .unwrap();
        assert!(err.to_string().contains("unknown field `bogus`"));
    }

    #[tokio::test]
    async fn agent_run_submits_and_polls_to_completion() {
        let server = MockServer::start(vec![
            (
                200,
                json!({"success": true, "id": "ag-1", "threadId": "th-1"}).to_string(),
            ),
            (
                200,
                json!({"success": true, "status": "processing"}).to_string(),
            ),
            (
                200,
                json!({
                    "success": true,
                    "status": "completed",
                    "threadId": "th-1",
                    "creditsUsed": 12,
                    "data": {"founder": "Ada"}
                })
                .to_string(),
            ),
        ])
        .await;

        let tool = FirecrawlAgentTool::with_base_url("key".into(), server.base_url);
        let res = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({"prompt": "Find the founder", "model": "spark-2", "effort": "low"}),
        )
        .await
        .unwrap();

        assert!(res.is_success(), "{}", res.output());
        assert!(res.output().contains("ag-1"));
        assert!(res.output().contains("Ada"));
        let reqs = server.requests.lock().unwrap();
        assert_eq!(reqs[0].path, "/agent");
        assert_eq!(reqs[1].path, "/agent/ag-1");
    }

    #[tokio::test]
    async fn agent_cancel_calls_delete() {
        let server = MockServer::start(vec![(200, json!({"success": true}).to_string())]).await;
        let tool = FirecrawlAgentTool::with_base_url("key".into(), server.base_url);
        let res =
            crate::tests::execute_tool(&tool, "c1", json!({"action": "cancel", "job_id": "ag-9"}))
                .await
                .unwrap();
        assert!(res.is_success());
        let reqs = server.requests.lock().unwrap();
        assert_eq!(reqs[0].method, "DELETE");
        assert_eq!(reqs[0].path, "/agent/ag-9");
    }
}
