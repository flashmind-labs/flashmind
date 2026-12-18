//! Firecrawl v2 account, queue, activity, active crawls, and job feedback endpoints.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use super::client::{FirecrawlApi, Tags, insert_opt, pretty_capped};

/// Account metrics, active jobs, and job feedback for Firecrawl v2.
pub struct FirecrawlAccountTool {
    api: FirecrawlApi,
}

impl FirecrawlAccountTool {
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
struct AccountArgs {
    action: String,
    #[serde(default)]
    by_api_key: Option<bool>,
    #[serde(default)]
    endpoint: Option<String>,
    #[serde(default)]
    limit: Option<u64>,
    #[serde(default)]
    cursor: Option<String>,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    rating: Option<String>,
    #[serde(default)]
    issues: Option<Vec<String>>,
    #[serde(default)]
    tags: Option<Vec<String>>,
    #[serde(default)]
    note: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    valuable_sources: Option<Vec<String>>,
    #[serde(default)]
    missing_content: Option<Vec<String>>,
    #[serde(default)]
    query_suggestions: Option<String>,
}

#[async_trait]
impl Tool for FirecrawlAccountTool {
    fn name(&self) -> &str {
        "firecrawl_account"
    }

    fn description(&self) -> &str {
        "Inspect Firecrawl account credits, historical credit usage, scrape queue status, recent API activity, or active crawls, and submit job or search feedback."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "credit_usage",
                        "credit_usage_historical",
                        "queue_status",
                        "activity",
                        "active_crawls",
                        "feedback",
                        "search_feedback"
                    ],
                    "description": "Account or feedback action"
                },
                "by_api_key": { "type": "boolean", "description": "Break down historical credit usage by API key" },
                "endpoint": { "type": "string", "description": "Filter activity by endpoint" },
                "limit": { "type": "integer", "description": "Max activity items to return" },
                "cursor": { "type": "string", "description": "Pagination cursor for activity" },
                "job_id": { "type": "string", "description": "Job ID (required for feedback and search_feedback)" },
                "rating": { "type": "string", "enum": ["good", "partial", "bad"], "description": "Quality rating for feedback/search_feedback" },
                "issues": { "type": "array", "items": { "type": "string" }, "description": "Issue codes for feedback" },
                "tags": { "type": "array", "items": { "type": "string" }, "description": "Short tags for feedback" },
                "note": { "type": "string", "description": "Short note for feedback" },
                "url": { "type": "string", "description": "URL associated with feedback" },
                "valuable_sources": { "type": "array", "items": { "type": "string" }, "description": "Valuable source URLs for search_feedback" },
                "missing_content": { "type": "array", "items": { "type": "string" }, "description": "Missing content notes for feedback" },
                "query_suggestions": { "type": "string", "description": "Query suggestion for search_feedback" }
            },
            "required": ["action"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: AccountArgs = ctx.parse_args(self.name())?;
        let tags = Tags {
            error: "firecrawl_account",
            log: "firecrawl_account",
        };

        let body_text = match args.action.as_str() {
            "credit_usage" => match self
                .api
                .get(
                    "/team/credit-usage",
                    &[],
                    tags,
                    "GET /team/credit-usage".into(),
                )
                .await?
            {
                Ok(text) => text,
                Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
            },
            "credit_usage_historical" => {
                let mut query = Vec::new();
                if let Some(by_key) = args.by_api_key {
                    query.push(("byApiKey", by_key.to_string()));
                }
                match self
                    .api
                    .get(
                        "/team/credit-usage/historical",
                        &query,
                        tags,
                        "GET /team/credit-usage/historical".into(),
                    )
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            "queue_status" => match self
                .api
                .get(
                    "/team/queue-status",
                    &[],
                    tags,
                    "GET /team/queue-status".into(),
                )
                .await?
            {
                Ok(text) => text,
                Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
            },
            "activity" => {
                let mut query = Vec::new();
                if let Some(ep) = args.endpoint {
                    query.push(("endpoint", ep));
                }
                if let Some(limit) = args.limit {
                    query.push(("limit", limit.to_string()));
                }
                if let Some(cursor) = args.cursor {
                    query.push(("cursor", cursor));
                }
                match self
                    .api
                    .get("/team/activity", &query, tags, "GET /team/activity".into())
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            "active_crawls" => match self
                .api
                .get("/crawl/active", &[], tags, "GET /crawl/active".into())
                .await?
            {
                Ok(text) => text,
                Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
            },
            "feedback" => {
                let mut body = Map::new();
                insert_opt(&mut body, "endpoint", args.endpoint);
                insert_opt(&mut body, "jobId", args.job_id);
                insert_opt(&mut body, "rating", args.rating);
                insert_opt(&mut body, "issues", args.issues);
                insert_opt(&mut body, "tags", args.tags);
                insert_opt(&mut body, "note", args.note);
                insert_opt(&mut body, "url", args.url);
                insert_opt(&mut body, "missingContent", args.missing_content);
                match self
                    .api
                    .post(
                        "/feedback",
                        &Value::Object(body),
                        tags,
                        "POST /feedback".into(),
                    )
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            "search_feedback" => {
                let job_id = args.job_id.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_account: 'job_id' is required for search_feedback")
                })?;
                let rating = args.rating.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_account: 'rating' is required for search_feedback")
                })?;
                let mut body = Map::new();
                body.insert("rating".into(), json!(rating));
                insert_opt(&mut body, "valuableSources", args.valuable_sources);
                insert_opt(&mut body, "missingContent", args.missing_content);
                insert_opt(&mut body, "querySuggestions", args.query_suggestions);
                let path = format!("/search/{job_id}/feedback");
                match self
                    .api
                    .post(&path, &Value::Object(body), tags, format!("POST {path}"))
                    .await?
                {
                    Ok(text) => text,
                    Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
                }
            }
            other => anyhow::bail!("firecrawl_account: unsupported action '{other}'"),
        };

        let val: Value = serde_json::from_str(&body_text)
            .map_err(|e| anyhow::anyhow!("firecrawl_account: {e}"))?;
        Ok(ToolResult::success(ctx.tool_call_id, pretty_capped(&val)))
    }

    fn humanize(&self, args: &Value) -> String {
        let action = args
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("account");
        format!("Firecrawl account ({action})")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firecrawl::client::test_support::MockServer;

    #[test]
    fn account_args_rejects_unknown_fields() {
        let err =
            serde_json::from_value::<AccountArgs>(json!({"action": "credit_usage", "nope": 1}))
                .err()
                .unwrap();
        assert!(err.to_string().contains("unknown field `nope`"));
    }

    #[tokio::test]
    async fn account_tool_queries_credits_queue_and_feedback() {
        let server = MockServer::start(vec![
            (
                200,
                json!({"success": true, "data": {"remainingCredits": 5000}}).to_string(),
            ),
            (
                200,
                json!({"success": true, "jobsInQueue": 2, "maxConcurrency": 10}).to_string(),
            ),
            (200, json!({"success": true}).to_string()),
        ])
        .await;

        let tool = FirecrawlAccountTool::with_base_url("key".into(), server.base_url);

        let r1 = crate::tests::execute_tool(&tool, "c1", json!({"action": "credit_usage"}))
            .await
            .unwrap();
        assert!(r1.is_success());
        assert!(r1.output().contains("5000"));

        let r2 = crate::tests::execute_tool(&tool, "c2", json!({"action": "queue_status"}))
            .await
            .unwrap();
        assert!(r2.is_success());
        assert!(r2.output().contains("jobsInQueue"));

        let r3 = crate::tests::execute_tool(
            &tool,
            "c3",
            json!({"action": "search_feedback", "job_id": "s-1", "rating": "good"}),
        )
        .await
        .unwrap();
        assert!(r3.is_success());

        let reqs = server.requests.lock().unwrap();
        assert_eq!(reqs[0].path, "/team/credit-usage");
        assert_eq!(reqs[1].path, "/team/queue-status");
        assert_eq!(
            (reqs[2].method.as_str(), reqs[2].path.as_str()),
            ("POST", "/search/s-1/feedback")
        );
    }
}
