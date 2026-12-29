//! Firecrawl v2 local document parsing tool (`POST /v2/parse`, `GET /v2/parse/formats`).

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, bail};
use async_trait::async_trait;
use reqwest::Method;
use reqwest::multipart::{Form, Part};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::io::AsyncReadExt;

use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use crate::file_ops::resolve_shareable;
use crate::protected::ProtectedPaths;

use super::client::{
    FirecrawlApi, REQUEST_MARGIN, REQUEST_TIMEOUT, ScrapeData, Tags, deserialize_format_list,
    insert_opt, normalize_scrape_formats, pretty_capped, render_scrape_data,
};

/// Upper bound on local file uploads to `/v2/parse`.
const MAX_PARSE_BYTES: u64 = 50 * 1024 * 1024;

/// Parses local documents (PDF, DOCX, XLSX, PPTX, HTML, CSV, EPUB, etc.) via Firecrawl `/v2/parse`.
pub struct FirecrawlParseTool {
    api: FirecrawlApi,
    /// Files it must not upload.
    protected: Arc<ProtectedPaths>,
}

impl FirecrawlParseTool {
    pub fn new(api_key: String, protected: Arc<ProtectedPaths>) -> Self {
        Self {
            api: FirecrawlApi::new(api_key),
            protected,
        }
    }
}

fn default_parse_action() -> String {
    "parse".to_owned()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ParseArgs {
    #[serde(default = "default_parse_action")]
    action: String,
    file_path: Option<String>,
    #[serde(default, deserialize_with = "deserialize_format_list")]
    formats: Option<Vec<Value>>,
    only_main_content: Option<bool>,
    parsers: Option<Vec<Value>>,
    check_prompt_injection: Option<bool>,
    redact_pii: Option<Value>,
    zero_data_retention: Option<bool>,
    timeout: Option<u64>,
}

#[derive(Deserialize)]
struct ParseResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    data: ScrapeData,
    warning: Option<String>,
}

#[async_trait]
impl Tool for FirecrawlParseTool {
    fn name(&self) -> &str {
        "firecrawl_parse"
    }

    fn description(&self) -> &str {
        "Upload and parse a local file (PDF, DOCX, XLSX, PPTX, HTML, CSV, EPUB, RTF, ODT/ODS/ODP) into clean markdown or JSON using Firecrawl v2 /parse. Use action='formats' to list supported formats."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["parse", "formats"],
                    "description": "Operation to perform (default: 'parse')"
                },
                "file_path": { "type": "string", "description": "Path to the local file to parse (required for action='parse')" },
                "formats": {
                    "type": "array",
                    "description": "Output formats (default: ['markdown']; supports html, rawHtml, links, summary, json, question)"
                },
                "only_main_content": { "type": "boolean", "description": "Strip boilerplate (default: true)" },
                "parsers": { "type": "array", "description": "Parser options (e.g., PDF parser mode)" },
                "check_prompt_injection": { "type": "boolean", "description": "Scan parsed content for prompt injection before LLM formats" },
                "redact_pii": { "description": "Boolean or object to redact PII from markdown" },
                "zero_data_retention": { "type": "boolean", "description": "Enable zero data retention for this parse" },
                "timeout": { "type": "integer", "description": "Timeout in milliseconds (default: 30000, max: 300000)" }
            }
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ParseArgs = ctx.parse_args(self.name())?;
        let tags = Tags::new("firecrawl_parse");

        if args.action == "formats" {
            let body_text = match self.api.get("/parse/formats", &[], tags).await? {
                Ok(text) => text,
                Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
            };
            let val: Value = serde_json::from_str(&body_text)
                .map_err(|e| anyhow::anyhow!("firecrawl_parse: {e}"))?;
            return Ok(ToolResult::success(ctx.tool_call_id, pretty_capped(&val)));
        }

        anyhow::ensure!(
            args.action == "parse",
            "firecrawl_parse: unsupported action '{}'",
            args.action
        );

        let file_path = args.file_path.ok_or_else(|| {
            anyhow::anyhow!("firecrawl_parse: 'file_path' is required for action='parse'")
        })?;
        let path = resolve_shareable(&self.protected, &file_path, ctx.working_dir)
            .context("firecrawl_parse")?;

        let file = tokio::fs::File::open(&path)
            .await
            .with_context(|| format!("firecrawl_parse: cannot open {}", path.display()))?;
        let mut bytes = Vec::new();
        file.take(MAX_PARSE_BYTES + 1)
            .read_to_end(&mut bytes)
            .await
            .with_context(|| format!("firecrawl_parse: cannot read {}", path.display()))?;
        if u64::try_from(bytes.len())? > MAX_PARSE_BYTES {
            bail!(
                "firecrawl_parse: {} exceeds the {} MB upload limit",
                path.display(),
                MAX_PARSE_BYTES / (1024 * 1024)
            );
        }
        if bytes.is_empty() {
            bail!("firecrawl_parse: {} is empty", path.display());
        }

        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("upload")
            .to_owned();

        let timeout_ms = args.timeout.unwrap_or(30_000).clamp(1_000, 300_000);
        let wait = (Duration::from_millis(timeout_ms) + REQUEST_MARGIN).max(REQUEST_TIMEOUT);

        let mut options = Map::new();
        if let Some(ref fmts) = args.formats {
            let normalized = normalize_scrape_formats(Some(fmts))?;
            options.insert("formats".into(), Value::Array(normalized));
        }
        insert_opt(&mut options, "onlyMainContent", args.only_main_content);
        insert_opt(&mut options, "parsers", args.parsers);
        insert_opt(
            &mut options,
            "checkPromptInjection",
            args.check_prompt_injection,
        );
        insert_opt(&mut options, "redactPII", args.redact_pii);
        insert_opt(&mut options, "zeroDataRetention", args.zero_data_retention);
        options.insert("timeout".into(), json!(timeout_ms));

        let file_part = Part::bytes(bytes).file_name(filename.clone());
        let mut form = Form::new().part("file", file_part);
        if !options.is_empty() {
            let options_json = serde_json::to_string(&Value::Object(options))?;
            let options_part = Part::text(options_json)
                .mime_str("application/json")
                .context("firecrawl_parse: invalid options mime")?;
            form = form.part("options", options_part);
        }

        let detail = format!("POST /parse file={filename}");
        let body_text = match self
            .api
            .send(
                self.api.request(Method::POST, "/parse").multipart(form),
                wait,
                tags,
                detail,
            )
            .await?
        {
            Ok(text) => text,
            Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
        };

        let resp: ParseResponse = serde_json::from_str(&body_text)
            .map_err(|e| anyhow::anyhow!("firecrawl_parse: {e}"))?;
        if !resp.success {
            let msg = resp
                .data
                .warning
                .or(resp.warning)
                .unwrap_or_else(|| "File parse failed.".into());
            return Ok(ToolResult::failure(ctx.tool_call_id, msg));
        }

        let output = render_scrape_data(&resp.data, Some(&file_path), resp.warning.as_deref());
        Ok(ToolResult::success(ctx.tool_call_id, output))
    }

    fn humanize(&self, args: &Value) -> String {
        if let Some(path) = args.get("file_path").and_then(|v| v.as_str()) {
            format!("Parsing local file: {path}")
        } else {
            "Listing Firecrawl parse formats".into()
        }
    }
}

#[cfg(test)]
mod tests {
    use tokio_util::sync::CancellationToken;

    use super::*;
    use crate::firecrawl::client::test_support::MockServer;

    #[test]
    fn parse_args_rejects_unknown_fields() {
        let err = serde_json::from_value::<ParseArgs>(json!({"unknown": true}))
            .err()
            .unwrap();
        assert!(err.to_string().contains("unknown field `unknown`"));
    }

    #[tokio::test]
    async fn parse_uploads_local_file_and_lists_formats() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("sample.html");
        std::fs::write(&file, "<html><body><h1>Report</h1></body></html>").unwrap();

        let server = MockServer::start(vec![
            (
                200,
                json!({
                    "success": true,
                    "data": {
                        "markdown": "# Report",
                        "metadata": {"title": "Report"}
                    }
                })
                .to_string(),
            ),
            (
                200,
                json!({"success": true, "data": {"extensions": [".pdf", ".docx"]}}).to_string(),
            ),
        ])
        .await;

        let tool = FirecrawlParseTool {
            api: FirecrawlApi::with_base_url("key".into(), server.base_url),
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };
        let cancel = CancellationToken::new();
        let cwd = dir.path().to_path_buf();
        let r1 = tool
            .execute(ToolContext::new(
                "c1",
                json!({"file_path": "sample.html"}),
                Some(&cwd),
                &cancel,
            ))
            .await
            .unwrap();
        assert!(r1.is_success(), "{}", r1.output());
        assert!(r1.output().contains("# Report"));

        std::fs::write(dir.path().join(".env"), "KEY=value").unwrap();
        let refused = tool
            .execute(ToolContext::new(
                "c3",
                json!({"file_path": ".env"}),
                Some(&cwd),
                &cancel,
            ))
            .await
            .unwrap_err();
        assert!(format!("{refused:#}").contains("protected"), "{refused:#}");

        let r2 = crate::tests::execute_tool(&tool, "c2", json!({"action": "formats"}))
            .await
            .unwrap();
        assert!(r2.is_success());
        assert!(r2.output().contains(".pdf"));

        let reqs = server.requests.lock().unwrap();
        assert_eq!(
            (reqs[0].method.as_str(), reqs[0].path.as_str()),
            ("POST", "/parse")
        );
        assert!(reqs[0].body.contains("sample.html"));
        assert!(reqs[0].body.contains("<h1>Report</h1>"));
        assert_eq!(
            (reqs[1].method.as_str(), reqs[1].path.as_str()),
            ("GET", "/parse/formats")
        );
    }
}
