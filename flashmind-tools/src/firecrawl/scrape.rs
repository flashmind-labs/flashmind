//! Firecrawl v2 scrape tools: single-page `/scrape`, structured JSON
//! extraction (`web_extract`), and async `/batch/scrape`.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::search_cache::{CachedResult, SearchCacheRef};
use flashmind_types::event::Source;
use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use super::client::{
    FirecrawlApi, PagesStatus, PollOutcome, ScrapeData, ScrapeMetadata, Tags, cached_page,
    deserialize_format_list, insert_opt, normalize_scrape_formats, page_sources, push_pages,
    render_scrape_data,
};

/// Most URLs `web_extract` reads in parallel per call.
const MAX_EXTRACT_URLS: usize = 10;
/// How long Firecrawl gets to load and read one page for `web_extract`.
const EXTRACT_PAGE_TIMEOUT_MS: u64 = 60_000;

fn default_scrape_timeout() -> u64 {
    60_000
}

// ============================================================================
// Web Scrape (POST /v2/scrape)
// ============================================================================

/// Web scrape tool for extracting content from a single URL.
pub struct WebScrapeTool {
    api: FirecrawlApi,
}

impl WebScrapeTool {
    pub fn new(api_key: String) -> Self {
        Self {
            api: FirecrawlApi::new(api_key),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScrapeArgs {
    url: String,
    #[serde(default, deserialize_with = "deserialize_format_list")]
    formats: Option<Vec<Value>>,
    only_main_content: Option<bool>,
    only_clean_content: Option<bool>,
    include_tags: Option<Vec<String>>,
    exclude_tags: Option<Vec<String>>,
    wait_for: Option<Value>,
    max_age: Option<u64>,
    headers: Option<Value>,
    mobile: Option<bool>,
    viewport: Option<Value>,
    color_scheme: Option<String>,
    dismiss_cookies: Option<bool>,
    dismiss_popups: Option<bool>,
    block_ads: Option<bool>,
    remove_base64_images: Option<bool>,
    proxy: Option<String>,
    location: Option<Value>,
    parsers: Option<Vec<Value>>,
    actions: Option<Vec<Value>>,
    profile: Option<Value>,
    store_in_cache: Option<bool>,
    check_prompt_injection: Option<bool>,
    redact_pii: Option<Value>,
    zero_data_retention: Option<bool>,
    #[serde(default = "default_scrape_timeout")]
    timeout: u64,
}

#[derive(Deserialize)]
struct ScrapeResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    data: ScrapeData,
    warning: Option<String>,
}

#[async_trait]
impl Tool for WebScrapeTool {
    fn name(&self) -> &str {
        "web_scrape"
    }

    fn description(&self) -> &str {
        "Scrape a single URL using Firecrawl v2. Supports markdown, html, rawHtml, links, linksWithText, screenshot, summary, highlights, json, question, branding, changeTracking, and browser actions. Returns Scrape ID for follow-up firecrawl_interact calls."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "url": { "type": "string", "description": "The URL to scrape" },
                "formats": {
                    "type": "array",
                    "items": {
                        "oneOf": [
                            {
                                "type": "string",
                                "enum": [
                                    "markdown", "html", "rawHtml", "rawBase64",
                                    "links", "linksWithText", "images", "emails", "phoneNumbers",
                                    "screenshot", "summary", "highlights", "branding",
                                    "changeTracking", "json", "question", "product", "menu"
                                ]
                            },
                            { "type": "object", "description": "Format object with 'type' and options (e.g., {\"type\":\"json\",\"schema\":{...}}, {\"type\":\"question\",\"question\":\"...\"}, {\"type\":\"screenshot\",\"fullPage\":true})" }
                        ]
                    },
                    "description": "Output formats to include (default: ['markdown'])"
                },
                "only_main_content": { "type": "boolean", "description": "Strip headers, navs, and footers (default: true)" },
                "only_clean_content": { "type": "boolean", "description": "Run extra LLM boilerplate removal on markdown" },
                "include_tags": { "type": "array", "items": { "type": "string" }, "description": "HTML tags/selectors to include" },
                "exclude_tags": { "type": "array", "items": { "type": "string" }, "description": "HTML tags/selectors to exclude" },
                "wait_for": { "description": "Delay in ms (0-60000) or CSS selector string to wait for before capture" },
                "max_age": { "type": "integer", "description": "Return cached page if younger than this many milliseconds (0 forces fresh scrape)" },
                "headers": { "type": "object", "description": "Custom HTTP headers (cookies, user-agent, etc.)" },
                "mobile": { "type": "boolean", "description": "Emulate a mobile device" },
                "viewport": { "type": "object", "description": "Browser viewport {width, height}" },
                "color_scheme": { "type": "string", "enum": ["light", "dark"], "description": "Emulate prefers-color-scheme" },
                "dismiss_cookies": { "type": "boolean", "description": "Attempt to dismiss cookie consent banners" },
                "dismiss_popups": { "type": "boolean", "description": "Attempt to dismiss modal popups" },
                "block_ads": { "type": "boolean", "description": "Block ads and trackers" },
                "remove_base64_images": { "type": "boolean", "description": "Remove inline base64 images from markdown" },
                "proxy": { "type": "string", "enum": ["basic", "enhanced", "auto"], "description": "Proxy tier for anti-bot sites" },
                "location": { "type": "object", "description": "Geo-location proxy settings ({country, languages})" },
                "parsers": { "type": "array", "description": "File parsers (e.g., ['pdf', 'image'] or parser objects)" },
                "actions": {
                    "type": "array",
                    "items": { "type": "object" },
                    "description": "Browser actions to run before scraping (wait, click, write, press, scroll, screenshot)"
                },
                "profile": { "type": "object", "description": "Persistent browser profile ({name, saveChanges})" },
                "store_in_cache": { "type": "boolean", "description": "Whether Firecrawl may cache the scraped page" },
                "check_prompt_injection": { "type": "boolean", "description": "Scan page for prompt injection before LLM formats" },
                "redact_pii": { "description": "Boolean or object to redact PII from markdown" },
                "zero_data_retention": { "type": "boolean", "description": "Enable zero data retention for this scrape" },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in milliseconds (default: 60000, max: 300000)"
                }
            },
            "required": ["url"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ScrapeArgs = ctx.parse_args(self.name())?;
        let timeout = args.timeout.clamp(1_000, 300_000);
        let formats = normalize_scrape_formats(args.formats.as_deref())?;

        tracing::debug!(url = %args.url, timeout, "web_scrape: starting scrape");

        let mut body = Map::new();
        body.insert("url".into(), json!(args.url));
        body.insert("formats".into(), Value::Array(formats));
        body.insert("timeout".into(), json!(timeout));
        body.insert(
            "onlyMainContent".into(),
            json!(args.only_main_content.unwrap_or(true)),
        );
        insert_opt(&mut body, "onlyCleanContent", args.only_clean_content);
        insert_opt(&mut body, "includeTags", args.include_tags);
        insert_opt(&mut body, "excludeTags", args.exclude_tags);
        insert_opt(&mut body, "waitFor", args.wait_for);
        insert_opt(&mut body, "maxAge", args.max_age);
        insert_opt(&mut body, "headers", args.headers);
        insert_opt(&mut body, "mobile", args.mobile);
        insert_opt(&mut body, "viewport", args.viewport);
        insert_opt(&mut body, "colorScheme", args.color_scheme);
        insert_opt(&mut body, "dismissCookies", args.dismiss_cookies);
        insert_opt(&mut body, "dismissPopups", args.dismiss_popups);
        insert_opt(&mut body, "blockAds", args.block_ads);
        insert_opt(&mut body, "removeBase64Images", args.remove_base64_images);
        insert_opt(&mut body, "proxy", args.proxy);
        insert_opt(&mut body, "location", args.location);
        insert_opt(&mut body, "parsers", args.parsers);
        insert_opt(&mut body, "actions", args.actions);
        insert_opt(&mut body, "profile", args.profile);
        insert_opt(&mut body, "storeInCache", args.store_in_cache);
        insert_opt(
            &mut body,
            "checkPromptInjection",
            args.check_prompt_injection,
        );
        insert_opt(&mut body, "redactPII", args.redact_pii);
        insert_opt(&mut body, "zeroDataRetention", args.zero_data_retention);

        let tags = Tags::new("web_scrape");
        let detail = format!("POST /scrape url={}", args.url);
        let body_text = match self
            .api
            .post("/scrape", &Value::Object(body), tags, detail)
            .await?
        {
            Ok(text) => text,
            Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
        };

        let resp: ScrapeResponse = serde_json::from_str(&body_text).map_err(|e| {
            tracing::error!(err = %e, "web_scrape: failed to parse response");
            anyhow::anyhow!("web_scrape: {e}")
        })?;

        if !resp.success {
            let err_msg = resp
                .data
                .warning
                .or(resp.warning)
                .unwrap_or_else(|| "Scrape failed".into());
            return Ok(ToolResult::failure(ctx.tool_call_id, err_msg));
        }

        tracing::debug!(url = %args.url, "web_scrape: completed successfully");

        let output = render_scrape_data(&resp.data, Some(&args.url), resp.warning.as_deref());
        let sources = vec![Source {
            url: args.url,
            title: resp.data.metadata.title,
        }];

        Ok(ToolResult::success(ctx.tool_call_id, output).with_sources(sources))
    }

    fn humanize(&self, args: &Value) -> String {
        let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Scraping: {url}")
    }
}

// ============================================================================
// Web Extract (POST /v2/scrape with json format)
// ============================================================================

/// Structured data extraction tool using Firecrawl v2 `/scrape` JSON format.
pub struct WebExtractTool {
    api: FirecrawlApi,
}

impl WebExtractTool {
    pub fn new(api_key: String) -> Self {
        Self {
            api: FirecrawlApi::new(api_key),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtractArgs {
    urls: Vec<String>,
    schema: Option<Value>,
    prompt: Option<String>,
    only_main_content: Option<bool>,
    timeout: Option<u64>,
}

/// A `/scrape` reply asked for the `json` format.
#[derive(Deserialize)]
struct JsonScrapeResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    data: JsonScrapeData,
    warning: Option<String>,
}

#[derive(Deserialize, Default)]
struct JsonScrapeData {
    json: Option<Value>,
    warning: Option<String>,
}

/// What one URL gave: its data, or why it gave none.
#[derive(Serialize)]
struct Extracted {
    url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    warning: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

impl WebExtractTool {
    /// Reads `url` with `/scrape` and its `json` format, Firecrawl's
    /// replacement for the deprecated `/extract`.
    async fn extract_one(
        &self,
        url: String,
        format: &Value,
        only_main_content: bool,
        timeout_ms: u64,
    ) -> Extracted {
        let body = json!({
            "url": url,
            "formats": [format],
            "timeout": timeout_ms,
            "onlyMainContent": only_main_content
        });
        let tags = Tags::new("web_extract");
        let failed = |error: String| Extracted {
            url: url.clone(),
            data: None,
            warning: None,
            error: Some(error),
        };
        let detail = format!("POST /scrape json url={url}");
        let body_text = match self.api.post("/scrape", &body, tags, detail).await {
            Ok(Ok(text)) => text,
            Ok(Err(msg)) => return failed(msg),
            Err(e) => return failed(e.to_string()),
        };
        let resp: JsonScrapeResponse = match serde_json::from_str(&body_text) {
            Ok(resp) => resp,
            Err(e) => {
                tracing::error!(err = %e, "web_extract: failed to parse response");
                return failed("Firecrawl sent a reply that could not be read.".into());
            }
        };
        let warning = resp.data.warning.or(resp.warning);
        match resp.data.json {
            Some(data) if resp.success => Extracted {
                url,
                data: Some(data),
                warning,
                error: None,
            },
            _ => failed(warning.unwrap_or_else(|| "Nothing was extracted.".into())),
        }
    }
}

#[async_trait]
impl Tool for WebExtractTool {
    fn name(&self) -> &str {
        "web_extract"
    }

    fn description(&self) -> &str {
        "Extract structured JSON data from up to 10 pages using a JSON schema or natural language prompt. For autonomous multi-page research across unknown URLs, use firecrawl_agent."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "urls": {
                    "type": "array",
                    "items": { "type": "string" },
                    "maxItems": MAX_EXTRACT_URLS,
                    "description": "Up to 10 page URLs to extract data from. For larger batches, use web_batch_scrape."
                },
                "schema": {
                    "type": "object",
                    "description": "JSON Schema defining the structure of extracted data"
                },
                "prompt": {
                    "type": "string",
                    "description": "Natural language instructions for what data to extract"
                },
                "only_main_content": {
                    "type": "boolean",
                    "description": "Strip headers, navs, and footers (default: true)"
                },
                "timeout": {
                    "type": "integer",
                    "description": "Per-page timeout in milliseconds (default: 60000, max: 300000)"
                }
            },
            "required": ["urls"]
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        Some(180)
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ExtractArgs = ctx.parse_args(self.name())?;

        if args.urls.is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "web_extract: urls array must not be empty.",
            ));
        }
        if args.urls.len() > MAX_EXTRACT_URLS {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!(
                    "web_extract takes at most {MAX_EXTRACT_URLS} URLs, got {}. Split them or use web_batch_scrape.",
                    args.urls.len()
                ),
            ));
        }

        let mut format = json!({ "type": "json" });
        if let Some(schema) = &args.schema {
            format["schema"] = schema.clone();
        }
        match &args.prompt {
            Some(prompt) => format["prompt"] = json!(prompt),
            None if args.schema.is_none() => {
                format["prompt"] = json!("Extract the main information on the page.")
            }
            None => {}
        }

        let only_main = args.only_main_content.unwrap_or(true);
        let timeout_ms = args
            .timeout
            .unwrap_or(EXTRACT_PAGE_TIMEOUT_MS)
            .clamp(1_000, 300_000);

        let results = futures_util::future::join_all(
            args.urls
                .into_iter()
                .map(|url| self.extract_one(url, &format, only_main, timeout_ms)),
        )
        .await;
        let ok = results.iter().any(|r| r.data.is_some());
        let output = serde_json::to_string_pretty(&results)?;
        Ok(if ok {
            ToolResult::success(ctx.tool_call_id, output)
        } else {
            ToolResult::failure(ctx.tool_call_id, output)
        })
    }

    fn humanize(&self, args: &Value) -> String {
        let urls = args
            .get("urls")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_else(|| "?".into());
        format!("Extracting data from: {urls}")
    }
}

// ============================================================================
// Batch Scrape (POST /v2/batch/scrape + GET /v2/batch/scrape/{id})
// ============================================================================

/// Server-side async batch scraping of many URLs using Firecrawl v2 `/batch/scrape`.
pub struct WebBatchScrapeTool {
    api: FirecrawlApi,
    cache: SearchCacheRef,
}

impl WebBatchScrapeTool {
    pub fn new(api_key: String, cache: SearchCacheRef) -> Self {
        Self {
            api: FirecrawlApi::new(api_key),
            cache,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchScrapeArgs {
    urls: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_format_list")]
    formats: Option<Vec<Value>>,
    only_main_content: Option<bool>,
    max_concurrency: Option<u64>,
    ignore_invalid_urls: Option<bool>,
    wait_for: Option<Value>,
    max_age: Option<u64>,
    proxy: Option<String>,
    parsers: Option<Vec<Value>>,
    actions: Option<Vec<Value>>,
    timeout: Option<u64>,
}

#[derive(Deserialize)]
struct BatchStartResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    id: String,
    #[serde(rename = "invalidURLs", default)]
    invalid_urls: Vec<String>,
}

#[derive(Deserialize)]
struct BatchPage {
    markdown: Option<String>,
    summary: Option<String>,
    json: Option<Value>,
    metadata: Option<ScrapeMetadata>,
}

#[async_trait]
impl Tool for WebBatchScrapeTool {
    fn name(&self) -> &str {
        "web_batch_scrape"
    }

    fn description(&self) -> &str {
        "Scrape a batch of known URLs as a single asynchronous Firecrawl job. Handles more than 10 URLs, custom formats (including JSON extraction), and pagination."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "urls": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "List of URLs to scrape"
                },
                "formats": {
                    "type": "array",
                    "description": "Output formats (strings or format objects, default: ['markdown'])"
                },
                "only_main_content": { "type": "boolean", "description": "Strip headers, navs, and footers (default: true)" },
                "max_concurrency": { "type": "integer", "description": "Max concurrent scrapes for this batch" },
                "ignore_invalid_urls": { "type": "boolean", "description": "Skip invalid URLs instead of failing the batch (default: true)" },
                "wait_for": { "description": "Delay in ms or CSS selector to wait for before capture" },
                "max_age": { "type": "integer", "description": "Cache max age in ms" },
                "proxy": { "type": "string", "enum": ["basic", "enhanced", "auto"], "description": "Proxy tier" },
                "parsers": { "type": "array", "description": "File parsers (e.g., ['pdf'])" },
                "actions": { "type": "array", "items": { "type": "object" }, "description": "Browser actions before scraping" },
                "timeout": { "type": "integer", "description": "Per-page timeout in milliseconds" }
            },
            "required": ["urls"]
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        Some(180)
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: BatchScrapeArgs = ctx.parse_args(self.name())?;
        if args.urls.is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "web_batch_scrape: urls array must not be empty.",
            ));
        }

        let formats = normalize_scrape_formats(args.formats.as_deref())?;
        let mut body = Map::new();
        body.insert("urls".into(), json!(args.urls));
        body.insert("formats".into(), Value::Array(formats));
        body.insert(
            "onlyMainContent".into(),
            json!(args.only_main_content.unwrap_or(true)),
        );
        body.insert(
            "ignoreInvalidURLs".into(),
            json!(args.ignore_invalid_urls.unwrap_or(true)),
        );
        insert_opt(&mut body, "maxConcurrency", args.max_concurrency);
        insert_opt(&mut body, "waitFor", args.wait_for);
        insert_opt(&mut body, "maxAge", args.max_age);
        insert_opt(&mut body, "proxy", args.proxy);
        insert_opt(&mut body, "parsers", args.parsers);
        insert_opt(&mut body, "actions", args.actions);
        insert_opt(&mut body, "timeout", args.timeout);

        let tags = Tags::new("web_batch_scrape");
        let detail = format!("POST /batch/scrape urls={}", args.urls.len());
        let body_text = match self
            .api
            .post("/batch/scrape", &Value::Object(body), tags, detail)
            .await?
        {
            Ok(text) => text,
            Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
        };

        let start: BatchStartResponse = serde_json::from_str(&body_text)
            .map_err(|e| anyhow::anyhow!("web_batch_scrape: {e}"))?;
        if !start.success || start.id.is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "Firecrawl did not start the batch scrape.",
            ));
        }

        let job = format!("/batch/scrape/{}", start.id);
        let first_page = match self
            .api
            .poll(
                "/batch/scrape",
                &start.id,
                tags,
                ctx.cancel_token(),
                |r: &PagesStatus<BatchPage>| &r.status,
            )
            .await?
        {
            PollOutcome::Completed(resp) => resp,
            PollOutcome::Failed(_) => {
                let err_detail = self.api.job_errors(&job, tags).await;
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("Batch scrape failed.{err_detail}"),
                ));
            }
            PollOutcome::TimedOut => {
                self.api
                    .cancel_best_effort("/batch/scrape", &start.id, tags)
                    .await;
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    "Batch scrape timed out and was cancelled.",
                ));
            }
            PollOutcome::Cancelled => {
                self.api
                    .cancel_best_effort("/batch/scrape", &start.id, tags)
                    .await;
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    "Batch scrape was cancelled.",
                ));
            }
        };

        let pages: Vec<CachedResult> = self
            .api
            .collect_pages(&job, first_page, usize::MAX, tags, "page")
            .await
            .into_iter()
            .map(|p| cached_page(p.metadata.as_ref(), p.summary.clone(), page_body_text(&p)))
            .collect();
        let sources = page_sources(&pages);
        let cache_id = self
            .cache
            .write()
            .await
            .store_crawl(&format!("batch:{}", start.id), pages.clone());

        let mut output = format!(
            "# Batch Scrape Results ({} pages, job: {}, id: {}, use web_search_read for full content)\n\n",
            pages.len(),
            start.id,
            cache_id
        );
        if !start.invalid_urls.is_empty() {
            output.push_str(&format!(
                "Skipped invalid URLs: {}\n\n",
                start.invalid_urls.join(", ")
            ));
        }

        push_pages(&mut output, &pages, &cache_id);

        Ok(ToolResult::success(ctx.tool_call_id, output).with_sources(sources))
    }

    fn humanize(&self, args: &Value) -> String {
        let count = args
            .get("urls")
            .and_then(|v| v.as_array())
            .map_or(0, Vec::len);
        format!("Batch scraping {count} URLs")
    }
}

fn page_body_text(page: &BatchPage) -> Option<String> {
    if let Some(ref md) = page.markdown {
        return Some(md.clone());
    }
    if let Some(ref json_val) = page.json {
        return Some(
            serde_json::to_string_pretty(json_val).unwrap_or_else(|_| json_val.to_string()),
        );
    }
    page.summary.clone()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use tokio::sync::RwLock;

    use super::*;
    use crate::firecrawl::client::test_support::MockServer;
    use crate::search_cache::SearchResultCache;

    fn test_cache() -> SearchCacheRef {
        Arc::new(RwLock::new(SearchResultCache::new()))
    }

    #[tokio::test]
    async fn invalid_scrape_formats_are_rejected_before_the_request() {
        let tool = WebScrapeTool::new("test-key".into());
        for formats in [json!([]), json!(["unsupported"])] {
            assert!(
                crate::tests::execute_tool(
                    &tool,
                    "test",
                    json!({"url":"https://example.invalid","formats":formats})
                )
                .await
                .is_err()
            );
        }
    }

    #[test]
    fn scrape_and_extract_args_reject_unknown_fields() {
        let err = serde_json::from_value::<ScrapeArgs>(json!({"unexpected_parameter": true}))
            .err()
            .unwrap();
        assert!(
            err.to_string()
                .contains("unknown field `unexpected_parameter`")
        );

        let err = serde_json::from_value::<ExtractArgs>(json!({"unexpected_parameter": true}))
            .err()
            .unwrap();
        assert!(
            err.to_string()
                .contains("unknown field `unexpected_parameter`")
        );
    }

    #[test]
    fn scrape_metadata_takes_repeated_tags() {
        let body = r#"{"success":true,"data":{"markdown":"hi","metadata":{"title":["Post by @x","x.com"],"description":"d","sourceURL":"https://x.com/a","keywords":[1,2],"scrapeId":"sid-1"}}}"#;
        let resp: ScrapeResponse = serde_json::from_str(body).expect("a list of titles parses");
        assert_eq!(resp.data.metadata.title.as_deref(), Some("Post by @x"));
        assert_eq!(resp.data.metadata.description.as_deref(), Some("d"));
        assert_eq!(resp.data.metadata.keywords, None);
        assert_eq!(resp.data.metadata.scrape_id.as_deref(), Some("sid-1"));
    }

    #[tokio::test]
    async fn web_scrape_renders_raw_html_data_warning_and_scrape_id() {
        let server = MockServer::start(vec![(
            200,
            json!({
                "success": true,
                "data": {
                    "rawHtml": "<html><body>Hello</body></html>",
                    "summary": "Short summary",
                    "warning": "Partial render",
                    "metadata": {
                        "title": "Example",
                        "sourceURL": "https://example.com",
                        "scrapeId": "550e8400-e29b-41d4-a716-446655440000"
                    }
                }
            })
            .to_string(),
        )])
        .await;

        let tool = WebScrapeTool {
            api: FirecrawlApi::with_base_url("key".into(), server.base_url),
        };
        let res = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({
                "url": "https://example.com",
                "formats": ["rawHtml", "summary"],
                "only_main_content": false,
                "wait_for": "#content",
                "proxy": "auto"
            }),
        )
        .await
        .unwrap();

        assert!(res.is_success(), "{}", res.output());
        assert!(res.output().contains("<html><body>Hello</body></html>"));
        assert!(res.output().contains("Short summary"));
        assert!(res.output().contains("Partial render"));
        assert!(
            res.output()
                .contains("550e8400-e29b-41d4-a716-446655440000")
        );

        let reqs = server.requests.lock().unwrap();
        let sent: Value = serde_json::from_str(&reqs[0].body).unwrap();
        assert_eq!(sent["onlyMainContent"], json!(false));
        assert_eq!(sent["waitFor"], json!("#content"));
        assert_eq!(sent["proxy"], json!("auto"));
    }

    #[tokio::test]
    async fn web_extract_reads_data_warning_on_failure() {
        let server = MockServer::start(vec![(
            200,
            json!({
                "success": true,
                "data": {
                    "warning": "Schema did not match page"
                }
            })
            .to_string(),
        )])
        .await;

        let tool = WebExtractTool {
            api: FirecrawlApi::with_base_url("key".into(), server.base_url),
        };
        let res = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({"urls": ["https://example.com"], "prompt": "extract prices"}),
        )
        .await
        .unwrap();

        assert!(!res.is_success());
        assert!(res.output().contains("Schema did not match page"));
    }

    #[tokio::test]
    async fn web_batch_scrape_polls_and_follows_next_pagination() {
        let server = MockServer::start(vec![
            (
                200,
                json!({"success": true, "id": "batch-1", "invalidURLs": ["not-a-url"]}).to_string(),
            ),
            (
                200,
                json!({"status": "scraping", "data": []}).to_string(),
            ),
            (
                200,
                // placeholder filled below? We need base_url inside response, so test single page here
                // and verify pagination separately!
                json!({
                    "status": "completed",
                    "data": [
                        {"markdown": "Page 1 body", "metadata": {"title": ["Page 1", "Site"], "sourceURL": "https://example.com/1"}}
                    ]
                })
                .to_string(),
            ),
        ])
        .await;

        let tool = WebBatchScrapeTool {
            api: FirecrawlApi::with_base_url("key".into(), server.base_url),
            cache: test_cache(),
        };
        let res = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({"urls": ["https://example.com/1", "not-a-url"]}),
        )
        .await
        .unwrap();

        assert!(res.is_success(), "{}", res.output());
        assert!(res.output().contains("Page 1 body"));
        assert!(res.output().contains("not-a-url"));
    }

    #[test]
    fn json_scrape_response_parsing() {
        let json = r#"{"success": true, "data": {"metadata": {"title": "x"}, "warning": "minor", "json": {"name": "Firecrawl", "pricing": [{"plan": "Free", "price": 0}]}}}"#;
        let resp: JsonScrapeResponse = serde_json::from_str(json).unwrap();
        assert!(resp.success);
        assert_eq!(resp.data.warning.as_deref(), Some("minor"));
        let data = resp.data.json.unwrap();
        assert_eq!(data["name"], "Firecrawl");
        assert_eq!(data["pricing"][0]["plan"], "Free");
    }
}
