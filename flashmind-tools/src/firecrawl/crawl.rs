//! Firecrawl v2 multi-page discovery and crawling tools: `/crawl` and `/map`.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::search_cache::{CachedResult, SearchCacheRef};
use flashmind_types::event::Source;
use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use super::client::{FirecrawlApi, PollOutcome, ScrapeMetadata, Tags, insert_opt};

const MAX_PAGINATION_PAGES: usize = 20;

// ============================================================================
// Web Crawl (POST /v2/crawl + GET /v2/crawl/{id})
// ============================================================================

/// Web crawl tool for multi-page website extraction.
pub struct WebCrawlTool {
    api: FirecrawlApi,
    cache: SearchCacheRef,
}

impl WebCrawlTool {
    pub fn new(api_key: String, cache: SearchCacheRef) -> Self {
        Self {
            api: FirecrawlApi::new(api_key),
            cache,
        }
    }

    #[cfg(test)]
    pub(super) fn with_base_url(api_key: String, base_url: String, cache: SearchCacheRef) -> Self {
        Self {
            api: FirecrawlApi::with_base_url(api_key, base_url),
            cache,
        }
    }

    async fn fetch_errors(&self, id: &str, tags: Tags) -> String {
        let path = format!("/crawl/{id}/errors");
        match self.api.get(&path, &[], tags, format!("GET {path}")).await {
            Ok(Ok(text)) if !text.trim().is_empty() => format!(" Details: {text}"),
            _ => String::new(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CrawlArgs {
    url: String,
    limit: Option<u64>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    include_paths: Option<Vec<String>>,
    #[serde(default)]
    exclude_paths: Option<Vec<String>>,
    #[serde(default)]
    max_discovery_depth: Option<u64>,
    #[serde(default)]
    sitemap: Option<String>,
    #[serde(default)]
    ignore_query_parameters: Option<bool>,
    #[serde(default)]
    crawl_entire_domain: Option<bool>,
    #[serde(default)]
    allow_external_links: Option<bool>,
    #[serde(default)]
    allow_subdomains: Option<bool>,
    #[serde(default)]
    delay: Option<f64>,
    #[serde(default)]
    max_concurrency: Option<u64>,
    #[serde(default)]
    scrape_options: Option<Value>,
}

#[derive(Deserialize)]
struct CrawlStartResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    id: String,
}

#[derive(Deserialize)]
struct CrawlStatusResponse {
    #[serde(default)]
    status: String,
    #[serde(default)]
    next: Option<String>,
    #[serde(default)]
    data: Vec<CrawlPage>,
}

#[derive(Deserialize)]
struct CrawlPage {
    #[serde(default)]
    markdown: Option<String>,
    #[serde(default)]
    metadata: Option<ScrapeMetadata>,
}

#[async_trait]
impl Tool for WebCrawlTool {
    fn name(&self) -> &str {
        "web_crawl"
    }

    fn description(&self) -> &str {
        "Crawl a website using Firecrawl v2 and return markdown content of multiple pages. Supports path/depth filters, natural-language crawl prompts, sitemap modes, and automatic pagination."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "url": { "type": "string", "description": "The URL to start crawling from" },
                "limit": { "type": "integer", "description": "Max pages to crawl (default: 10, max: 100)" },
                "prompt": { "type": "string", "description": "Natural language description of what to crawl (Firecrawl derives crawler options)" },
                "include_paths": { "type": "array", "items": { "type": "string" }, "description": "Regex patterns for URL paths to include" },
                "exclude_paths": { "type": "array", "items": { "type": "string" }, "description": "Regex patterns for URL paths to exclude" },
                "max_discovery_depth": { "type": "integer", "description": "Max discovery depth from root URL (0 = root/sitemap only)" },
                "sitemap": { "type": "string", "enum": ["skip", "include", "only"], "description": "Sitemap mode (default: include)" },
                "ignore_query_parameters": { "type": "boolean", "description": "Avoid re-scraping paths that differ only by query string" },
                "crawl_entire_domain": { "type": "boolean", "description": "Follow links to sibling/parent paths, not just child paths" },
                "allow_external_links": { "type": "boolean", "description": "Follow links to external websites (one hop)" },
                "allow_subdomains": { "type": "boolean", "description": "Follow links to subdomains of the main domain" },
                "delay": { "type": "number", "description": "Delay in seconds between scrapes (forces concurrency=1)" },
                "max_concurrency": { "type": "integer", "description": "Max concurrent scrapes for this crawl" },
                "scrape_options": { "type": "object", "description": "Firecrawl v2 scrapeOptions applied to each crawled page" }
            },
            "required": ["url"]
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        Some(180)
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: CrawlArgs = ctx.parse_args(self.name())?;
        let limit = args.limit.unwrap_or(10).clamp(1, 100);

        tracing::debug!(url = %args.url, limit, "web_crawl: starting crawl");

        let tags = Tags {
            error: "web_crawl",
            log: "web_crawl",
        };
        let mut body = Map::new();
        body.insert("url".into(), json!(args.url));
        body.insert("limit".into(), json!(limit));
        insert_opt(&mut body, "prompt", args.prompt);
        insert_opt(&mut body, "includePaths", args.include_paths);
        insert_opt(&mut body, "excludePaths", args.exclude_paths);
        insert_opt(&mut body, "maxDiscoveryDepth", args.max_discovery_depth);
        insert_opt(&mut body, "sitemap", args.sitemap);
        insert_opt(
            &mut body,
            "ignoreQueryParameters",
            args.ignore_query_parameters,
        );
        insert_opt(&mut body, "crawlEntireDomain", args.crawl_entire_domain);
        insert_opt(&mut body, "allowExternalLinks", args.allow_external_links);
        insert_opt(&mut body, "allowSubdomains", args.allow_subdomains);
        insert_opt(&mut body, "delay", args.delay);
        insert_opt(&mut body, "maxConcurrency", args.max_concurrency);
        insert_opt(&mut body, "scrapeOptions", args.scrape_options);

        let detail = format!("POST /crawl url={} limit={}", args.url, limit);
        let body_text = match self
            .api
            .post("/crawl", &Value::Object(body), tags, detail)
            .await?
        {
            Ok(text) => text,
            Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
        };

        let start: CrawlStartResponse = serde_json::from_str(&body_text).map_err(|e| {
            tracing::error!(err = %e, "web_crawl: failed to parse start response");
            anyhow::anyhow!("web_crawl: {e}")
        })?;

        if !start.success || start.id.is_empty() {
            tracing::error!("web_crawl: failed to start crawl");
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "Firecrawl did not start the crawl.",
            ));
        }

        tracing::debug!(crawl_id = %start.id, "web_crawl: job submitted, polling");

        let status_resp = match self
            .api
            .poll(
                "/crawl",
                &start.id,
                tags,
                ctx.cancel_token(),
                |r: &CrawlStatusResponse| &r.status,
            )
            .await?
        {
            PollOutcome::Completed(status_resp) => status_resp,
            PollOutcome::Failed(_) => {
                let err_detail = self.fetch_errors(&start.id, tags).await;
                tracing::error!(crawl_id = %start.id, "web_crawl: crawl failed");
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("Crawl failed.{err_detail} Try web_scrape on the pages you need."),
                ));
            }
            PollOutcome::TimedOut => {
                self.api.cancel_best_effort("/crawl", &start.id, tags).await;
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    "Crawl timed out after 120 seconds and was cancelled. Try web_scrape on the pages you need.",
                ));
            }
            PollOutcome::Cancelled => {
                self.api.cancel_best_effort("/crawl", &start.id, tags).await;
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    "Crawl was cancelled.",
                ));
            }
        };

        let mut pages = status_resp.data;
        let mut next = status_resp.next;
        let mut hops = 0usize;
        while let Some(next_url) = next.take() {
            if hops >= MAX_PAGINATION_PAGES || pages.len() >= limit as usize {
                break;
            }
            hops += 1;
            let detail = format!("GET /crawl/{} page={}", start.id, hops + 1);
            match self.api.get_next_url(&next_url, tags, detail).await {
                Ok(Ok(page_text)) => {
                    match serde_json::from_str::<CrawlStatusResponse>(&page_text) {
                        Ok(more) => {
                            pages.extend(more.data);
                            next = more.next;
                        }
                        Err(e) => {
                            tracing::warn!(err = %e, "web_crawl: failed to parse paginated crawl page");
                            break;
                        }
                    }
                }
                Ok(Err(msg)) => {
                    tracing::warn!(msg = %msg, "web_crawl: pagination request rejected");
                    break;
                }
                Err(e) => {
                    tracing::warn!(err = %e, "web_crawl: pagination request failed");
                    break;
                }
            }
        }

        tracing::debug!(pages = pages.len(), "web_crawl: completed");

        let cached: Vec<CachedResult> = pages
            .iter()
            .map(|p| {
                let title = p
                    .metadata
                    .as_ref()
                    .and_then(|m| m.title.clone())
                    .unwrap_or_else(|| "Untitled".into());
                let url = p
                    .metadata
                    .as_ref()
                    .and_then(|m| m.source_url.clone().or_else(|| m.url.clone()))
                    .unwrap_or_else(|| "unknown".into());
                CachedResult {
                    title,
                    url,
                    description: p.metadata.as_ref().and_then(|m| m.description.clone()),
                    markdown: p.markdown.clone(),
                }
            })
            .collect();

        let sources: Vec<Source> = cached
            .iter()
            .filter(|c| c.url != "unknown")
            .take(20)
            .map(|c| Source {
                url: c.url.clone(),
                title: Some(c.title.clone()),
            })
            .collect();

        let cache_id = self.cache.write().await.store_crawl(&args.url, cached);
        let output = format_crawl_results_truncated(&pages, &cache_id);

        Ok(ToolResult::success(ctx.tool_call_id, output).with_sources(sources))
    }

    fn humanize(&self, args: &Value) -> String {
        let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Crawling: {url}")
    }
}

fn format_crawl_results_truncated(pages: &[CrawlPage], cache_id: &str) -> String {
    const MAX_BODY_LINES: usize = 100;

    if pages.is_empty() {
        return "No pages crawled.".into();
    }

    let mut output = format!(
        "# Crawl Results ({} pages, id: {cache_id}, use web_search_read to access full content)\n\n",
        pages.len()
    );

    for (i, page) in pages.iter().enumerate() {
        if i > 0 {
            output.push_str("\n\n---\n\n");
        }

        let title = page
            .metadata
            .as_ref()
            .and_then(|m| m.title.as_deref())
            .unwrap_or("Untitled");
        let url = page
            .metadata
            .as_ref()
            .and_then(|m| m.source_url.as_deref().or(m.url.as_deref()))
            .unwrap_or("unknown");

        output.push_str(&format!("## {title} ({url})\n\n"));

        if let Some(ref md) = page.markdown {
            let lines: Vec<&str> = md.lines().collect();
            if lines.len() > MAX_BODY_LINES {
                let truncated: String = lines[..MAX_BODY_LINES].join("\n");
                output.push_str(&format!(
                    "{truncated}\n---\n[truncated ({} lines total). Use web_search_read(id=\"{cache_id}\", index={i}) for full content]",
                    lines.len()
                ));
            } else {
                output.push_str(md);
            }
        }
    }
    output
}

// ============================================================================
// Web Map (POST /v2/map)
// ============================================================================

/// Web map tool for discovering URLs on a website.
pub struct WebMapTool {
    api: FirecrawlApi,
}

impl WebMapTool {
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
struct MapArgs {
    url: String,
    #[serde(default)]
    search: Option<String>,
    #[serde(default)]
    limit: Option<u64>,
    #[serde(default)]
    sitemap: Option<String>,
    #[serde(default)]
    include_subdomains: Option<bool>,
    #[serde(default)]
    ignore_query_parameters: Option<bool>,
    #[serde(default)]
    ignore_cache: Option<bool>,
    #[serde(default)]
    timeout: Option<u64>,
    #[serde(default)]
    location: Option<Value>,
}

#[derive(Deserialize)]
struct MapResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    warning: Option<String>,
    #[serde(default)]
    links: Vec<MapLink>,
}

#[derive(Deserialize)]
struct MapLink {
    #[serde(default)]
    url: String,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    description: Option<String>,
}

#[async_trait]
impl Tool for WebMapTool {
    fn name(&self) -> &str {
        "web_map"
    }

    fn description(&self) -> &str {
        "Discover URLs on a website using Firecrawl v2 /map. Returns up to 100 links by default (up to 5000)."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "url": { "type": "string", "description": "The base URL to map" },
                "search": { "type": "string", "description": "Optional search term to order/filter URLs by relevance" },
                "limit": { "type": "integer", "description": "Max URLs to return (default: 100, max: 5000)" },
                "sitemap": { "type": "string", "enum": ["skip", "include", "only"], "description": "Sitemap mode (default: include)" },
                "include_subdomains": { "type": "boolean", "description": "Include subdomains (default: true)" },
                "ignore_query_parameters": { "type": "boolean", "description": "Omit URLs with query parameters (default: true)" },
                "ignore_cache": { "type": "boolean", "description": "Bypass 7-day sitemap cache for fresh URLs" },
                "timeout": { "type": "integer", "description": "Timeout in milliseconds" },
                "location": { "type": "object", "description": "Geo-location proxy settings ({country, languages})" }
            },
            "required": ["url"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: MapArgs = ctx.parse_args(self.name())?;
        let limit = args.limit.unwrap_or(100).clamp(1, 5000);

        tracing::debug!(url = %args.url, limit, "web_map: starting mapping");

        let mut body = Map::new();
        body.insert("url".into(), json!(args.url));
        body.insert("limit".into(), json!(limit));
        body.insert(
            "ignoreQueryParameters".into(),
            json!(args.ignore_query_parameters.unwrap_or(true)),
        );
        body.insert(
            "includeSubdomains".into(),
            json!(args.include_subdomains.unwrap_or(true)),
        );
        insert_opt(&mut body, "search", args.search);
        insert_opt(&mut body, "sitemap", args.sitemap);
        insert_opt(&mut body, "ignoreCache", args.ignore_cache);
        insert_opt(&mut body, "timeout", args.timeout);
        insert_opt(&mut body, "location", args.location);

        let tags = Tags {
            error: "web_map",
            log: "web_map",
        };
        let detail = format!("POST /map url={} limit={}", args.url, limit);
        let body_text = match self
            .api
            .post("/map", &Value::Object(body), tags, detail)
            .await?
        {
            Ok(text) => text,
            Err(msg) => {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("{msg}. Try web_scrape with formats=[\"links\"] instead."),
                ));
            }
        };

        let resp: MapResponse = serde_json::from_str(&body_text).map_err(|e| {
            tracing::error!(err = %e, "web_map: failed to parse response");
            anyhow::anyhow!("web_map: {e}. Try web_scrape with formats=[\"links\"] instead.")
        })?;

        if !resp.success {
            let msg = resp.warning.unwrap_or_else(|| "Map request failed.".into());
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("{msg} Try web_scrape with formats=[\"links\"] instead."),
            ));
        }

        let total_found = resp.links.len();
        let limit_applied = (limit as usize).min(total_found);

        let mut output = String::new();
        output.push_str(&format!("# Website Map for {}\n\n", args.url));
        output.push_str(&format!(
            "**Total URLs found:** {total_found} (showing first {limit_applied})\n\n"
        ));
        if let Some(ref w) = resp.warning {
            output.push_str(&format!("**Warning:** {w}\n\n"));
        }

        if resp.links.is_empty() {
            output.push_str("No URLs found on this website.\n");
        } else {
            output.push_str("## Discovered URLs\n\n");
            for (i, link) in resp.links.iter().take(limit_applied).enumerate() {
                output.push_str(&format!("{}. {}", i + 1, link.url));
                if let Some(ref title) = link.title {
                    output.push_str(&format!(" - **{title}**"));
                }
                if let Some(ref desc) = link.description {
                    output.push_str(&format!("\n   {desc}"));
                }
                output.push('\n');
            }

            if total_found > limit_applied {
                output.push_str(&format!(
                    "\n... and {} more URLs (limit was {limit_applied})\n",
                    total_found - limit_applied
                ));
            }
        }

        let sources: Vec<Source> = resp
            .links
            .iter()
            .take(10)
            .map(|l| Source {
                url: l.url.clone(),
                title: l.title.clone(),
            })
            .collect();

        Ok(ToolResult::success(ctx.tool_call_id, output).with_sources(sources))
    }

    fn humanize(&self, args: &Value) -> String {
        let url = args.get("url").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Mapping: {url}")
    }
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

    #[test]
    fn crawl_and_map_args_reject_unknown_fields() {
        let err = serde_json::from_value::<CrawlArgs>(json!({"unexpected_parameter": true}))
            .err()
            .unwrap();
        assert!(
            err.to_string()
                .contains("unknown field `unexpected_parameter`")
        );

        let err = serde_json::from_value::<MapArgs>(json!({"unexpected_parameter": true}))
            .err()
            .unwrap();
        assert!(
            err.to_string()
                .contains("unknown field `unexpected_parameter`")
        );
    }

    #[test]
    fn test_format_crawl_empty_and_results() {
        assert_eq!(
            format_crawl_results_truncated(&[], "c_000001"),
            "No pages crawled."
        );
        let pages = vec![CrawlPage {
            markdown: Some("# Hello\nWorld".into()),
            metadata: Some(ScrapeMetadata {
                source_url: Some("https://example.com".into()),
                title: Some("Example".into()),
                ..Default::default()
            }),
        }];
        let result = format_crawl_results_truncated(&pages, "c_000001");
        assert!(result.contains("Example"));
        assert!(result.contains("https://example.com"));
        assert!(result.contains("# Hello"));
        assert!(result.contains("c_000001"));
    }

    #[test]
    fn crawl_status_parses_repeated_title_array() {
        let body = r#"{
            "status": "completed",
            "next": null,
            "data": [{
                "markdown": "Hello",
                "metadata": {"title": ["Main Title", "Alt Title"], "sourceURL": "https://example.com"}
            }]
        }"#;
        let resp: CrawlStatusResponse = serde_json::from_str(body).unwrap();
        assert_eq!(resp.status, "completed");
        assert_eq!(
            resp.data[0].metadata.as_ref().unwrap().title.as_deref(),
            Some("Main Title")
        );
    }

    #[tokio::test]
    async fn web_crawl_follows_next_pagination_and_sends_v2_options() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let next_url = format!("{base_url}/crawl/crawl-99?skip=1");
        drop(listener);

        // Start a mock server on a fresh port and supply dynamic next via a tiny custom server:
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let next_url_real = format!("{base_url}/crawl/crawl-99?skip=1");
        let _ = next_url;

        let reqs = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let reqs_clone = Arc::clone(&reqs);
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let responses = vec![
                json!({"success": true, "id": "crawl-99"}).to_string(),
                json!({
                    "status": "completed",
                    "next": next_url_real,
                    "data": [{
                        "markdown": "First page",
                        "metadata": {"title": ["Page 1", "Dup"], "sourceURL": "https://example.com/1"}
                    }]
                })
                .to_string(),
                json!({
                    "status": "completed",
                    "next": null,
                    "data": [{
                        "markdown": "Second page",
                        "metadata": {"title": "Page 2", "sourceURL": "https://example.com/2"}
                    }]
                })
                .to_string(),
            ];
            for body in responses {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                reqs_clone
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf[..n]).into_owned());
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(reply.as_bytes()).await;
            }
        });

        let tool = WebCrawlTool::with_base_url("key".into(), base_url, test_cache());
        let res = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({
                "url": "https://example.com",
                "limit": 10,
                "include_paths": ["^/docs/.*"],
                "max_discovery_depth": 2
            }),
        )
        .await
        .unwrap();

        assert!(res.is_success(), "{}", res.output());
        assert!(res.output().contains("First page"));
        assert!(res.output().contains("Second page"));
        let captured = reqs.lock().unwrap();
        assert_eq!(captured.len(), 3);
        assert!(captured[2].starts_with("GET /crawl/crawl-99?skip=1 "));
    }

    #[tokio::test]
    async fn web_map_supports_higher_limit_and_v2_options() {
        let server = MockServer::start(vec![(
            200,
            json!({
                "success": true,
                "links": [
                    {"url": "https://example.com/docs", "title": "Docs"},
                    {"url": "https://example.com/blog"}
                ]
            })
            .to_string(),
        )])
        .await;

        let tool = WebMapTool::with_base_url("key".into(), server.base_url);
        let res = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({
                "url": "https://example.com",
                "limit": 500,
                "sitemap": "only",
                "ignore_cache": true
            }),
        )
        .await
        .unwrap();

        assert!(res.is_success());
        assert!(res.output().contains("https://example.com/docs"));
        let reqs = server.requests.lock().unwrap();
        let sent: Value = serde_json::from_str(&reqs[0].body).unwrap();
        assert_eq!(sent["limit"], json!(500));
        assert_eq!(sent["sitemap"], json!("only"));
        assert_eq!(sent["ignoreCache"], json!(true));
    }
}
