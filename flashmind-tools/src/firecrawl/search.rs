//! Firecrawl v2 search tools: web search (`/search`), developer index
//! (`/search/developer`), US government index (`/search/gov`), and research
//! papers/proteins (`/search/research/*`).

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::search_cache::{CachedResult, SearchCacheRef};
use flashmind_types::event::Source;
use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use super::client::{FirecrawlApi, Tags, cap, insert_opt, pretty_capped};

// ============================================================================
// Web Search (POST /v2/search)
// ============================================================================

/// Web search tool using Firecrawl v2 `/search`.
pub struct WebSearchTool {
    api: FirecrawlApi,
    cache: SearchCacheRef,
}

impl WebSearchTool {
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
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchArgs {
    query: String,
    limit: Option<u64>,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    sources: Option<Vec<String>>,
    #[serde(default)]
    location: Option<String>,
    #[serde(default)]
    country: Option<String>,
    #[serde(default)]
    include_domains: Option<Vec<String>>,
    #[serde(default)]
    exclude_domains: Option<Vec<String>>,
    #[serde(default)]
    tbs: Option<String>,
    #[serde(default)]
    date_from: Option<String>,
    #[serde(default)]
    date_to: Option<String>,
    #[serde(default)]
    scrape: Option<bool>,
    #[serde(default)]
    safe: Option<bool>,
    #[serde(default)]
    ignore_invalid_urls: Option<bool>,
    #[serde(default)]
    highlights: Option<bool>,
    #[serde(default)]
    lane: Option<String>,
    #[serde(default)]
    timeout: Option<u64>,
}

#[derive(Deserialize)]
struct SearchResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    warning: Option<String>,
    #[serde(default)]
    data: SearchData,
    #[serde(rename = "creditsUsed", default)]
    credits_used: u64,
}

#[derive(Deserialize, Default)]
struct SearchData {
    #[serde(default)]
    web: Vec<SearchResult>,
    #[serde(default)]
    news: Vec<SearchResult>,
    #[serde(default)]
    images: Vec<ImageSearchResult>,
    #[serde(default)]
    developer: Vec<SearchResult>,
    #[serde(default)]
    papers: Vec<Value>,
    #[serde(default)]
    tools: Vec<Value>,
}

#[derive(Deserialize)]
struct SearchResult {
    #[serde(default)]
    title: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    snippet: Option<String>,
    #[serde(default)]
    markdown: Option<String>,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    date: Option<String>,
}

#[derive(Deserialize)]
struct ImageSearchResult {
    #[serde(default)]
    title: String,
    #[serde(rename = "imageUrl", default)]
    image_url: String,
    #[serde(default)]
    url: String,
}

impl SearchData {
    fn is_empty(&self) -> bool {
        self.web.is_empty()
            && self.news.is_empty()
            && self.images.is_empty()
            && self.developer.is_empty()
            && self.papers.is_empty()
            && self.tools.is_empty()
    }
}

#[async_trait]
impl Tool for WebSearchTool {
    fn name(&self) -> &str {
        "firecrawl_search"
    }

    fn description(&self) -> &str {
        "Search the web, news, images, or papers using Firecrawl v2. Scrapes result pages to markdown by default (set scrape=false for fast snippet-only search)."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "query": { "type": "string", "description": "The search query" },
                "limit": { "type": "integer", "description": "Max results per source (default: 5, max: 100)" },
                "category": {
                    "type": "string",
                    "enum": ["developer", "gov", "research", "pdf"],
                    "description": "Filter by category (developer, gov, research, or pdf)"
                },
                "sources": {
                    "type": "array",
                    "items": { "type": "string", "enum": ["web", "news", "images", "papers", "alexandria"] },
                    "description": "Result sources to search (default: ['web'])"
                },
                "location": { "type": "string", "description": "Location for geo-targeted results (e.g., 'San Francisco,California,United States')" },
                "country": { "type": "string", "description": "ISO country code (e.g., 'US', 'DE', 'JP')" },
                "include_domains": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Restrict results to these hostnames (without protocol or path)"
                },
                "exclude_domains": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Exclude results from these hostnames"
                },
                "tbs": { "type": "string", "description": "Time filter (e.g., 'qdr:h', 'qdr:d', 'qdr:w', 'qdr:m', 'qdr:y')" },
                "date_from": { "type": "string", "description": "ISO start date YYYY-MM-DD" },
                "date_to": { "type": "string", "description": "ISO end date YYYY-MM-DD" },
                "scrape": { "type": "boolean", "description": "Scrape full markdown for results (default: true; set false for snippets/highlights only)" },
                "safe": { "type": "boolean", "description": "Enable SafeSearch explicit content filtering" },
                "ignore_invalid_urls": { "type": "boolean", "description": "Exclude URLs unsupported by Firecrawl endpoints" },
                "highlights": { "type": "boolean", "description": "Generate query-relevant highlights (default: true)" },
                "lane": { "type": "string", "enum": ["instant", "ultra"], "description": "Search lane (default: 'instant')" },
                "timeout": { "type": "integer", "description": "Timeout in milliseconds (default: 60000)" }
            },
            "required": ["query"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: SearchArgs = ctx.parse_args(self.name())?;
        let limit = args.limit.unwrap_or(5).clamp(1, 100);
        let scrape = args.scrape.unwrap_or(true);

        if let Some(ref cat) = args.category {
            anyhow::ensure!(
                matches!(cat.as_str(), "developer" | "gov" | "research" | "pdf"),
                "unsupported search category: {cat}"
            );
        }
        if let Some(ref sources) = args.sources {
            for src in sources {
                anyhow::ensure!(
                    matches!(
                        src.as_str(),
                        "web" | "news" | "images" | "papers" | "alexandria"
                    ),
                    "unsupported search source: {src}"
                );
            }
        }

        tracing::debug!(query = %args.query, limit, scrape, "web_search: executing search");

        let mut body = Map::new();
        body.insert("query".into(), json!(args.query));
        body.insert("limit".into(), json!(limit));
        if scrape {
            body.insert("scrapeOptions".into(), json!({ "formats": ["markdown"] }));
        }
        if let Some(ref cat) = args.category {
            body.insert("categories".into(), json!([{ "type": cat }]));
        }
        if let Some(ref sources) = args.sources {
            let list: Vec<Value> = sources.iter().map(|s| json!({ "type": s })).collect();
            body.insert("sources".into(), Value::Array(list));
        }
        insert_opt(&mut body, "location", args.location);
        insert_opt(&mut body, "country", args.country);
        insert_opt(&mut body, "includeDomains", args.include_domains);
        insert_opt(&mut body, "excludeDomains", args.exclude_domains);
        insert_opt(&mut body, "tbs", args.tbs);
        if args.date_from.is_some() || args.date_to.is_some() {
            let mut date = Map::new();
            insert_opt(&mut date, "from", args.date_from);
            insert_opt(&mut date, "to", args.date_to);
            body.insert("date".into(), Value::Object(date));
        }
        insert_opt(&mut body, "safe", args.safe);
        insert_opt(&mut body, "ignoreInvalidURLs", args.ignore_invalid_urls);
        insert_opt(&mut body, "highlights", args.highlights);
        insert_opt(&mut body, "lane", args.lane);
        insert_opt(&mut body, "timeout", args.timeout);

        let tags = Tags {
            error: "firecrawl_search",
            log: "web_search",
        };
        let detail = format!("POST /search query={} limit={}", args.query, limit);
        let body_text = match self
            .api
            .post("/search", &Value::Object(body), tags, detail)
            .await?
        {
            Ok(text) => text,
            Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
        };

        let resp: SearchResponse = serde_json::from_str(&body_text).map_err(|e| {
            tracing::error!(err = %e, "web_search: failed to parse response");
            anyhow::anyhow!("firecrawl_search: {e}")
        })?;

        tracing::debug!(
            success = resp.success,
            web = resp.data.web.len(),
            news = resp.data.news.len(),
            images = resp.data.images.len(),
            developer = resp.data.developer.len(),
            credits = resp.credits_used,
            "web_search: parsed response"
        );

        if !resp.success || resp.data.is_empty() {
            let msg = resp
                .warning
                .unwrap_or_else(|| "No search results found.".into());
            return Ok(ToolResult::success(ctx.tool_call_id, msg));
        }

        // Collect all text results (web, developer, news) for caching and sources.
        let mut combined: Vec<&SearchResult> = Vec::new();
        combined.extend(resp.data.web.iter());
        combined.extend(resp.data.developer.iter());
        combined.extend(resp.data.news.iter());

        let sources: Vec<Source> = combined
            .iter()
            .filter(|r| !r.url.is_empty())
            .map(|r| Source {
                url: r.url.clone(),
                title: Some(r.title.clone()),
            })
            .collect();

        let cached: Vec<CachedResult> = combined
            .iter()
            .map(|r| CachedResult {
                title: r.title.clone(),
                url: r.url.clone(),
                description: r.description.clone().or_else(|| r.snippet.clone()),
                markdown: r.markdown.clone(),
            })
            .collect();

        let cache_id = self.cache.write().await.store_search(&args.query, cached);

        const MAX_BODY_LINES: usize = 100;

        let mut output = format!(
            "Search results (id: {}, use web_search_read to read full content):\n",
            cache_id
        );
        if let Some(ref search_id) = resp.id {
            output.push_str(&format!("Search job ID: {search_id}\n"));
        }
        if let Some(ref warning) = resp.warning {
            output.push_str(&format!("Warning: {warning}\n"));
        }
        output.push('\n');

        let mut idx = 0usize;
        for (heading, items) in [
            (None, &resp.data.web),
            (Some("Developer"), &resp.data.developer),
            (Some("News"), &resp.data.news),
        ] {
            if items.is_empty() {
                continue;
            }
            if let Some(h) = heading {
                output.push_str(&format!("## {h}\n\n"));
            }
            for r in items {
                if idx > 0 {
                    output.push_str("\n\n");
                }
                output.push_str(&format!("{}. {}\n   {}", idx + 1, r.title, r.url));
                if let Some(ref date) = r.date {
                    output.push_str(&format!(" ({date})"));
                }
                if let Some(desc) = r.description.as_deref().or(r.snippet.as_deref()) {
                    output.push_str(&format!("\n   {desc}"));
                }
                if let Some(ref cat) = r.category {
                    output.push_str(&format!(" [{cat}]"));
                }
                if let Some(ref md) = r.markdown {
                    let lines: Vec<&str> = md.lines().collect();
                    if lines.len() > MAX_BODY_LINES {
                        let truncated: String = lines[..MAX_BODY_LINES].join("\n");
                        output.push_str(&format!(
                            "\n   ---\n   {truncated}\n   [truncated ({} lines total). Use web_search_read(id=\"{cache_id}\", index={idx}) for full content]",
                            lines.len()
                        ));
                    } else {
                        output.push_str(&format!("\n   ---\n   {md}"));
                    }
                }
                idx += 1;
            }
            output.push('\n');
        }

        if !resp.data.images.is_empty() {
            output.push_str("\n## Images\n\n");
            for img in &resp.data.images {
                output.push_str(&format!(
                    "- {} ({}, source: {})\n",
                    img.title, img.image_url, img.url
                ));
            }
        }

        if !resp.data.papers.is_empty() {
            output.push_str(&format!(
                "\n## Papers\n\n```json\n{}\n```\n",
                pretty_capped(&Value::Array(resp.data.papers))
            ));
        }

        if !resp.data.tools.is_empty() {
            output.push_str(&format!(
                "\n## Tools\n\n```json\n{}\n```\n",
                pretty_capped(&Value::Array(resp.data.tools))
            ));
        }

        Ok(ToolResult::success(ctx.tool_call_id, output).with_sources(sources))
    }

    fn humanize(&self, args: &Value) -> String {
        let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Searching the web for '{query}'")
    }
}

// ============================================================================
// Developer Index Search (POST /v2/search/developer)
// ============================================================================

/// Searches Firecrawl's developer index (docs, GitHub issues, PRs, READMEs).
pub struct FirecrawlDeveloperSearchTool {
    api: FirecrawlApi,
}

impl FirecrawlDeveloperSearchTool {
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
struct DeveloperSearchArgs {
    query: String,
    #[serde(default)]
    k: Option<u64>,
    #[serde(default)]
    types: Option<Vec<String>>,
    #[serde(default)]
    repos: Option<Vec<String>>,
    #[serde(default)]
    sources: Option<Vec<String>>,
    #[serde(default)]
    skills: Option<String>,
    #[serde(default)]
    passages: Option<u64>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    topic: Option<String>,
    #[serde(default)]
    license: Option<String>,
    #[serde(default)]
    min_stars: Option<u64>,
    #[serde(default)]
    max_stars: Option<u64>,
    #[serde(default)]
    archived: Option<bool>,
    #[serde(default)]
    fork: Option<bool>,
}

#[derive(Deserialize)]
struct DeveloperSearchResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    partial: bool,
    #[serde(default)]
    results: Vec<DeveloperHit>,
    #[serde(default)]
    repos: Vec<Value>,
    #[serde(default)]
    sources: Vec<Value>,
}

#[derive(Deserialize)]
struct DeveloperHit {
    #[serde(default)]
    id: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    passages: Vec<Value>,
}

#[async_trait]
impl Tool for FirecrawlDeveloperSearchTool {
    fn name(&self) -> &str {
        "firecrawl_developer_search"
    }

    fn description(&self) -> &str {
        "Search Firecrawl's developer index of library documentation, READMEs, GitHub issues, and merged pull requests. Returns ranked matched passages."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "query": { "type": "string", "description": "Natural language question, API symbol, or error message" },
                "k": { "type": "integer", "description": "Number of results (1-100, default: 10)" },
                "types": {
                    "type": "array",
                    "items": { "type": "string", "enum": ["doc", "issue", "pull_request", "readme"] },
                    "description": "Artifact types to search (default: all four)"
                },
                "repos": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Repository slugs ('owner/name') scoping issues, PRs, and READMEs"
                },
                "sources": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Documentation source IDs scoping doc results (up to 20)"
                },
                "skills": { "type": "string", "enum": ["only"], "description": "Set 'only' to restrict search to agent skill files" },
                "passages": { "type": "integer", "description": "Max passages per result (1-5, default: 1)" },
                "language": { "type": "string", "description": "Filter repositories by language" },
                "topic": { "type": "string", "description": "Filter repositories by topic" },
                "license": { "type": "string", "description": "Filter repositories by SPDX license" },
                "min_stars": { "type": "integer", "description": "Minimum GitHub stars" },
                "max_stars": { "type": "integer", "description": "Maximum GitHub stars" },
                "archived": { "type": "boolean", "description": "Filter archived repositories" },
                "fork": { "type": "boolean", "description": "Filter forked repositories" }
            },
            "required": ["query"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: DeveloperSearchArgs = ctx.parse_args(self.name())?;
        let mut body = Map::new();
        body.insert("query".into(), json!(args.query));
        if let Some(k) = args.k {
            body.insert("k".into(), json!(k.clamp(1, 100)));
        }
        insert_opt(&mut body, "types", args.types);
        insert_opt(&mut body, "repos", args.repos);
        insert_opt(&mut body, "sources", args.sources);
        insert_opt(&mut body, "skills", args.skills);
        if let Some(p) = args.passages {
            body.insert("passages".into(), json!(p.clamp(1, 5)));
        }
        insert_opt(&mut body, "language", args.language);
        insert_opt(&mut body, "topic", args.topic);
        insert_opt(&mut body, "license", args.license);
        insert_opt(&mut body, "min_stars", args.min_stars);
        insert_opt(&mut body, "max_stars", args.max_stars);
        insert_opt(&mut body, "archived", args.archived);
        insert_opt(&mut body, "fork", args.fork);

        let tags = Tags {
            error: "firecrawl_developer_search",
            log: "firecrawl_developer_search",
        };
        let detail = format!("POST /search/developer query={}", args.query);
        let body_text = match self
            .api
            .post("/search/developer", &Value::Object(body), tags, detail)
            .await?
        {
            Ok(text) => text,
            Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
        };

        let resp: DeveloperSearchResponse = serde_json::from_str(&body_text)
            .map_err(|e| anyhow::anyhow!("firecrawl_developer_search: {e}"))?;

        if !resp.success || resp.results.is_empty() {
            let mut msg = "No developer index results found.".to_owned();
            if !resp.repos.is_empty() || !resp.sources.is_empty() {
                msg.push_str(&format!(
                    "\nScope status: repos={}, sources={}",
                    json!(resp.repos),
                    json!(resp.sources)
                ));
            }
            return Ok(ToolResult::success(ctx.tool_call_id, msg));
        }

        let sources: Vec<Source> = resp
            .results
            .iter()
            .filter(|h| !h.url.is_empty())
            .map(|h| Source {
                url: h.url.clone(),
                title: h.title.clone(),
            })
            .collect();

        let mut output = String::new();
        if resp.partial {
            output.push_str("Note: partial results returned.\n\n");
        }
        for (i, hit) in resp.results.iter().enumerate() {
            if i > 0 {
                output.push_str("\n---\n\n");
            }
            let title = hit.title.as_deref().unwrap_or(&hit.url);
            output.push_str(&format!(
                "## {}. [{}] {}\n{}\n",
                i + 1,
                hit.id,
                title,
                hit.url
            ));
            for passage in &hit.passages {
                if let Some(text) = passage.as_str() {
                    output.push_str(&format!("\n{text}\n"));
                } else if let Some(text) = passage.get("text").and_then(Value::as_str) {
                    output.push_str(&format!("\n{text}\n"));
                } else {
                    output.push_str(&format!("\n{passage}\n"));
                }
            }
        }
        if !resp.repos.is_empty() {
            output.push_str(&format!("\nRepos scope: {}\n", json!(resp.repos)));
        }
        if !resp.sources.is_empty() {
            output.push_str(&format!("\nSources scope: {}\n", json!(resp.sources)));
        }

        Ok(ToolResult::success(ctx.tool_call_id, cap(&output)).with_sources(sources))
    }

    fn humanize(&self, args: &Value) -> String {
        let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Searching developer index for '{query}'")
    }
}

// ============================================================================
// US Government Index Search (POST /v2/search/gov)
// ============================================================================

/// Searches Firecrawl's US Government index (statutes, regulations, court opinions).
pub struct FirecrawlGovSearchTool {
    api: FirecrawlApi,
}

impl FirecrawlGovSearchTool {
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
struct GovSearchArgs {
    query: String,
    #[serde(default)]
    k: Option<u64>,
    #[serde(default)]
    jurisdiction: Option<String>,
    #[serde(default)]
    court: Option<String>,
    #[serde(default)]
    court_type: Option<String>,
    #[serde(default)]
    cites: Option<Value>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    sources: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct GovSearchResponse {
    #[serde(default)]
    success: bool,
    #[serde(default)]
    warning: Option<String>,
    #[serde(default)]
    data: Value,
}

#[async_trait]
impl Tool for FirecrawlGovSearchTool {
    fn name(&self) -> &str {
        "firecrawl_gov_search"
    }

    fn description(&self) -> &str {
        "Search Firecrawl's US Government index for statutes, regulations, codes, and court opinions."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "query": { "type": "string", "description": "Legal or regulatory search query" },
                "k": { "type": "integer", "description": "Number of results (default: 10)" },
                "jurisdiction": { "type": "string", "description": "Jurisdiction filter (e.g., 'us-federal', 'us-ca')" },
                "court": { "type": "string", "description": "Court identifier filter" },
                "court_type": {
                    "type": "string",
                    "enum": [
                        "federal-supreme", "federal-appellate", "federal-district",
                        "federal-bankruptcy", "federal-special", "military",
                        "state-supreme", "state-appellate", "state-trial",
                        "state-special", "state-attorney-general"
                    ],
                    "description": "Court tier filter"
                },
                "cites": { "description": "Citation string or array of citations to filter by" },
                "domain": { "type": "string", "description": "Restrict to a specific government domain" },
                "sources": {
                    "type": "array",
                    "items": { "type": "string", "enum": ["web", "gov"] },
                    "description": "Response groups to include (default: ['web', 'gov'])"
                }
            },
            "required": ["query"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: GovSearchArgs = ctx.parse_args(self.name())?;
        let mut body = Map::new();
        body.insert("query".into(), json!(args.query));
        if let Some(k) = args.k {
            body.insert("k".into(), json!(k.clamp(1, 100)));
        }
        insert_opt(&mut body, "jurisdiction", args.jurisdiction);
        insert_opt(&mut body, "court", args.court);
        insert_opt(&mut body, "courtType", args.court_type);
        insert_opt(&mut body, "cites", args.cites);
        insert_opt(&mut body, "domain", args.domain);
        let sources_opt = args
            .sources
            .unwrap_or_else(|| vec!["web".into(), "gov".into()]);
        body.insert("sources".into(), json!(sources_opt));

        let tags = Tags {
            error: "firecrawl_gov_search",
            log: "firecrawl_gov_search",
        };
        let detail = format!("POST /search/gov query={}", args.query);
        let body_text = match self
            .api
            .post("/search/gov", &Value::Object(body), tags, detail)
            .await?
        {
            Ok(text) => text,
            Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
        };

        let resp: GovSearchResponse = serde_json::from_str(&body_text)
            .map_err(|e| anyhow::anyhow!("firecrawl_gov_search: {e}"))?;

        if !resp.success {
            let msg = resp
                .warning
                .unwrap_or_else(|| "Government search failed.".into());
            return Ok(ToolResult::failure(ctx.tool_call_id, msg));
        }

        let items = resp
            .data
            .get("gov")
            .or_else(|| resp.data.get("web"))
            .and_then(Value::as_array);

        let sources: Vec<Source> = items
            .into_iter()
            .flatten()
            .filter_map(|item| {
                let url = item.get("url")?.as_str()?.to_owned();
                if url.is_empty() {
                    return None;
                }
                let title = item.get("title").and_then(Value::as_str).map(str::to_owned);
                Some(Source { url, title })
            })
            .collect();

        let mut output = String::new();
        if let Some(ref w) = resp.warning {
            output.push_str(&format!("Warning: {w}\n\n"));
        }
        output.push_str(&pretty_capped(&resp.data));

        Ok(ToolResult::success(ctx.tool_call_id, output).with_sources(sources))
    }

    fn humanize(&self, args: &Value) -> String {
        let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Searching US gov index for '{query}'")
    }
}

// ============================================================================
// Research Index (GET /v2/search/research/*)
// ============================================================================

/// Searches Firecrawl's scientific paper and protein index.
pub struct FirecrawlResearchTool {
    api: FirecrawlApi,
}

impl FirecrawlResearchTool {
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
struct ResearchArgs {
    action: String,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    paper_id: Option<String>,
    #[serde(default)]
    intent: Option<String>,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    k: Option<u64>,
    #[serde(default)]
    authors: Option<String>,
    #[serde(default)]
    categories: Option<String>,
    #[serde(default)]
    from: Option<String>,
    #[serde(default)]
    to: Option<String>,
    #[serde(default)]
    sort: Option<String>,
    #[serde(default)]
    rerank: Option<bool>,
    #[serde(default)]
    anchor: Option<String>,
    #[serde(default)]
    protein: Option<String>,
    #[serde(default)]
    organism: Option<String>,
}

#[async_trait]
impl Tool for FirecrawlResearchTool {
    fn name(&self) -> &str {
        "firecrawl_research"
    }

    fn description(&self) -> &str {
        "Query Firecrawl's scientific paper and protein index: search papers (PubMed/bioRxiv/medRxiv/arXiv), read paper passages, find similar/citing/referenced papers, or look up proteins."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["search_papers", "get_paper", "similar_papers", "lookup_protein"],
                    "description": "Operation to perform"
                },
                "query": { "type": "string", "description": "Search query (required for search_papers; optional for get_paper passage search)" },
                "paper_id": { "type": "string", "description": "Paper ID (required for get_paper and similar_papers)" },
                "intent": { "type": "string", "description": "Research intent guiding similar_papers (required for similar_papers)" },
                "mode": { "type": "string", "enum": ["similar", "citers", "references"], "description": "Expansion mode for similar_papers (default: similar)" },
                "k": { "type": "integer", "description": "Number of results or passages" },
                "authors": { "type": "string", "description": "Author filter for search_papers" },
                "categories": { "type": "string", "description": "Category filter for search_papers" },
                "from": { "type": "string", "description": "Start date (YYYY-MM-DD) for search_papers" },
                "to": { "type": "string", "description": "End date (YYYY-MM-DD) for search_papers" },
                "sort": { "type": "string", "enum": ["relevance", "date_desc"], "description": "Sort order for search_papers" },
                "rerank": { "type": "boolean", "description": "Rerank similar_papers results by intent" },
                "anchor": { "type": "string", "description": "Anchor text for similar_papers" },
                "protein": { "type": "string", "description": "Protein name/gene/accession (required for lookup_protein)" },
                "organism": { "type": "string", "description": "NCBI taxonomy ID or organism for lookup_protein (default: 9606)" }
            },
            "required": ["action"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ResearchArgs = ctx.parse_args(self.name())?;
        let tags = Tags {
            error: "firecrawl_research",
            log: "firecrawl_research",
        };

        let mut query: Vec<(&str, String)> = Vec::new();
        let path = match args.action.as_str() {
            "search_papers" => {
                let q = args.query.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_research: 'query' is required for search_papers")
                })?;
                query.push(("query", q));
                if let Some(k) = args.k {
                    query.push(("k", k.to_string()));
                }
                if let Some(v) = args.authors {
                    query.push(("authors", v));
                }
                if let Some(v) = args.categories {
                    query.push(("categories", v));
                }
                if let Some(v) = args.from {
                    query.push(("from", v));
                }
                if let Some(v) = args.to {
                    query.push(("to", v));
                }
                if let Some(v) = args.sort {
                    query.push(("sort", v));
                }
                "/search/research/papers".to_owned()
            }
            "get_paper" => {
                let id = args.paper_id.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_research: 'paper_id' is required for get_paper")
                })?;
                if let Some(v) = args.query {
                    query.push(("query", v));
                }
                if let Some(k) = args.k {
                    query.push(("k", k.to_string()));
                }
                format!("/search/research/papers/{id}")
            }
            "similar_papers" => {
                let id = args.paper_id.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_research: 'paper_id' is required for similar_papers")
                })?;
                let intent = args.intent.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_research: 'intent' is required for similar_papers")
                })?;
                query.push(("intent", intent));
                if let Some(v) = args.mode {
                    query.push(("mode", v));
                }
                if let Some(k) = args.k {
                    query.push(("k", k.to_string()));
                }
                if let Some(r) = args.rerank {
                    query.push(("rerank", r.to_string()));
                }
                if let Some(v) = args.anchor {
                    query.push(("anchor", v));
                }
                format!("/search/research/papers/{id}/similar")
            }
            "lookup_protein" => {
                let protein = args.protein.ok_or_else(|| {
                    anyhow::anyhow!("firecrawl_research: 'protein' is required for lookup_protein")
                })?;
                query.push(("protein", protein));
                if let Some(org) = args.organism {
                    query.push(("organism", org));
                }
                "/search/research/proteins".to_owned()
            }
            other => anyhow::bail!("firecrawl_research: unsupported action '{other}'"),
        };

        let detail = format!("GET {path}");
        let body_text = match self.api.get(&path, &query, tags, detail).await? {
            Ok(text) => text,
            Err(msg) => return Ok(ToolResult::failure(ctx.tool_call_id, msg)),
        };

        let val: Value = serde_json::from_str(&body_text)
            .map_err(|e| anyhow::anyhow!("firecrawl_research: {e}"))?;

        Ok(ToolResult::success(ctx.tool_call_id, pretty_capped(&val)))
    }

    fn humanize(&self, args: &Value) -> String {
        let action = args
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("research");
        format!("Querying Firecrawl research index ({action})")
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
    fn search_args_rejects_unknown_fields() {
        let error = serde_json::from_value::<SearchArgs>(json!({"unexpected_parameter": true}))
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("unknown field `unexpected_parameter`")
        );
    }

    #[test]
    fn test_web_search_tool_name_and_categories() {
        let tool = WebSearchTool::new("key".into(), test_cache());
        assert_eq!(tool.name(), "firecrawl_search");
        let cats = tool.parameters()["properties"]["category"]["enum"]
            .as_array()
            .unwrap()
            .clone();
        assert!(cats.contains(&json!("developer")));
        assert!(cats.contains(&json!("gov")));
        assert!(!cats.contains(&json!("github")));
    }

    #[test]
    fn test_search_response_parsing_reads_credits_used() {
        let json = r#"{"success": true, "id": "srch_1", "data": {"web": [{"title": "Test", "url": "https://x.com", "description": "Desc"}]}, "creditsUsed": 4}"#;
        let resp: SearchResponse = serde_json::from_str(json).unwrap();
        assert!(resp.success);
        assert_eq!(resp.id.as_deref(), Some("srch_1"));
        assert_eq!(resp.credits_used, 4);
        assert_eq!(resp.data.web.len(), 1);
        assert_eq!(resp.data.web[0].title, "Test");
    }

    #[tokio::test]
    async fn web_search_sends_v2_filters_and_parses_news_and_developer() {
        let server = MockServer::start(vec![(
            200,
            json!({
                "success": true,
                "id": "job-42",
                "creditsUsed": 2,
                "data": {
                    "web": [{"title": "Rust", "url": "https://rust-lang.org", "description": "Lang"}],
                    "news": [{"title": "Release", "url": "https://blog.rust-lang.org", "snippet": "1.91", "date": "2026-10-01"}]
                }
            })
            .to_string(),
        )])
        .await;

        let tool = WebSearchTool::with_base_url("test-key".into(), server.base_url, test_cache());
        let res = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({
                "query": "rust",
                "category": "developer",
                "sources": ["web", "news"],
                "include_domains": ["rust-lang.org"],
                "date_from": "2026-01-01",
                "scrape": false
            }),
        )
        .await
        .unwrap();

        assert!(res.is_success(), "{}", res.output());
        assert!(res.output().contains("job-42"));
        assert!(res.output().contains("https://rust-lang.org"));
        assert!(res.output().contains("https://blog.rust-lang.org"));

        let reqs = server.requests.lock().unwrap();
        let sent: Value = serde_json::from_str(&reqs[0].body).unwrap();
        assert_eq!(sent["categories"], json!([{"type": "developer"}]));
        assert_eq!(sent["sources"], json!([{"type": "web"}, {"type": "news"}]));
        assert_eq!(sent["includeDomains"], json!(["rust-lang.org"]));
        assert_eq!(sent["date"], json!({"from": "2026-01-01"}));
        assert!(sent.get("scrapeOptions").is_none());
    }

    #[tokio::test]
    async fn web_search_rejects_removed_github_category() {
        let tool = WebSearchTool::new("test-key".into(), test_cache());
        let err =
            crate::tests::execute_tool(&tool, "c1", json!({"query": "rust", "category": "github"}))
                .await;
        assert!(err.is_err());
    }

    #[tokio::test]
    async fn developer_search_posts_to_developer_index() {
        let server = MockServer::start(vec![(
            200,
            json!({
                "success": true,
                "results": [{
                    "id": "issue:tokio-rs/tokio#1",
                    "url": "https://github.com/tokio-rs/tokio/issues/1",
                    "title": "Select cancellation",
                    "passages": ["Cancel safety note"]
                }]
            })
            .to_string(),
        )])
        .await;

        let tool = FirecrawlDeveloperSearchTool::with_base_url("key".into(), server.base_url);
        let res = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({"query": "cancel safety", "repos": ["tokio-rs/tokio"], "types": ["issue"], "passages": 2}),
        )
        .await
        .unwrap();

        assert!(res.is_success());
        assert!(res.output().contains("Cancel safety note"));
        let reqs = server.requests.lock().unwrap();
        assert_eq!(reqs[0].path, "/search/developer");
        let sent: Value = serde_json::from_str(&reqs[0].body).unwrap();
        assert_eq!(sent["repos"], json!(["tokio-rs/tokio"]));
        assert_eq!(sent["passages"], json!(2));
    }

    #[tokio::test]
    async fn gov_search_posts_to_gov_index() {
        let server = MockServer::start(vec![(
            200,
            json!({
                "success": true,
                "data": {
                    "gov": [{"url": "https://www.law.cornell.edu/uscode/text/17/107", "title": "17 USC 107"}]
                }
            })
            .to_string(),
        )])
        .await;

        let tool = FirecrawlGovSearchTool::with_base_url("key".into(), server.base_url);
        let res = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({"query": "fair use", "jurisdiction": "us-federal", "court_type": "federal-supreme"}),
        )
        .await
        .unwrap();

        assert!(res.is_success());
        assert!(res.output().contains("17 USC 107"));
        let reqs = server.requests.lock().unwrap();
        assert_eq!(reqs[0].path, "/search/gov");
    }

    #[tokio::test]
    async fn research_tool_routes_actions() {
        let server = MockServer::start(vec![
            (
                200,
                json!({"success": true, "results": [{"id": "pmid:123", "title": "Paper"}]})
                    .to_string(),
            ),
            (
                200,
                json!({"success": true, "match": "found", "protein": {"name": "TP53"}}).to_string(),
            ),
        ])
        .await;

        let tool = FirecrawlResearchTool::with_base_url("key".into(), server.base_url);
        let r1 = crate::tests::execute_tool(
            &tool,
            "c1",
            json!({"action": "search_papers", "query": "CRISPR", "k": 5}),
        )
        .await
        .unwrap();
        assert!(r1.is_success());
        assert!(r1.output().contains("pmid:123"));

        let r2 = crate::tests::execute_tool(
            &tool,
            "c2",
            json!({"action": "lookup_protein", "protein": "TP53"}),
        )
        .await
        .unwrap();
        assert!(r2.is_success());
        assert!(r2.output().contains("TP53"));

        let reqs = server.requests.lock().unwrap();
        assert!(reqs[0].path.starts_with("/search/research/papers?"));
        assert!(reqs[1].path.starts_with("/search/research/proteins?"));
    }
}
