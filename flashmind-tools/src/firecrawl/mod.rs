//! Firecrawl v2 API tools for web search, scraping, batch scraping, crawling,
//! mapping, structured extraction, autonomous agents, browser interaction,
//! local document parsing, change monitoring, specialized indexes, and account
//! diagnostics.
//!
//! <https://docs.firecrawl.dev/api-reference/v2-introduction>

mod agent;
mod client;
mod crawl;
mod interact;
mod monitor;
mod parse;
mod scrape;
mod search;
mod team;

use std::sync::Arc;

use flashmind_types::tool::Tool;

use crate::protected::ProtectedPaths;
use crate::search_cache::SearchCacheRef;

pub use agent::FirecrawlAgentTool;
pub use crawl::{WebCrawlTool, WebMapTool};
pub use interact::FirecrawlInteractTool;
pub use monitor::FirecrawlMonitorTool;
pub use parse::FirecrawlParseTool;
pub use scrape::{WebBatchScrapeTool, WebExtractTool, WebScrapeTool};
pub use search::{
    FirecrawlDeveloperSearchTool, FirecrawlGovSearchTool, FirecrawlResearchTool, WebSearchTool,
};
pub use team::FirecrawlAccountTool;

/// Build the full set of Firecrawl v2 tools sharing `cache` for result pagination.
/// `firecrawl_parse` does not upload the files `protected` names as secret.
pub fn tools(
    api_key: String,
    cache: SearchCacheRef,
    protected: Arc<ProtectedPaths>,
) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(WebSearchTool::new(api_key.clone(), cache.clone())),
        Arc::new(FirecrawlDeveloperSearchTool::new(api_key.clone())),
        Arc::new(FirecrawlGovSearchTool::new(api_key.clone())),
        Arc::new(FirecrawlResearchTool::new(api_key.clone())),
        Arc::new(WebScrapeTool::new(api_key.clone())),
        Arc::new(WebBatchScrapeTool::new(api_key.clone(), cache.clone())),
        Arc::new(WebExtractTool::new(api_key.clone())),
        Arc::new(WebCrawlTool::new(api_key.clone(), cache)),
        Arc::new(WebMapTool::new(api_key.clone())),
        Arc::new(FirecrawlAgentTool::new(api_key.clone())),
        Arc::new(FirecrawlInteractTool::new(api_key.clone())),
        Arc::new(FirecrawlParseTool::new(api_key.clone(), protected)),
        Arc::new(FirecrawlMonitorTool::new(api_key.clone())),
        Arc::new(FirecrawlAccountTool::new(api_key)),
    ]
}

#[cfg(test)]
mod tests {
    use crate::ToolBuilder;

    #[test]
    fn builder_search_registers_all_firecrawl_v2_tools() {
        let registry = ToolBuilder::new()
            .search(None, Some("test-key".into()))
            .build();
        let mut names = registry.list();
        names.sort();
        assert_eq!(
            names,
            vec![
                "firecrawl_account",
                "firecrawl_agent",
                "firecrawl_developer_search",
                "firecrawl_gov_search",
                "firecrawl_interact",
                "firecrawl_monitor",
                "firecrawl_parse",
                "firecrawl_research",
                "firecrawl_search",
                "web_batch_scrape",
                "web_crawl",
                "web_extract",
                "web_map",
                "web_scrape",
                "web_search_read",
            ]
        );
    }
}
