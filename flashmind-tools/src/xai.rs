//! Built-in tools for xAI Grok server-side web search and X search.

use std::sync::Arc;

use async_trait::async_trait;
use flashmind_llm::XaiProvider;
use flashmind_llm::xai::{
    XaiSearchOutput, XaiUserLocation, XaiWebSearchOptions, XaiXSearchOptions,
};
use flashmind_types::event::Source;
use flashmind_types::tool::{Tool, ToolContext, ToolResult};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::utils::truncate_utf8;

const DEFAULT_XAI_SEARCH_MODEL: &str = "grok-4.7";

fn format_search_output(output: XaiSearchOutput) -> (String, Vec<Source>) {
    let mut text = if output.text.trim().is_empty() {
        "No results.".to_owned()
    } else {
        output.text
    };
    let unreferenced: Vec<&String> = output
        .citations
        .iter()
        .filter(|url| !text.contains(url.as_str()))
        .collect();
    if !unreferenced.is_empty() {
        text.push_str("\n\nSources:\n");
        for url in unreferenced {
            text.push_str("- ");
            text.push_str(url);
            text.push('\n');
        }
    }
    let sources = output
        .citations
        .into_iter()
        .map(|url| Source { url, title: None })
        .collect();
    (text, sources)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WebSearchArgs {
    query: String,
    model: Option<String>,
    #[serde(default)]
    allowed_domains: Vec<String>,
    #[serde(default)]
    excluded_domains: Vec<String>,
    enable_image_understanding: Option<bool>,
    enable_image_search: Option<bool>,
    country: Option<String>,
    city: Option<String>,
    region: Option<String>,
    timezone: Option<String>,
    max_turns: Option<u32>,
}

/// Grounded web search tool backed by xAI's `/v1/responses` `web_search` capability.
pub struct XaiWebSearchTool {
    provider: Arc<XaiProvider>,
    default_model: String,
}

impl XaiWebSearchTool {
    pub fn new(provider: Arc<XaiProvider>) -> Self {
        Self {
            provider,
            default_model: DEFAULT_XAI_SEARCH_MODEL.into(),
        }
    }

    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }
}

#[async_trait]
impl Tool for XaiWebSearchTool {
    fn name(&self) -> &str {
        "xai_web_search"
    }

    fn description(&self) -> &str {
        "Search and browse the live web with xAI Grok, returning a cited answer and source URLs."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Question or web search query"
                },
                "model": {
                    "type": "string",
                    "description": "Grok model ID (defaults to grok-4.7)"
                },
                "allowed_domains": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Restrict search to these domains (max 5; mutually exclusive with excluded_domains)"
                },
                "excluded_domains": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Exclude these domains from search (max 5; mutually exclusive with allowed_domains)"
                },
                "enable_image_understanding": {
                    "type": "boolean",
                    "description": "Allow Grok to inspect images on browsed pages"
                },
                "enable_image_search": {
                    "type": "boolean",
                    "description": "Allow Grok to search for and embed relevant images"
                },
                "country": {
                    "type": "string",
                    "description": "Two-letter ISO country code for localized results (e.g. US)"
                },
                "city": {
                    "type": "string",
                    "description": "City name for localized results"
                },
                "region": {
                    "type": "string",
                    "description": "State or region name for localized results"
                },
                "timezone": {
                    "type": "string",
                    "description": "IANA time zone for localized results (e.g. America/Chicago)"
                },
                "max_turns": {
                    "type": "integer",
                    "description": "Maximum server-side search turns"
                }
            },
            "required": ["query"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let start = std::time::Instant::now();
        let args: WebSearchArgs = ctx.parse_args(self.name())?;
        let model = args.model.as_deref().unwrap_or(&self.default_model);
        let user_location = if args.country.is_some()
            || args.city.is_some()
            || args.region.is_some()
            || args.timezone.is_some()
        {
            Some(XaiUserLocation {
                country: args.country,
                city: args.city,
                region: args.region,
                timezone: args.timezone,
            })
        } else {
            None
        };
        let options = XaiWebSearchOptions {
            allowed_domains: args.allowed_domains,
            excluded_domains: args.excluded_domains,
            enable_image_understanding: args.enable_image_understanding,
            enable_image_search: args.enable_image_search,
            user_location,
        };
        let result = self
            .provider
            .web_search(model, &args.query, &options, args.max_turns)
            .await;

        metrics::counter!("tools.searches").increment(1);
        metrics::histogram!("tools.search.duration_seconds").record(start.elapsed().as_secs_f64());

        match result {
            Ok(output) => {
                let (text, sources) = format_search_output(output);
                Ok(ToolResult::success(ctx.tool_call_id, text).with_sources(sources))
            }
            Err(error) => Ok(ToolResult::failure(ctx.tool_call_id, error.to_string())),
        }
    }

    fn humanize(&self, args: &Value) -> String {
        let query = args.get("query").and_then(Value::as_str).unwrap_or("");
        format!(
            "Searching the web with Grok for '{}'",
            truncate_utf8(query, 64)
        )
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct XSearchArgs {
    query: String,
    model: Option<String>,
    #[serde(default)]
    allowed_x_handles: Vec<String>,
    #[serde(default)]
    excluded_x_handles: Vec<String>,
    from_date: Option<String>,
    to_date: Option<String>,
    enable_image_understanding: Option<bool>,
    enable_video_understanding: Option<bool>,
    max_turns: Option<u32>,
}

/// Grounded X (Twitter) search tool backed by xAI's `/v1/responses` `x_search` capability.
pub struct XaiXSearchTool {
    provider: Arc<XaiProvider>,
    default_model: String,
}

impl XaiXSearchTool {
    pub fn new(provider: Arc<XaiProvider>) -> Self {
        Self {
            provider,
            default_model: DEFAULT_XAI_SEARCH_MODEL.into(),
        }
    }

    pub fn with_default_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }
}

#[async_trait]
impl Tool for XaiXSearchTool {
    fn name(&self) -> &str {
        "xai_x_search"
    }

    fn description(&self) -> &str {
        "Search real-time X (Twitter) posts, threads, and profiles with xAI Grok."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Topic, keyword, or question to search on X"
                },
                "model": {
                    "type": "string",
                    "description": "Grok model ID (defaults to grok-4.7)"
                },
                "allowed_x_handles": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Only search posts from these X handles (max 20; mutually exclusive with excluded_x_handles)"
                },
                "excluded_x_handles": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Exclude posts from these X handles (max 20; mutually exclusive with allowed_x_handles)"
                },
                "from_date": {
                    "type": "string",
                    "description": "Inclusive start date in YYYY-MM-DD format"
                },
                "to_date": {
                    "type": "string",
                    "description": "Exclusive end date in YYYY-MM-DD format"
                },
                "enable_image_understanding": {
                    "type": "boolean",
                    "description": "Allow Grok to inspect images in X posts"
                },
                "enable_video_understanding": {
                    "type": "boolean",
                    "description": "Allow Grok to inspect videos in X posts"
                },
                "max_turns": {
                    "type": "integer",
                    "description": "Maximum server-side search turns"
                }
            },
            "required": ["query"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let start = std::time::Instant::now();
        let args: XSearchArgs = ctx.parse_args(self.name())?;
        let model = args.model.as_deref().unwrap_or(&self.default_model);
        let options = XaiXSearchOptions {
            allowed_x_handles: args.allowed_x_handles,
            excluded_x_handles: args.excluded_x_handles,
            from_date: args.from_date,
            to_date: args.to_date,
            enable_image_understanding: args.enable_image_understanding,
            enable_video_understanding: args.enable_video_understanding,
        };
        let result = self
            .provider
            .x_search(model, &args.query, &options, args.max_turns)
            .await;

        metrics::counter!("tools.searches").increment(1);
        metrics::histogram!("tools.search.duration_seconds").record(start.elapsed().as_secs_f64());

        match result {
            Ok(output) => {
                let (text, sources) = format_search_output(output);
                Ok(ToolResult::success(ctx.tool_call_id, text).with_sources(sources))
            }
            Err(error) => Ok(ToolResult::failure(ctx.tool_call_id, error.to_string())),
        }
    }

    fn humanize(&self, args: &Value) -> String {
        let query = args.get("query").and_then(Value::as_str).unwrap_or("");
        format!("Searching X with Grok for '{}'", truncate_utf8(query, 64))
    }
}

/// Construct both Grok search tools sharing `provider`.
pub fn tools(provider: Arc<XaiProvider>) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(XaiWebSearchTool::new(provider.clone())),
        Arc::new(XaiXSearchTool::new(provider)),
    ]
}

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use url::Url;

    use super::*;
    use crate::tests::{assert_rejects_unknown, execute_tool};

    #[test]
    fn search_schemas_reject_unknown_fields() {
        assert_rejects_unknown::<WebSearchArgs>(json!({"query": "latest release"}));
        assert_rejects_unknown::<XSearchArgs>(json!({"query": "grok announcements"}));
        let provider = Arc::new(XaiProvider::new("example-key"));
        assert_eq!(
            XaiWebSearchTool::new(provider.clone()).parameters()["additionalProperties"],
            false
        );
        assert_eq!(
            XaiXSearchTool::new(provider).parameters()["additionalProperties"],
            false
        );
    }

    #[tokio::test]
    async fn web_and_x_search_tools_execute_against_mock_server() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let base = Url::parse(&format!("http://{}/v1", listener.local_addr().unwrap())).unwrap();

        let server = tokio::spawn(async move {
            let mut bodies = Vec::new();
            for reply in [
                json!({
                    "model": "grok-4.7",
                    "citations": ["https://docs.grok.com/models", "https://x.ai/blog"],
                    "output": [{
                        "type": "message",
                        "content": [{
                            "type": "output_text",
                            "text": "Grok 4.7 supports 500k context.[[1]](https://docs.grok.com/models)"
                        }]
                    }]
                }),
                json!({
                    "model": "grok-4.7",
                    "citations": ["https://x.com/xai/status/42"],
                    "output": [{
                        "type": "message",
                        "content": [{
                            "type": "output_text",
                            "text": "Posted by @xai."
                        }]
                    }]
                }),
            ] {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut head = Vec::new();
                while !head.ends_with(b"\r\n\r\n") {
                    head.push(socket.read_u8().await.unwrap());
                }
                let head_str = String::from_utf8(head).unwrap();
                let len: usize = head_str
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length: ")
                            .map(str::to_owned)
                    })
                    .unwrap()
                    .trim()
                    .parse()
                    .unwrap();
                let mut buf = vec![0; len];
                socket.read_exact(&mut buf).await.unwrap();
                bodies.push(serde_json::from_slice::<Value>(&buf).unwrap());
                let payload = reply.to_string();
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                socket.write_all(resp.as_bytes()).await.unwrap();
            }
            bodies
        });

        let provider = Arc::new(XaiProvider::new("example-key").with_base_url(base).unwrap());
        let web_tool = XaiWebSearchTool::new(provider.clone());
        let x_tool = XaiXSearchTool::new(provider);

        let web_res = execute_tool(
            &web_tool,
            "c1",
            json!({
                "query": "Grok 4.7 context",
                "allowed_domains": ["docs.grok.com"],
                "country": "US"
            }),
        )
        .await
        .unwrap();
        assert!(web_res.is_success(), "{}", web_res.output());
        // Unreferenced citation is appended under Sources while inline citation is not duplicated.
        assert!(web_res.output().contains("500k context"));
        assert!(web_res.output().contains("- https://x.ai/blog"));
        assert_eq!(web_res.sources().len(), 2);

        let x_res = execute_tool(
            &x_tool,
            "c2",
            json!({
                "query": "xai updates",
                "allowed_x_handles": ["@xai"],
                "from_date": "2026-09-01"
            }),
        )
        .await
        .unwrap();
        assert!(x_res.is_success(), "{}", x_res.output());
        assert!(x_res.output().contains("https://x.com/xai/status/42"));
        assert_eq!(x_res.sources().len(), 1);

        let bodies = server.await.unwrap();
        assert_eq!(bodies[0]["tools"][0]["type"], "web_search");
        assert_eq!(
            bodies[0]["tools"][0]["allowed_domains"],
            json!(["docs.grok.com"])
        );
        assert_eq!(bodies[1]["tools"][0]["type"], "x_search");
        assert_eq!(bodies[1]["tools"][0]["allowed_x_handles"], json!(["xai"]));
    }
}
