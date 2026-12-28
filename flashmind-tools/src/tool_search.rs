//! Loads deferred tools on demand, so their schemas stay out of context
//! until the model needs them.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use flashmind_types::ContentPart;
use flashmind_types::tool::{Tool, ToolContext, ToolRegistry, ToolResult};
use serde::Deserialize;
use serde_json::{Value, json};

/// Name of the tool that finds deferred tools and loads them.
pub const TOOL_SEARCH: &str = "tool_search";

const DEFAULT_MAX_RESULTS: usize = 5;
/// Above this many deferred tools, a server is listed by name and count only.
const MAX_LISTED_PER_SERVER: usize = 40;

/// A deferred tool as the search sees it.
struct Entry {
    name: String,
    description: String,
}

/// Finds deferred tools by exact name or keyword. Its results carry a
/// [`ContentPart::ToolReference`] for each, which makes the provider send that
/// tool's definition from the next request on.
pub struct ToolSearchTool {
    entries: Vec<Entry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchArgs {
    query: String,
    max_results: Option<usize>,
}

/// Register [`ToolSearchTool`] over the deferred tools in `tools`, or remove it
/// when none are left. Call again after the deferred set changes.
pub fn register_tool_search(tools: &mut ToolRegistry) {
    let deferred: Vec<Arc<dyn Tool>> = tools
        .list()
        .into_iter()
        .filter_map(|name| tools.get(name).cloned())
        .filter(|tool| tool.deferred())
        .collect();
    if deferred.is_empty() {
        tools.retain(|name| name != TOOL_SEARCH);
        return;
    }
    let search_entries: Vec<Entry> = deferred
        .iter()
        .map(|tool| Entry {
            name: tool.name().to_owned(),
            description: tool.description().to_owned(),
        })
        .collect();
    tools.register(Arc::new(ToolSearchTool {
        entries: search_entries,
    }));
}

/// A system prompt section naming the deferred tools, or nothing when there
/// are none. Without it the model would not know what it can load.
///
/// MCP tools are grouped by server without their `mcp__<server>__` prefix,
/// and a server with more than 40 tools shows only its name and count.
pub fn deferred_tools_prompt(tools: &ToolRegistry) -> String {
    if !tools.contains(TOOL_SEARCH) {
        return String::new();
    }
    let mut servers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut others: Vec<&str> = Vec::new();
    for name in tools.list() {
        if !tools.get(name).is_some_and(|tool| tool.deferred()) {
            continue;
        }
        match name
            .strip_prefix("mcp__")
            .and_then(|rest| rest.split_once("__"))
        {
            Some((server, tool)) => servers.entry(server).or_default().push(tool),
            None => others.push(name),
        }
    }
    if servers.is_empty() && others.is_empty() {
        return String::new();
    }
    let mut out = format!(
        "\n\n# Deferred tools\n\nNames only. Load a tool with `{TOOL_SEARCH}` (`select:a,b` or \
         keywords), then call it by its full name. MCP full name: `mcp__<server>__<tool>`.\n"
    );
    for (server, mut names) in servers {
        if names.len() > MAX_LISTED_PER_SERVER {
            out.push_str(&format!(
                "\n{server} ({} tools): search with `+{server}` and keywords",
                names.len()
            ));
        } else {
            names.sort_unstable();
            out.push_str(&format!("\n{server}: {}", names.join(", ")));
        }
    }
    if !others.is_empty() {
        others.sort_unstable();
        out.push_str(&format!("\nother: {}", others.join(", ")));
    }
    out
}

/// What a query found.
#[derive(Default)]
struct Found<'a> {
    load: Vec<&'a Entry>,
    /// Matches left unloaded, best first.
    more: Vec<&'a Entry>,
}

impl ToolSearchTool {
    /// Tools named by `select:a,b`, or the best keyword matches. A query that
    /// only narrows by name, such as `+docs`, loads its matches when they all
    /// fit and otherwise lists them, since none is better than another.
    fn find(&self, query: &str, max_results: usize) -> Found<'_> {
        let mut query = query.trim();
        if let Some(names) = query.strip_prefix("select:") {
            let load: Vec<&Entry> = names
                .split(',')
                .filter_map(|name| self.named(name.trim()))
                .collect();
            if !load.is_empty() {
                return Found {
                    load,
                    more: Vec::new(),
                };
            }
            // Models also put keywords after `select:`.
            query = names;
        }

        let query = query.to_lowercase().replace(',', " ");
        let (required, wanted): (Vec<&str>, Vec<&str>) = query
            .split_whitespace()
            .partition(|term| term.starts_with('+'));
        let mut matches: Vec<(usize, &Entry)> = self
            .entries
            .iter()
            .filter(|entry| {
                let name = entry.name.to_lowercase();
                required.iter().all(|term| name.contains(&term[1..]))
            })
            .map(|entry| (score(entry, &wanted), entry))
            .collect();

        // Nothing matched the other words: what the required ones left is the
        // best there is to show.
        let ranked = matches.iter().any(|(score, _)| *score > 0);
        if ranked {
            matches.retain(|(score, _)| *score > 0);
        } else if required.is_empty() {
            return Found::default();
        }

        matches.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        let mut load: Vec<&Entry> = matches.into_iter().map(|(_, entry)| entry).collect();
        let keep = if ranked || load.len() <= max_results {
            max_results.min(load.len())
        } else {
            0
        };
        let more = load.split_off(keep);
        Found { load, more }
    }

    /// The tool called `name`, with or without its `mcp__<server>__` prefix.
    fn named(&self, name: &str) -> Option<&Entry> {
        self.entries
            .iter()
            .find(|entry| entry.name == name)
            .or_else(|| {
                let mut same = self
                    .entries
                    .iter()
                    .filter(|entry| entry.name.rsplit_once("__").is_some_and(|(_, n)| n == name));
                same.next().filter(|_| same.next().is_none())
            })
    }
}

/// How well `entry` matches `terms`: two points for each term in its name,
/// one for each in its description. A plural also matches its singular.
fn score(entry: &Entry, terms: &[&str]) -> usize {
    let name = entry.name.to_lowercase();
    let description = entry.description.to_lowercase();
    terms
        .iter()
        .map(|term| match term.strip_suffix('s') {
            Some(singular) if singular.len() > 2 => singular,
            _ => term,
        })
        .map(|term| {
            if name.contains(term) {
                2
            } else {
                usize::from(description.contains(term))
            }
        })
        .sum()
}

fn names(entries: &[&Entry]) -> String {
    let names: Vec<&str> = entries.iter().map(|entry| entry.name.as_str()).collect();
    names.join(", ")
}

#[async_trait]
impl Tool for ToolSearchTool {
    fn name(&self) -> &str {
        TOOL_SEARCH
    }

    fn description(&self) -> &str {
        "Load deferred tools by `select:a,b` or keywords (`+word` requires word in name). Call the loaded tools by name from your next step."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "query": {
                    "type": "string",
                    "description": "`select:a,b` or keywords"
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Max matches (default 5)"
                }
            },
            "required": ["query"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: SearchArgs = ctx.parse_args(TOOL_SEARCH)?;
        let max_results = args.max_results.unwrap_or(DEFAULT_MAX_RESULTS).max(1);
        let Found { load, more } = self.find(&args.query, max_results);
        if load.is_empty() && more.is_empty() {
            return Ok(ToolResult::success(
                ctx.tool_call_id,
                format!(
                    "No deferred tools match `{}`. Try other keywords.",
                    args.query
                ),
            ));
        }
        let mut lines = Vec::new();
        if !load.is_empty() {
            lines.push(format!("Loaded, call by name: {}", names(&load)));
        }
        if !more.is_empty() {
            lines.push(format!(
                "{} {}match, not loaded (`select:` the ones you need): {}",
                more.len(),
                if load.is_empty() { "" } else { "more " },
                names(&more)
            ));
        }
        let mut content = vec![ContentPart::Text {
            text: lines.join("\n"),
        }];
        content.extend(load.iter().map(|entry| ContentPart::ToolReference {
            tool_name: entry.name.clone(),
        }));
        Ok(ToolResult::success_with_content(ctx.tool_call_id, content))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flashmind_types::ToolCall;
    use tokio_util::sync::CancellationToken;

    struct Fixture {
        name: &'static str,
        description: &'static str,
        deferred: bool,
    }

    #[async_trait]
    impl Tool for Fixture {
        fn name(&self) -> &str {
            self.name
        }
        fn description(&self) -> &str {
            self.description
        }
        fn parameters(&self) -> Value {
            json!({"type": "object"})
        }
        fn deferred(&self) -> bool {
            self.deferred
        }
        async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
            Ok(ToolResult::success(ctx.tool_call_id, "ran"))
        }
    }

    fn registry() -> ToolRegistry {
        let mut tools = ToolRegistry::new();
        for (name, description, deferred) in [
            ("read", "Read a file", false),
            ("mcp__docs__search", "Search the documentation", true),
            ("mcp__docs__fetch", "Fetch one page", true),
            ("mcp__mail__send", "Send an email", true),
        ] {
            tools.register(Arc::new(Fixture {
                name,
                description,
                deferred,
            }));
        }
        register_tool_search(&mut tools);
        tools
    }

    async fn search(tools: &ToolRegistry, args: Value) -> ToolResult {
        let call = ToolCall {
            id: "call_search".into(),
            name: TOOL_SEARCH.into(),
            arguments: args,
        };
        let cancel = CancellationToken::new();
        let tool = tools.get(TOOL_SEARCH).expect("tool_search is registered");
        tool.execute(ToolContext::new(
            &call.id,
            call.arguments.clone(),
            None,
            &cancel,
        ))
        .await
        .unwrap()
    }

    fn references(result: &ToolResult) -> Vec<String> {
        result
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::ToolReference { tool_name } => Some(tool_name.clone()),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn select_loads_exact_names() {
        let tools = registry();
        let result = search(
            &tools,
            json!({"query": "select:mcp__mail__send, mcp__docs__fetch, missing"}),
        )
        .await;
        assert_eq!(references(&result), ["mcp__mail__send", "mcp__docs__fetch"]);
        assert_eq!(
            result.output(),
            "Loaded, call by name: mcp__mail__send, mcp__docs__fetch"
        );
    }

    #[tokio::test]
    async fn keywords_rank_name_matches_first() {
        let tools = registry();
        let result = search(&tools, json!({"query": "search docs", "max_results": 2})).await;
        assert_eq!(
            references(&result),
            ["mcp__docs__search", "mcp__docs__fetch"]
        );
    }

    #[tokio::test]
    async fn required_terms_must_be_in_the_name() {
        let tools = registry();
        let result = search(&tools, json!({"query": "+mail page"})).await;
        assert_eq!(references(&result), ["mcp__mail__send"]);
    }

    #[tokio::test]
    async fn weak_matches_are_dropped_and_the_rest_are_named() {
        let tools = registry();
        let result = search(&tools, json!({"query": "+docs fetch"})).await;
        assert_eq!(references(&result), ["mcp__docs__fetch"]);

        let result = search(&tools, json!({"query": "docs", "max_results": 1})).await;
        assert_eq!(references(&result), ["mcp__docs__fetch"]);
        assert!(result.output().contains("1 more match"));
        assert!(result.output().contains("mcp__docs__search"));
    }

    #[tokio::test]
    async fn a_server_alone_lists_its_tools_when_they_do_not_all_fit() {
        let tools = registry();
        let result = search(&tools, json!({"query": "+docs"})).await;
        assert_eq!(references(&result).len(), 2);

        let result = search(&tools, json!({"query": "+docs", "max_results": 1})).await;
        assert!(references(&result).is_empty());
        assert!(
            result
                .output()
                .ends_with("mcp__docs__fetch, mcp__docs__search")
        );
    }

    #[tokio::test]
    async fn keywords_after_select_and_plurals_still_match() {
        let result = search(&registry(), json!({"query": "select:mail +mail emails"})).await;
        assert_eq!(references(&result), ["mcp__mail__send"]);
    }

    #[tokio::test]
    async fn select_takes_a_name_without_its_server() {
        let result = search(&registry(), json!({"query": "select:send"})).await;
        assert_eq!(references(&result), ["mcp__mail__send"]);
    }

    #[tokio::test]
    async fn loaded_tools_are_never_searched() {
        let tools = registry();
        let result = search(&tools, json!({"query": "read file"})).await;
        assert!(references(&result).is_empty());
        assert!(result.output().starts_with("No deferred tools match"));
    }

    #[test]
    fn search_is_registered_only_with_deferred_tools() {
        let mut tools = registry();
        assert!(!tools.get(TOOL_SEARCH).unwrap().deferred());
        tools.retain(|name| !name.starts_with("mcp__"));
        register_tool_search(&mut tools);
        assert!(!tools.contains(TOOL_SEARCH));
        assert!(deferred_tools_prompt(&tools).is_empty());
    }

    #[test]
    fn prompt_groups_deferred_names_by_server() {
        let prompt = deferred_tools_prompt(&registry());
        assert!(
            prompt.contains("\ndocs: fetch, search\nmail: send"),
            "{prompt}"
        );
        assert!(!prompt.contains("read"));
    }

    #[test]
    fn prompt_collapses_large_servers() {
        let mut tools = registry();
        for index in 0..=MAX_LISTED_PER_SERVER {
            tools.register(Arc::new(Fixture {
                name: Box::leak(format!("mcp__big__tool_{index}").into_boxed_str()),
                description: "One of many",
                deferred: true,
            }));
        }
        register_tool_search(&mut tools);
        let prompt = deferred_tools_prompt(&tools);
        assert!(prompt.contains("\nbig (41 tools): search with `+big` and keywords"));
        assert!(!prompt.contains("tool_0"));
        assert!(prompt.contains("\ndocs: fetch, search"));
    }
}
