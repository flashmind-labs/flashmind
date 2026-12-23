//! Loads deferred tools on demand, so their schemas stay out of context
//! until the model needs them.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use flashmind_types::ContentPart;
use flashmind_types::tool::{Tool, ToolConcurrency, ToolContext, ToolRegistry, ToolResult};
use futures_util::StreamExt;
use futures_util::stream::FuturesUnordered;
use serde::Deserialize;
use serde_json::{Value, json};

/// Name of the tool that searches deferred tools, returns their schemas, and loads them natively where supported.
pub const TOOL_SEARCH: &str = "tool_search";
/// Name of the tool that invokes deferred tools by name on any provider.
pub const TOOL_CALL: &str = "tool_call";

const DEFAULT_MAX_RESULTS: usize = 5;
/// Above this many deferred tools, a server is listed by name and count only.
const MAX_LISTED_PER_SERVER: usize = 40;

/// A deferred tool as the search sees it.
struct Entry {
    name: String,
    description: String,
    parameters: Value,
}

/// Finds deferred tools by exact name or keyword, returns their schemas, and
/// emits [`ContentPart::ToolReference`] for providers with native expansion.
pub struct ToolSearchTool {
    entries: Vec<Entry>,
}

/// Invokes one or more deferred tools by name with JSON arguments.
pub struct ToolCallTool {
    tools: HashMap<String, Arc<dyn Tool>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchArgs {
    query: String,
    max_results: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeferredCallItem {
    name: String,
    #[serde(default = "empty_object")]
    arguments: Value,
}

fn empty_object() -> Value {
    json!({})
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CallArgs {
    calls: Option<Vec<DeferredCallItem>>,
    name: Option<String>,
    arguments: Option<Value>,
}

impl CallArgs {
    fn into_calls(self) -> Result<Vec<DeferredCallItem>, String> {
        match (self.calls, self.name) {
            (Some(_), Some(_)) => Err("Use either calls or name/arguments, not both.".into()),
            (Some(calls), None) if calls.is_empty() => Err("calls is empty.".into()),
            (Some(calls), None) => Ok(calls),
            (None, Some(name)) => Ok(vec![DeferredCallItem {
                name,
                arguments: self.arguments.unwrap_or_else(empty_object),
            }]),
            (None, None) => Err("Provide calls or name and arguments.".into()),
        }
    }
}

/// Register [`ToolSearchTool`] and [`ToolCallTool`] over the deferred tools in
/// `tools`, or remove them when none are left. Call again after the deferred
/// set changes.
pub fn register_tool_search(tools: &mut ToolRegistry) {
    let deferred: Vec<Arc<dyn Tool>> = tools
        .list()
        .into_iter()
        .filter_map(|name| tools.get(name).cloned())
        .filter(|tool| tool.deferred())
        .collect();
    if deferred.is_empty() {
        tools.retain(|name| !matches!(name, TOOL_SEARCH | TOOL_CALL));
        return;
    }
    let search_entries: Vec<Entry> = deferred
        .iter()
        .map(|tool| Entry {
            name: tool.name().to_owned(),
            description: tool.description().to_owned(),
            parameters: tool.parameters(),
        })
        .collect();
    let call_map: HashMap<String, Arc<dyn Tool>> = deferred
        .into_iter()
        .map(|tool| (tool.name().to_owned(), tool))
        .collect();
    tools.register(Arc::new(ToolSearchTool {
        entries: search_entries,
    }));
    tools.register(Arc::new(ToolCallTool { tools: call_map }));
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
        "\n\n# Deferred tools\n\nNames only. Call `{TOOL_SEARCH}` (`select:a,b` or keywords) for \
         schemas, then `{TOOL_CALL}` to invoke. MCP full name: `mcp__<server>__<tool>`.\n"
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

impl ToolSearchTool {
    /// Tools named by `select:a,b`, or the best keyword matches.
    fn find(&self, query: &str, max_results: usize) -> Vec<&Entry> {
        if let Some(names) = query.trim().strip_prefix("select:") {
            return names
                .split(',')
                .map(str::trim)
                .filter_map(|name| self.entries.iter().find(|entry| entry.name == name))
                .collect();
        }
        let terms: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
        let mut scored: Vec<(usize, &Entry)> = self
            .entries
            .iter()
            .filter_map(|entry| Some((score(entry, &terms)?, entry)))
            .filter(|(score, _)| *score > 0)
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        scored
            .into_iter()
            .take(max_results)
            .map(|(_, entry)| entry)
            .collect()
    }
}

/// How well `entry` matches `terms`: two points for each term in its name,
/// one for each in its description. A `+term` must be in the name, or the
/// entry does not match at all.
fn score(entry: &Entry, terms: &[String]) -> Option<usize> {
    let name = entry.name.to_lowercase();
    let description = entry.description.to_lowercase();
    let mut total = 0;
    for term in terms {
        if let Some(required) = term.strip_prefix('+') {
            if !name.contains(required) {
                return None;
            }
            total += 2;
        } else if name.contains(term.as_str()) {
            total += 2;
        } else if description.contains(term.as_str()) {
            total += 1;
        }
    }
    Some(total)
}

#[async_trait]
impl Tool for ToolSearchTool {
    fn name(&self) -> &str {
        TOOL_SEARCH
    }

    fn description(&self) -> &str {
        "Load deferred tool schemas by `select:a,b` or keywords (`+word` requires word in name). Invoke matched tools with `tool_call`."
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
        let found = self.find(&args.query, max_results);
        if found.is_empty() {
            return Ok(ToolResult::success(
                ctx.tool_call_id,
                format!("No deferred tools match `{}`.", args.query),
            ));
        }
        let mut text = String::from("Loaded deferred tools (invoke via `tool_call`):");
        for entry in &found {
            let schema = serde_json::to_string(&entry.parameters).unwrap_or_default();
            text.push_str(&format!(
                "\n- {}: {}\n  parameters: {}",
                entry.name,
                entry.description.trim(),
                schema
            ));
        }
        let mut content = vec![ContentPart::Text { text }];
        content.extend(found.iter().map(|entry| ContentPart::ToolReference {
            tool_name: entry.name.clone(),
        }));
        Ok(ToolResult::success_with_content(ctx.tool_call_id, content))
    }
}

#[async_trait]
impl Tool for ToolCallTool {
    fn concurrent(&self) -> bool {
        true
    }

    fn concurrency(&self, args: &Value, working_dir: Option<&PathBuf>) -> ToolConcurrency {
        let Ok(parsed) = serde_json::from_value::<CallArgs>(args.clone()) else {
            return ToolConcurrency::Parallel;
        };
        let Ok(calls) = parsed.into_calls() else {
            return ToolConcurrency::Parallel;
        };
        let mut read_keys = Vec::new();
        let mut write_keys = Vec::new();
        for item in calls {
            let Some(tool) = self.tools.get(&item.name) else {
                continue;
            };
            match tool.concurrency(&item.arguments, working_dir) {
                ToolConcurrency::Parallel => {}
                ToolConcurrency::ReadKeys(keys) => read_keys.extend(keys),
                ToolConcurrency::WriteKeys(keys) => write_keys.extend(keys),
                ToolConcurrency::Serial => return ToolConcurrency::Serial,
            }
        }
        if !write_keys.is_empty() {
            write_keys.extend(read_keys);
            ToolConcurrency::WriteKeys(write_keys)
        } else if !read_keys.is_empty() {
            ToolConcurrency::ReadKeys(read_keys)
        } else {
            ToolConcurrency::Parallel
        }
    }

    fn name(&self) -> &str {
        TOOL_CALL
    }

    fn description(&self) -> &str {
        "Invoke one or more deferred tools by exact name with JSON arguments."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "name": {"type": "string"},
                            "arguments": {"type": "object"}
                        },
                        "required": ["name", "arguments"]
                    },
                    "description": "Deferred tool calls to run (independent calls run in parallel)."
                }
            },
            "required": ["calls"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: CallArgs = ctx.parse_args(TOOL_CALL)?;
        let calls = match args.into_calls() {
            Ok(calls) => calls,
            Err(error) => return Ok(ToolResult::failure(ctx.tool_call_id, error)),
        };

        let make_child_ctx = |call_args: Value| {
            let mut child = ToolContext::new(
                ctx.tool_call_id,
                call_args,
                ctx.working_dir,
                ctx.cancel_token(),
            );
            if let Some(llm) = ctx.llm {
                child = child.with_llm(llm);
            }
            if let Some(provider) = ctx.provider.clone() {
                child = child.with_provider(provider);
            }
            if let Some(progress) = ctx.progress_sender() {
                child = child.with_progress(progress);
            }
            if let Some(bg) = ctx.background_request() {
                child = child.with_background_request(bg);
            }
            child
        };

        if calls.len() == 1 {
            let item = calls.into_iter().next().unwrap();
            let Some(tool) = self.tools.get(&item.name) else {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("Unknown deferred tool `{}`.", item.name),
                ));
            };
            return tool.execute(make_child_ctx(item.arguments)).await;
        }

        let batches =
            ToolConcurrency::partition_batches(calls.into_iter().enumerate(), |(_, item)| {
                self.tools
                    .get(&item.name)
                    .map_or(ToolConcurrency::Parallel, |tool| {
                        tool.concurrency(&item.arguments, ctx.working_dir)
                    })
            });

        let mut outcomes: Vec<(usize, String, Result<ToolResult, String>)> = Vec::new();
        for batch in batches {
            let mut running: FuturesUnordered<_> = batch
                .into_iter()
                .map(|(idx, item)| {
                    let tool = self.tools.get(&item.name).cloned();
                    let child_ctx = make_child_ctx(item.arguments);
                    let name = item.name;
                    async move {
                        let Some(tool) = tool else {
                            return (idx, name, Err("Unknown deferred tool.".to_owned()));
                        };
                        match tool.execute(child_ctx).await {
                            Ok(result) => (idx, name, Ok(result)),
                            Err(error) => (idx, name, Err(format!("{error:#}"))),
                        }
                    }
                })
                .collect();
            while let Some(done) = running.next().await {
                outcomes.push(done);
            }
        }
        outcomes.sort_unstable_by_key(|(idx, _, _)| *idx);

        let mut sections = Vec::with_capacity(outcomes.len());
        let mut diffs = Vec::new();
        let mut last_working_dir = None;
        let mut any_failed = false;
        for (_, name, outcome) in outcomes {
            match outcome {
                Ok(result) => {
                    if !result.is_success() {
                        any_failed = true;
                    }
                    if let Some(wd) = result.working_dir() {
                        last_working_dir = Some(wd.to_path_buf());
                    }
                    diffs.extend(result.diffs().iter().cloned());
                    sections.push(format!("==> {name} <==\n{}", result.output()));
                }
                Err(error) => {
                    any_failed = true;
                    sections.push(format!("==> {name} <==\nError: {error}"));
                }
            }
        }
        let body = sections.join("\n\n");
        let mut result = if any_failed {
            ToolResult::failure(ctx.tool_call_id, body)
        } else if diffs.is_empty() {
            ToolResult::success(ctx.tool_call_id, body)
        } else {
            ToolResult::success_with_diffs(ctx.tool_call_id, body, diffs)
        };
        if let Some(wd) = last_working_dir {
            result = result.with_working_dir(wd);
        }
        Ok(result)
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
        assert!(result.output().contains("mcp__mail__send: Send an email"));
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
        assert!(!tools.get(TOOL_CALL).unwrap().deferred());
        tools.retain(|name| !name.starts_with("mcp__"));
        register_tool_search(&mut tools);
        assert!(!tools.contains(TOOL_SEARCH));
        assert!(!tools.contains(TOOL_CALL));
        assert!(deferred_tools_prompt(&tools).is_empty());
    }

    #[tokio::test]
    async fn search_returns_schemas_and_call_invokes_deferred_tools() {
        let tools = registry();
        let cancel = CancellationToken::new();
        let desc = search(&tools, json!({"query": "select:mcp__docs__search"})).await;
        assert!(desc.is_success());
        assert!(desc.output().contains("Search the documentation"));
        assert!(desc.output().contains("\"type\":\"object\""));

        let ran = tools
            .get(TOOL_CALL)
            .unwrap()
            .execute(ToolContext::new(
                "call_run",
                json!({"calls": [{"name": "mcp__mail__send", "arguments": {}}]}),
                None,
                &cancel,
            ))
            .await
            .unwrap();
        assert!(ran.is_success());
        assert_eq!(ran.output(), "ran");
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
