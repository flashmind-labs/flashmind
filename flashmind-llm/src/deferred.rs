//! Deferred tools: definitions a request leaves out of the model's context
//! until a tool search loads them.
//!
//! The model always calls a loaded tool by its own name. Providers differ only
//! in how they reveal it: Claude expands a `tool_reference`, the Responses API
//! runs its own hosted tool search, and the others get it at the end of the
//! request's tool list.

use std::collections::{HashMap, HashSet};

use flashmind_types::{ContentPart, Message, Role, ToolDefinition};

/// The tool whose results load deferred tools.
pub(crate) const TOOL_SEARCH: &str = "tool_search";

/// How a model takes a tool that was loaded after the conversation started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Native {
    /// Claude: tools sent with `defer_loading`, revealed by a `tool_reference`.
    ToolReference,
    /// GPT on the Responses API: the API's hosted `tool_search` loads them.
    HostedSearch,
}

const CLAUDE_FAMILIES: &[&str] = &["opus", "sonnet", "haiku", "fable", "mythos"];
const GPT_VARIANTS: &[&str] = &[
    "astra", "sol", "terra", "luna", "pro", "mini", "nano", "codex",
];

impl Native {
    /// Native loading for a model whose name and version are known to support
    /// it. Any name this does not fully recognize gets `None`, and its loaded
    /// tools go in the tool list, which every model takes.
    pub fn of(model: &str) -> Option<Self> {
        let model = model.trim_start_matches('~');
        let model = model.split_once(':').map_or(model, |(name, _)| name);
        let (vendor, name) = match model.split_once('/') {
            Some((vendor, name)) => (Some(vendor), name),
            None => (None, model),
        };

        if let Some(rest) = name.strip_prefix("claude-") {
            let (family, version) = rest.split_once('-')?;
            let (version, suffix) = version_of(version)?;
            let known = matches!(vendor, None | Some("anthropic"))
                && CLAUDE_FAMILIES.contains(&family)
                && suffix.iter().all(|part| is_date(part));
            return (known && version >= (4, 5)).then_some(Self::ToolReference);
        }

        let (version, suffix) = version_of(name.strip_prefix("gpt-")?)?;
        let known = matches!(vendor, None | Some("openai"))
            && suffix
                .iter()
                .all(|part| GPT_VARIANTS.contains(part) || is_date(part));
        (known && version >= (5, 4)).then_some(Self::HostedSearch)
    }
}

/// Reads `5`, `5.4` or `4-5` off the start of `text`, with the parts after it.
fn version_of(text: &str) -> Option<((u32, u32), Vec<&str>)> {
    let number = |part: &str| {
        (part.len() <= 2 && part.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| part.parse::<u32>().ok())
            .flatten()
    };
    let mut parts = text.split('-').peekable();
    let first = parts.next()?;
    let version = match first.split_once('.') {
        Some((major, minor)) => (number(major)?, number(minor)?),
        None => {
            let minor = parts.peek().and_then(|part| number(part));
            if minor.is_some() {
                parts.next();
            }
            (number(first)?, minor.unwrap_or(0))
        }
    };
    Some((version, parts.collect()))
}

/// Part of a release date: `20251101`, or one piece of `2026-09-22`.
fn is_date(part: &str) -> bool {
    matches!(part.len(), 2 | 4 | 8) && part.bytes().all(|byte| byte.is_ascii_digit())
}

/// Tools that became callable at one point of a conversation.
pub(crate) struct Loaded<'a> {
    /// Index of the last message of the round of tool results that loaded them.
    pub after: usize,
    pub tools: Vec<&'a ToolDefinition>,
}

/// Whether deferred tools can stay hidden: without a tool search to load them,
/// the model could never call them.
pub(crate) fn can_hide(tools: &[ToolDefinition]) -> bool {
    tools
        .iter()
        .any(|tool| tool.name == TOOL_SEARCH && !tool.deferred)
}

/// The deferred tools a tool result refers to. A saved conversation can name
/// tools that no longer exist, and those are left out.
pub(crate) fn references<'a>(
    message: &Message,
    tools: &'a [ToolDefinition],
) -> Vec<&'a ToolDefinition> {
    message
        .parts
        .iter()
        .flatten()
        .filter_map(|part| match part {
            ContentPart::ToolReference { tool_name } => tools
                .iter()
                .find(|tool| tool.deferred && tool.name == *tool_name),
            _ => None,
        })
        .collect()
}

/// The deferred tools `messages` loaded, each once, in the order they came. A
/// tool that was called without being searched for counts as loaded.
pub(crate) fn loads<'a>(messages: &[Message], tools: &'a [ToolDefinition]) -> Vec<Loaded<'a>> {
    let called: HashMap<&str, &str> = messages
        .iter()
        .flat_map(|message| message.tool_calls.iter().flatten())
        .map(|call| (call.id.as_str(), call.name.as_str()))
        .collect();
    let mut seen = HashSet::new();
    let mut loads: Vec<Loaded<'a>> = Vec::new();

    for (index, message) in messages.iter().enumerate() {
        if message.role != Role::Tool {
            continue;
        }

        let answered = message
            .tool_call_id
            .as_deref()
            .and_then(|id| called.get(id))
            .and_then(|name| {
                tools
                    .iter()
                    .find(|tool| tool.deferred && tool.name == *name)
            });
        let new: Vec<_> = references(message, tools)
            .into_iter()
            .chain(answered)
            .filter(|tool| seen.insert(tool.name.as_str()))
            .collect();

        match loads.last_mut() {
            Some(last) if last.after + 1 == index => {
                last.after = index;
                last.tools.extend(new);
            }
            _ => loads.push(Loaded {
                after: index,
                tools: new,
            }),
        }
    }

    loads.retain(|load| !load.tools.is_empty());
    loads
}

/// The tools to list in a request to a provider without deferred loading:
/// loaded ones come last, so the list before them stays the same.
pub(crate) fn visible<'a>(
    messages: &[Message],
    tools: &'a [ToolDefinition],
) -> Vec<&'a ToolDefinition> {
    if !can_hide(tools) {
        return tools.iter().collect();
    }

    tools
        .iter()
        .filter(|tool| !tool.deferred)
        .chain(
            loads(messages, tools)
                .into_iter()
                .flat_map(|load| load.tools),
        )
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use flashmind_types::{CompletionRequest, ToolCall};
    use serde_json::json;

    fn tool(name: &str, deferred: bool) -> ToolDefinition {
        ToolDefinition {
            name: name.into(),
            description: format!("About {name}"),
            parameters: json!({"type": "object"}),
            deferred,
            namespace: None,
        }
    }

    fn call(id: &str, name: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: json!({}),
        }
    }

    fn found(id: &str, names: &[&str]) -> Message {
        let mut message = Message::tool_result(id, "Loaded");
        message.parts = Some(
            names
                .iter()
                .map(|name| ContentPart::ToolReference {
                    tool_name: (*name).into(),
                })
                .collect(),
        );
        message
    }

    /// Two searches: the first loads `docs` in a round with a second call and
    /// names a tool that is gone, the second loads `mail`. `hidden` stays unloaded.
    pub(crate) fn request(model: &str) -> CompletionRequest {
        let mut request = CompletionRequest::new(
            model.parse().unwrap(),
            vec![
                Message::system("system"),
                Message::user("find the page"),
                Message::assistant_with_tool_calls(
                    "",
                    vec![call("c1", "tool_search"), call("c2", "read")],
                ),
                found("c1", &["docs", "gone"]),
                Message::tool_result("c2", "file"),
                Message::assistant_with_tool_calls("", vec![call("c3", "tool_search")]),
                found("c3", &["docs", "mail"]),
            ],
        );
        request.tools = vec![
            tool("docs", true),
            tool("hidden", true),
            tool("mail", true),
            tool("read", false),
            tool("tool_search", false),
        ];
        request
    }

    fn names(tools: &[&ToolDefinition]) -> Vec<String> {
        tools.iter().map(|tool| tool.name.clone()).collect()
    }

    #[test]
    fn only_recognized_model_versions_load_natively() {
        for model in [
            "claude-haiku-4-5-20251001",
            "claude-sonnet-4-6",
            "claude-fable-5-2",
            "claude-opus-5",
            "anthropic/claude-haiku-5.5",
            "~anthropic/claude-opus-5.5:nitro",
        ] {
            assert_eq!(Native::of(model), Some(Native::ToolReference), "{model}");
        }
        for model in [
            "gpt-5.4",
            "gpt-5.4-mini",
            "gpt-6-luna",
            "openai/gpt-6.3-astra",
            "openai/gpt-6-luna-20260922",
            "openai/gpt-6.2-sol-2026-10-01",
        ] {
            assert_eq!(Native::of(model), Some(Native::HostedSearch), "{model}");
        }
        for model in [
            "claude-sonnet-4-20250514",
            "claude-opus-4-1",
            "claude-3-5-haiku",
            "claude-3.7-sonnet",
            "claude-mythos-preview",
            "claude-opus-latest",
            "claude-opus-5.5-custom",
            "claude-novel-6",
            "other/claude-opus-5.5",
            "openai/claude-opus-5.5",
            "gpt-5",
            "gpt-5.2",
            "gpt-4o-mini",
            "openai/gpt-oss-120b",
            "openai/gpt-7-image",
            "openai/gpt-6-luna-decisions",
            "other/gpt-6-luna",
            "z-ai/glm-5.3-flash",
            "google/gemini-4-neon",
            "",
        ] {
            assert_eq!(Native::of(model), None, "{model}");
        }
    }

    #[test]
    fn loaded_tools_come_last_in_the_order_they_were_found() {
        let request = request("openai:example");
        assert_eq!(
            names(&visible(&request.messages, &request.tools)),
            ["read", "tool_search", "docs", "mail"]
        );
        assert_eq!(
            names(&visible(&request.messages[..2], &request.tools)),
            ["read", "tool_search"]
        );
    }

    #[test]
    fn a_tool_called_without_a_search_is_loaded() {
        let mut request = request("openai:example");
        request.messages = vec![
            Message::assistant_with_tool_calls("", vec![call("c1", "hidden")]),
            Message::tool_result("c1", "ran"),
        ];
        assert_eq!(
            names(&visible(&request.messages, &request.tools)),
            ["read", "tool_search", "hidden"]
        );
    }

    #[test]
    fn every_tool_is_listed_without_a_tool_search() {
        let mut request = request("openai:example");
        request.tools.retain(|tool| tool.name != "tool_search");
        assert_eq!(visible(&request.messages, &request.tools).len(), 4);
    }
}
