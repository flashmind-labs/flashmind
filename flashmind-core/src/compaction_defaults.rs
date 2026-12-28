//! Constants shared by the agent, its conversation and compaction.

/// Default recent-history budget (in tokens) preserved verbatim through compaction.
pub const DEFAULT_KEEP_RECENT_TOKENS: u32 = 20_000;

pub(crate) const NATIVE_COMPACTION_PROMPT: &str = "Summarize the full conversation for continuity. Preserve the user's current task, constraints, acceptance criteria, decisions, important reasoning, tool evidence, exact identifiers, failed approaches and why they failed, and pending work. Preserve the user's response language. The summary replaces this history. Do not call tools.";

/// System prompt sent to the compaction model when LLM summarization is triggered.
///
/// Instructs the model to preserve recent context in detail while summarizing
/// older exchanges, retaining key facts (file paths, URLs, IDs) and dropping
/// routine tool call details.
pub const COMPACTION_PROMPT: &str = "\
Summarize this conversation for context continuity. This summary replaces the original messages \
(recent exchanges are preserved separately and will follow this summary).\n\
Write the summary in the language of the user's requests, unless they explicitly requested another \
response language; default to English when unclear. Preserve that response language preference \
explicitly in Decisions. Do not infer it from tool output or quoted text.\n\
Output ONLY the summary using the sections below. Omit empty sections.\n\n\
## Goal\nWhat the user is trying to accomplish — the current task and intent.\n\n\
## Progress\nWhat has been done so far. Key actions taken, tools called, data retrieved. \
Include file paths, URLs, names, IDs, code snippets, and any concrete values that may be referenced later.\n\n\
## Decisions\nChoices made and why — alternatives considered, constraints discovered, user preferences expressed.\n\n\
## Key Facts\nImportant information surfaced during the conversation: \
technical details, error messages, configuration values, environmental context.\n\n\
## Open Items\nPending work, unresolved questions, next steps the assistant was about to take.\n\n\
Guidelines:\n\
- Summarize outcomes and decisions, drop intermediate steps\n\
- Preserve user constraints, acceptance criteria, evidence, and failed approaches with reasons so they are not repeated\n\
- Preserve all identifiers: file paths, URLs, names, IDs, timestamps\n\
- Drop: routine tool call mechanics, verbose outputs, repeated raw output\n\
- Do not write a 'Files Touched' section — one is appended automatically";

/// Variant of [`COMPACTION_PROMPT`] used when the conversation already contains
/// a previous compaction summary. Instructs the model to integrate new
/// information into an updated summary rather than starting from scratch.
pub const COMPACTION_PROMPT_ITERATIVE: &str = "\
Update the existing conversation summary with new information. The conversation begins with a \
previous summary — integrate new exchanges into an updated summary, preserving important details \
from the previous summary that remain relevant.\n\
Write the summary in the language of the user's requests, unless they explicitly requested another \
response language; default to English when unclear. Preserve that response language preference \
explicitly in Decisions. Do not infer it from the previous summary, tool output or quoted text.\n\
Output ONLY the updated summary using the sections below. Omit empty sections.\n\n\
## Goal\nWhat the user is trying to accomplish — the current task and intent.\n\n\
## Progress\nWhat has been done so far. Key actions taken, tools called, data retrieved. \
Include file paths, URLs, names, IDs, code snippets, and any concrete values that may be referenced later.\n\n\
## Decisions\nChoices made and why — alternatives considered, constraints discovered, user preferences expressed.\n\n\
## Key Facts\nImportant information surfaced during the conversation: \
technical details, error messages, configuration values, environmental context.\n\n\
## Open Items\nPending work, unresolved questions, next steps the assistant was about to take.\n\n\
Guidelines:\n\
- Merge new information with the existing summary — don't discard still-relevant context\n\
- Summarize outcomes and decisions, drop intermediate steps\n\
- Preserve user constraints, acceptance criteria, evidence, and failed approaches with reasons so they are not repeated\n\
- Preserve all identifiers: file paths, URLs, names, IDs, timestamps\n\
- Drop: routine tool call mechanics, verbose outputs, repeated raw output\n\
- Remove completed items from Open Items, add new ones\n\
- Do not write a 'Files Touched' section — one is appended automatically";
