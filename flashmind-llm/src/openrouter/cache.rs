//! Prompt caching per model family on OpenRouter.
//!
//! See <https://openrouter.ai/docs/features/prompt-caching>. Families that
//! cache on their own (OpenAI, DeepSeek, Grok, Moonshot, Groq, Z.AI, Gemini 4)
//! only need a prefix that does not change between requests; the others take
//! `cache_control` breakpoints. Gemini 4 takes none: Google caches it
//! implicitly only.

use std::mem;

use crate::wire_types::{ApiCacheControl, ApiContent, ApiContentPart, ApiMessage};

/// What a model family needs to cache a conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(super) struct CacheScheme {
    /// Top-level `cache_control`: OpenRouter puts it on the last cacheable
    /// block, so it rolls forward with the conversation.
    pub automatic: Option<ApiCacheControl>,
    /// Breakpoint at the end of the leading system messages.
    pub system: Option<ApiCacheControl>,
    /// Leading system text shorter than this gets no system breakpoint.
    pub min_system_chars: usize,
    /// Breakpoint on the last user message that the previous request also
    /// ended after, so a turn with many tool results still reads the turn's
    /// start when the rolling breakpoint can no longer look back that far.
    pub turn_start: Option<ApiCacheControl>,
    /// Send the session id as `prompt_cache_key`, which OpenAI uses to route
    /// requests with the same prefix to the same cache.
    pub cache_key: bool,
    /// Send system and developer notes after the system prompt as user
    /// text. Gemini has one system instruction, and a note folded into it
    /// would change the start of every later request.
    pub notes_as_user: bool,
}

/// Anthropic caches tools, then system, then messages. The one-hour
/// breakpoint covers the tool definitions and the system prompt, which later
/// sessions in the same directory share. Longer lifetimes must come first, and
/// Anthropic allows four breakpoints; this uses three.
const ANTHROPIC: CacheScheme = CacheScheme {
    automatic: Some(ApiCacheControl::EPHEMERAL),
    system: Some(ApiCacheControl::ONE_HOUR),
    min_system_chars: 0,
    turn_start: Some(ApiCacheControl::EPHEMERAL),
    cache_key: false,
    notes_as_user: false,
};

/// Gemini 2.5 and 3 take explicit breakpoints, but OpenRouter uses only the
/// last one, a write costs the full input price and its five minutes do not
/// refresh. A breakpoint on a later message would be a new prefix, and a new
/// full-price write, on every request. The system prompt is the one prefix
/// that repeats, so it is written once per five minutes and read in between;
/// the rest is left to implicit caching. Gemini needs 4096 tokens to cache
/// (about 3.2 characters each), below that the breakpoint would fail.
const GEMINI_EXPLICIT: CacheScheme = CacheScheme {
    system: Some(ApiCacheControl::EPHEMERAL),
    min_system_chars: 16_384,
    ..GEMINI
};

/// Gemini 4 caches implicitly only, from the first token that differs.
const GEMINI: CacheScheme = CacheScheme {
    automatic: None,
    system: None,
    min_system_chars: 0,
    turn_start: None,
    cache_key: false,
    notes_as_user: true,
};

/// Alibaba's Qwen models cache only with Anthropic-style breakpoints that
/// last five minutes.
const QWEN: CacheScheme = CacheScheme {
    automatic: None,
    system: Some(ApiCacheControl::EPHEMERAL),
    min_system_chars: 4_096,
    turn_start: None,
    cache_key: false,
    notes_as_user: false,
};

/// OpenAI caches automatically. A `cache_control` block would become an
/// explicit breakpoint, which turns off its automatic ones and bills writes.
const OPENAI: CacheScheme = CacheScheme {
    automatic: None,
    system: None,
    min_system_chars: 0,
    turn_start: None,
    cache_key: true,
    notes_as_user: false,
};

/// Model slug prefixes and their scheme; the first match wins. Anything else
/// gets no breakpoints.
const SCHEMES: &[(&str, CacheScheme)] = &[
    ("anthropic/", ANTHROPIC),
    ("google/gemini-2.5", GEMINI_EXPLICIT),
    ("google/gemini-3", GEMINI_EXPLICIT),
    ("google/", GEMINI),
    ("qwen/", QWEN),
    ("openai/", OPENAI),
];

impl CacheScheme {
    /// The scheme for an OpenRouter model slug such as `anthropic/claude-x`.
    pub(super) fn for_model(slug: &str) -> Self {
        let slug = slug.trim_start_matches('~');
        SCHEMES
            .iter()
            .find(|(prefix, _)| slug.starts_with(prefix))
            .map(|(_, scheme)| *scheme)
            .unwrap_or_default()
    }

    /// Puts this scheme's breakpoints on `messages`.
    pub(super) fn mark(&self, messages: &mut [ApiMessage]) {
        let leading = messages
            .iter()
            .take_while(|message| message.role == "system")
            .count();
        if self.notes_as_user {
            for message in &mut messages[leading..] {
                note_as_user(message);
            }
        }
        if let Some(control) = self.system
            && let Some(last) = leading.checked_sub(1)
            && system_chars(&messages[..leading]) >= self.min_system_chars
        {
            mark_message(&mut messages[last], control);
        }
        if let Some(control) = self.turn_start
            && let Some(index) = turn_start(messages, leading)
        {
            mark_message(&mut messages[index], control);
        }
    }
}

fn system_chars(messages: &[ApiMessage]) -> usize {
    messages
        .iter()
        .map(|message| match &message.content {
            ApiContent::Text(text) => text.len(),
            ApiContent::Parts(parts) => parts
                .iter()
                .map(|part| match part {
                    ApiContentPart::Text { text, .. } => text.len(),
                    _ => 0,
                })
                .sum(),
            ApiContent::NativeParts(_) => 0,
        })
        .sum()
}

/// The last user message after the system prompt that is not the newest
/// message: the request before this one ended at or after it.
fn turn_start(messages: &[ApiMessage], leading: usize) -> Option<usize> {
    let last = messages.len().checked_sub(1)?;
    (leading..last)
        .rev()
        .find(|&index| messages[index].role == "user")
}

/// Sends a system or developer note as user text, marked as from the system.
fn note_as_user(message: &mut ApiMessage) {
    if message.role != "system" && message.role != "developer" {
        return;
    }
    message.role = "user".into();
    if let ApiContent::Text(text) = &mut message.content {
        *text = format!("<system>\n{text}\n</system>");
    }
}

/// Ends a cached prefix at the last text of `message`.
fn mark_message(message: &mut ApiMessage, control: ApiCacheControl) {
    match &mut message.content {
        ApiContent::Text(text) if text.is_empty() => {}
        ApiContent::Text(text) => {
            let text = mem::take(text);
            message.content = ApiContent::Parts(vec![ApiContentPart::Text {
                text,
                cache_control: Some(control),
            }]);
        }
        ApiContent::Parts(parts) => {
            if let Some(ApiContentPart::Text { cache_control, .. }) = parts.last_mut() {
                *cache_control = Some(control);
            }
        }
        ApiContent::NativeParts(_) => {}
    }
}
