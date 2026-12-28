//! Proactive context compaction when token usage exceeds threshold.
//!
//! The [`try_compact`] function is called after each LLM response.
//! Native provider checkpoints take precedence over local text summaries.
//! Failed or empty results leave the conversation unchanged.
//!
//! # When compaction triggers
//!
//! - **Proactive**: Prompt tokens exceed `context_window - reserve_tokens` (after any turn)
//! - **Reactive**: Model returns `finish_reason=Length` without explicit `max_tokens` set

use std::sync::Arc;

use futures_util::Stream;

use flashmind_types::{AgentEvent, LlmProvider, Model};

pub use crate::compaction_defaults::{COMPACTION_PROMPT, COMPACTION_PROMPT_ITERATIVE};
use crate::conversation::{Conversation, PartFailed};

/// Summarize the full conversation when the user explicitly requests compaction.
/// Failed or empty summaries leave the conversation unchanged.
pub fn compact_manually<'a>(
    conversation: &'a mut Conversation,
    provider: &'a dyn LlmProvider,
    model: &'a Model,
) -> impl Stream<Item = AgentEvent> + 'a {
    async_stream::stream! {
        let entries_before = conversation.to_messages_for_model(model).len();
        if !conversation.has_compaction_input(0) {
            yield AgentEvent::Status("Nothing to summarize.".into());
            return;
        }
        metrics::counter!("agent.compactions.triggered").increment(1);
        match conversation.compact_with_llm_keeping(provider, model, 0).await {
            Ok(Some(result)) => {
                record_success(entries_before, conversation.to_messages_for_model(model).len());
                if result.usage.total_tokens > 0 || result.usage.billed_usd.is_some() {
                    yield AgentEvent::CompactionUsage { model: model.clone(), usage: result.usage };
                }
                yield AgentEvent::Compacted(result.summary);
            }
            Ok(None) => {
                metrics::counter!("agent.compactions.failed").increment(1);
                yield AgentEvent::Status("No summary produced; conversation unchanged.".into());
            }
            Err(error) => {
                metrics::counter!("agent.compactions.failed").increment(1);
                if let Some(event) = paid(&error, model) {
                    yield event;
                }
                yield AgentEvent::Error(format!("Compaction failed: {error}. Conversation unchanged."));
            }
        }
    }
}

/// Compact the conversation when the caller's token threshold is reached.
///
/// Returns a stream that yields `Compacted` (with the summary text) once done,
/// or `Error` if summarization fails. Failure preserves the conversation.
/// The caller must drive the stream to completion before the next turn begins.
pub fn try_compact<'a>(
    conversation: &'a mut Conversation,
    estimated_tokens: u32,
    context_window: u32,
    keep_recent_tokens: u32,
    compaction_provider: &'a dyn LlmProvider,
    compaction_model: &'a Model,
) -> impl Stream<Item = AgentEvent> + 'a {
    async_stream::stream! {
        let pct = (estimated_tokens as f64 / context_window as f64 * 100.0) as u32;
        let entries_before = conversation.to_messages_for_model(compaction_model).len();
        metrics::counter!("agent.compactions.triggered").increment(1);
        tracing::debug!(
            "Compaction triggered: {pct}% capacity ({estimated_tokens}/{context_window} tokens), {entries_before} entries"
        );

        let has_older_history = conversation.has_compaction_input(keep_recent_tokens);

        match conversation
            .compact_with_llm_keeping_tokens(compaction_provider, compaction_model, keep_recent_tokens)
            .await
        {
            Ok(Some(result)) => {
                record_success(entries_before, conversation.to_messages_for_model(compaction_model).len());
                if result.usage.total_tokens > 0 || result.usage.billed_usd.is_some() {
                    yield AgentEvent::CompactionUsage { model: compaction_model.clone(), usage: result.usage };
                }
                yield AgentEvent::Compacted(result.summary);
            }
            Ok(None) if !has_older_history => {
                yield AgentEvent::Status("No older history to summarize; recent conversation preserved.".into());
            }
            Ok(None) => {
                metrics::counter!("agent.compactions.failed").increment(1);
                yield AgentEvent::Error("Compaction produced no summary. Conversation unchanged.".into());
            }
            Err(error) => {
                metrics::counter!("agent.compactions.failed").increment(1);
                if let Some(event) = paid(&error, compaction_model) {
                    yield event;
                }
                yield AgentEvent::Error(format!("Compaction failed using {compaction_model}: {error}. Conversation unchanged."));
            }
        }
    }
}

/// The usage of the parts that were summarized before `error` ended it.
pub(crate) fn paid(error: &anyhow::Error, model: &Model) -> Option<AgentEvent> {
    let usage = error.downcast_ref::<PartFailed>()?.usage.clone();
    Some(AgentEvent::CompactionUsage {
        model: model.clone(),
        usage,
    })
}

/// A model that can write a summary, with its provider.
pub(crate) type Summarizer = (Arc<dyn LlmProvider>, Model);

/// Make room for input the model has not seen, which starts at `input_from`.
/// The result is for `model` and its `context_window`.
/// The `summarizers` are tried in order. A failure keeps the conversation, and
/// the request goes out as it is.
pub(crate) fn make_room<'a>(
    conversation: &'a mut Conversation,
    input_from: usize,
    keep_recent_tokens: u32,
    model: &'a Model,
    context_window: u32,
    summarizers: &'a [Summarizer],
) -> impl Stream<Item = AgentEvent> + 'a {
    async_stream::stream! {
        let entries_before = conversation.entries().len();
        for (provider, summarizer) in summarizers {
            metrics::counter!("agent.compactions.triggered").increment(1);
            let native = summarizer == model;
            let result = conversation
                .compact_before_input(
                    &**provider, summarizer, input_from, keep_recent_tokens, context_window, native,
                )
                .await;
            let reason = match result {
                Ok(Some(result)) => {
                    record_success(entries_before, conversation.entries().len());
                    if result.usage.total_tokens > 0 || result.usage.billed_usd.is_some() {
                        yield AgentEvent::CompactionUsage { model: summarizer.clone(), usage: result.usage };
                    }
                    yield AgentEvent::Compacted(result.summary);
                    return;
                }
                Ok(None) => "no summary produced".to_owned(),
                Err(error) => {
                    if let Some(event) = paid(&error, summarizer) {
                        yield event;
                    }
                    error.to_string()
                }
            };
            metrics::counter!("agent.compactions.failed").increment(1);
            yield AgentEvent::Status(format!("Compaction failed using {summarizer}: {reason}. Conversation unchanged."));
        }
    }
}

/// Metrics and log line for an LLM compaction that produced a summary.
fn record_success(entries_before: usize, entries_after: usize) {
    metrics::counter!("agent.compactions.succeeded").increment(1);
    metrics::gauge!("agent.compaction.entries_before").set(entries_before as f64);
    metrics::gauge!("agent.compaction.entries_after").set(entries_after as f64);
    tracing::debug!("Compaction complete: {entries_before} -> {entries_after} entries");
}
