//! Error recovery shared by the agent loop and interactive callers.

use flashmind_types::{
    AgentEvent, AgentStream, LlmError, LlmErrorKind, Model, Outcome, ProviderUnreachable,
    ReasoningLevel,
};
use std::time::Duration;
use tokio::sync::watch;
use tokio::time::Instant;

use crate::{Agent, CancellationToken, Conversation, ConversationEntry, handle_llm_error};

const MAX_STREAM_RETRIES: u8 = 10;
const MAX_STREAM_RETRY_DELAY: Duration = Duration::from_secs(60);
/// First wait while the network is away. Each next one is twice as long.
const NETWORK_WAIT: Duration = Duration::from_secs(5);
/// A dropped model call this long with no content is a long drop.
const LONG_STREAM: Duration = Duration::from_secs(60);
const SMALLER_STEPS_NOTE: &str = "Your last two responses were cut off by the provider after several minutes of reasoning without any output. Work in smaller steps: reason briefly, then emit a tool call or a short answer, and continue from the result.";
/// How much of a provider's error message is logged.
const MAX_LOGGED_ERROR: usize = 500;
/// How much of it a retry notice shows.
const MAX_SHOWN_ERROR: usize = 200;

/// The provider's error as a retry notice shows it: one sentence, clipped.
fn shown(reason: &str) -> String {
    let line = reason
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_default();
    let mut shown: String = line.chars().take(MAX_SHOWN_ERROR).collect();
    if shown.len() < line.len() {
        shown.push_str("...");
    } else if !shown.ends_with(['.', '!', '?']) {
        shown.push('.');
    }
    shown
}

/// Compaction attempts and stream retries since the last completed response.
#[derive(Default)]
pub struct RecoveryAttempts {
    compactions: u8,
    stream_retries: u8,
    /// Long drops since the last success. A short drop does not reset it.
    long_drops: u8,
    /// Length of the latest long drop.
    long_drop: Duration,
    /// Whether the latest failed model call was a long drop.
    last_drop_long: bool,
    /// The reasoning level the rest of the run uses for a model after
    /// repeated long drops.
    lowered: Option<(Model, ReasoningLevel)>,
    /// How long to wait while the network is away. Zero counts it as any
    /// other failure.
    pub(crate) network_limit: Duration,
    /// Waits for the network since the last completed response.
    network_waits: u8,
    /// When the first of them started.
    offline_since: Option<Instant>,
    /// Whether the user has a message for the next request.
    pub(crate) message_waiting: Option<watch::Receiver<bool>>,
}

impl RecoveryAttempts {
    /// A completed response gives the next request fresh compaction and
    /// stream retry budgets, so a long tool loop can recover more than twice.
    pub fn record_success(&mut self) {
        if self.stream_retries > 0 {
            tracing::info!(retries = self.stream_retries, "LLM stream recovered");
        }
        self.compactions = 0;
        self.stream_retries = 0;
        self.network_waits = 0;
        self.offline_since = None;
        self.long_drops = 0;
    }

    /// A model call failed after `elapsed`. Reasoning for a long time with
    /// nothing produced counts toward lowering the reasoning level.
    pub fn record_drop(&mut self, elapsed: Duration, produced_output: bool) {
        self.last_drop_long = elapsed >= LONG_STREAM && !produced_output;
        if self.last_drop_long {
            self.long_drops = self.long_drops.saturating_add(1);
            self.long_drop = elapsed;
        }
    }

    /// The level to request from `model` when `configured` is its setting.
    pub(crate) fn effective(&self, model: &Model, configured: ReasoningLevel) -> ReasoningLevel {
        match &self.lowered {
            Some((lowered_for, level)) if lowered_for == model => (*level).min(configured),
            _ => configured,
        }
    }
}

/// Wait before the next request, or until the user has something to add to it.
/// Returns `false` if the turn was cancelled.
async fn wait_to_retry(
    delay: Duration,
    cancel: &CancellationToken,
    attempts: &mut RecoveryAttempts,
) -> bool {
    let message = async {
        if let Some(waiting) = &mut attempts.message_waiting
            && waiting.wait_for(|waiting| *waiting).await.is_ok()
        {
            return;
        }
        // Nobody can send one.
        std::future::pending().await
    };
    tokio::select! {
        biased;
        _ = cancel.cancelled() => false,
        () = message => true,
        _ = tokio::time::sleep(delay) => true,
    }
}

impl Agent {
    /// Recover context errors, retry broken streams, or remove rejected binary
    /// attachments. The result says whether the caller should retry the turn.
    pub fn recover<'a>(
        &'a self,
        conversation: &'a mut Conversation,
        cancel: &'a CancellationToken,
        error: &'a anyhow::Error,
        attempts: &'a mut RecoveryAttempts,
    ) -> AgentStream<'a, AgentEvent, bool> {
        AgentStream::new(async_stream::stream! {
            if cancel.is_cancelled() {
                yield Outcome::Done(false);
                return;
            }
            let llm_error = error.downcast_ref::<LlmError>();
            let kind = llm_error.map_or(LlmErrorKind::Other, |error| error.kind);
            // The provider's own words, clipped in case they echo the request.
            let reason: String = format!("{error:#}").chars().take(MAX_LOGGED_ERROR).collect();
            tracing::warn!(kind = kind.as_str(), model = %self.llm().model, error = %reason, "LLM request failed");
            // A refusal or content filter replays identically, so report it once
            // instead of spending the retry budget on it. Bad credentials or a
            // wrong model setting fail the same way every time.
            if matches!(kind, LlmErrorKind::ContentFiltered | LlmErrorKind::Configuration) {
                yield Outcome::Done(false);
                return;
            }
            // Rejected content: send the request again without its attachments,
            // and failing that, with the history summarized.
            if matches!(kind, LlmErrorKind::InvalidRequest | LlmErrorKind::Other)
                && conversation.strip_binary_parts() > 0
            {
                yield Outcome::Item(AgentEvent::Status("Model rejected request, stripped images/documents and retrying...".into()));
                yield Outcome::Done(true);
                return;
            }
            let compacts = llm_error.is_some_and(LlmError::is_recoverable)
                || kind == LlmErrorKind::InvalidRequest;
            if compacts && attempts.compactions < 2 {
                attempts.compactions += 1;
                let mut recovery = handle_llm_error(
                    conversation,
                    self.provider(),
                    &self.llm().model,
                    cancel,
                    attempts.compactions,
                );
                let mut compacted = false;
                loop {
                    let event = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => {
                            yield Outcome::Done(false);
                            return;
                        }
                        event = recovery.next() => event,
                    };
                    match event {
                        Some(event) => {
                            compacted |= matches!(event, AgentEvent::Compacted(_));
                            yield Outcome::Item(event);
                        }
                        None => break,
                    }
                }
                yield Outcome::Done(compacted);
                return;
            }
            // Without a network every retry fails the same way, and none of
            // them reaches the provider, so they do not count.
            if !attempts.network_limit.is_zero()
                && error.downcast_ref::<ProviderUnreachable>().is_some_and(|error| !error.local)
            {
                let since = *attempts.offline_since.get_or_insert_with(Instant::now);
                if since.elapsed() >= attempts.network_limit {
                    yield Outcome::Item(AgentEvent::Status(format!(
                        "Gave up after {} min without a connection. Last error: {}",
                        since.elapsed().as_secs() / 60,
                        shown(&format!("{error}: {}", error.root_cause())),
                    )));
                    yield Outcome::Done(false);
                    return;
                }
                let delay = NETWORK_WAIT
                    .saturating_mul(1 << attempts.network_waits.min(4))
                    .min(MAX_STREAM_RETRY_DELAY);
                attempts.network_waits = attempts.network_waits.saturating_add(1);
                yield Outcome::Item(AgentEvent::Status(format!(
                    "{} Waiting for the network, trying again in {}s.",
                    shown(&format!("{error}: {}", error.root_cause())),
                    delay.as_secs(),
                )));
                yield Outcome::Done(wait_to_retry(delay, cancel, attempts).await);
                return;
            }
            if matches!(kind, LlmErrorKind::StreamError | LlmErrorKind::RateLimited) {
                if attempts.stream_retries >= MAX_STREAM_RETRIES {
                    tracing::warn!(model = %self.llm().model, attempts = attempts.stream_retries, "LLM stream retry limit reached");
                    yield Outcome::Item(AgentEvent::Status(format!(
                        "Gave up after {MAX_STREAM_RETRIES} retries. Last error: {}",
                        shown(&reason),
                    )));
                    yield Outcome::Done(false);
                    return;
                }
                attempts.stream_retries += 1;
                let delay = Duration::from_secs(1 << attempts.stream_retries)
                    .min(MAX_STREAM_RETRY_DELAY);
                tracing::warn!(
                    attempt = attempts.stream_retries,
                    max_retries = MAX_STREAM_RETRIES,
                    delay_secs = delay.as_secs(),
                    model = %self.llm().model,
                    error = %error,
                    "Retrying interrupted LLM stream"
                );
                if attempts.last_drop_long
                    && attempts.long_drops >= 2
                    && attempts.long_drops.is_multiple_of(2)
                {
                    let model = &self.llm().model;
                    let level = attempts.effective(model, self.llm().reasoning).lower();
                    if let Some(level) = level {
                        attempts.lowered = Some((model.clone(), level));
                    }
                    conversation.add(ConversationEntry::system_message(SMALLER_STEPS_NOTE));
                    let with = level.map_or(String::new(), |level| format!(" with {} thinking", level.label()));
                    yield Outcome::Item(AgentEvent::Status(format!(
                        "{} Stream dropped twice after {} min without output; retrying in {}s{with} and smaller steps ({}/{MAX_STREAM_RETRIES}).",
                        shown(&reason),
                        attempts.long_drop.as_secs() / 60,
                        delay.as_secs(),
                        attempts.stream_retries,
                    )));
                } else {
                    yield Outcome::Item(AgentEvent::Status(format!(
                        "{} Retrying in {}s ({}/{MAX_STREAM_RETRIES}).",
                        shown(&reason), delay.as_secs(), attempts.stream_retries,
                    )));
                }
                yield Outcome::Done(wait_to_retry(delay, cancel, attempts).await);
                return;
            }
            yield Outcome::Done(false);
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use async_trait::async_trait;
    use flashmind_types::tool::{ToolContext, ToolResult};
    use flashmind_types::{
        AgentInput, CompletionRequest, CompletionStream, FinishReason, LlmProvider, Provider,
        StreamEvent, Tool,
    };
    use futures_util::StreamExt;

    use super::*;

    #[test]
    fn a_completed_response_restores_the_compaction_budget() {
        let mut attempts = RecoveryAttempts {
            compactions: 2,
            stream_retries: 3,
            ..RecoveryAttempts::default()
        };
        attempts.record_success();
        assert_eq!(attempts.compactions, 0);
        assert_eq!(attempts.stream_retries, 0);
    }

    struct UnusedProvider;

    #[async_trait]
    impl LlmProvider for UnusedProvider {
        fn name(&self) -> &str {
            "unused"
        }

        fn provider(&self) -> Provider {
            Provider::Ollama
        }

        fn complete(&self, _request: CompletionRequest) -> CompletionStream {
            Box::pin(futures_util::stream::empty())
        }
    }

    #[tokio::test(start_paused = true)]
    async fn stream_retries_stop_at_the_shared_limit() {
        let agent = Agent::builder(Arc::new(UnusedProvider)).build_sync();
        let mut conversation = Conversation::new();
        let cancel = CancellationToken::new();
        let error = LlmError::new(LlmErrorKind::StreamError, "Incomplete response").into();
        let mut attempts = RecoveryAttempts::default();
        for expected in std::iter::repeat_n(true, 10).chain([false]) {
            let mut recovery = agent.recover(&mut conversation, &cancel, &error, &mut attempts);
            while recovery.next().await.is_some() {}
            assert_eq!(recovery.take_result(), Some(expected));
        }
    }

    #[tokio::test]
    async fn failed_compaction_stops_recovery_without_changing_context_or_model() {
        let agent = Agent::builder(Arc::new(UnusedProvider)).build_sync();
        let model = agent.llm().model.clone();
        let mut conversation = Conversation::with_system("Example system prompt.");
        for _ in 0..8 {
            conversation.add(ConversationEntry::user("Question"));
            conversation.add(ConversationEntry::assistant("Answer"));
        }
        let before = serde_json::to_value(&conversation).unwrap();
        let cancel = CancellationToken::new();
        let error = LlmError::new(LlmErrorKind::ContextLengthExceeded, "Example overflow").into();
        let mut attempts = RecoveryAttempts::default();
        let mut recovery = agent.recover(&mut conversation, &cancel, &error, &mut attempts);
        while let Some(event) = recovery.next().await {
            assert!(!matches!(event, AgentEvent::Compacted(_)));
        }
        assert_eq!(recovery.take_result(), Some(false));
        drop(recovery);
        assert_eq!(serde_json::to_value(&conversation).unwrap(), before);
        assert_eq!(agent.llm().model, model);
    }

    #[tokio::test(start_paused = true)]
    async fn stream_retries_back_off_and_cap_at_sixty_seconds() {
        let agent = Agent::builder(Arc::new(UnusedProvider)).build_sync();
        let mut conversation = Conversation::new();
        let cancel = CancellationToken::new();
        let error = LlmError::new(LlmErrorKind::StreamError, "Incomplete response").into();
        let mut attempts = RecoveryAttempts::default();
        for seconds in [2, 4, 8, 16, 32, 60, 60, 60, 60, 60] {
            let started = Instant::now();
            let mut recovery = agent.recover(&mut conversation, &cancel, &error, &mut attempts);
            assert!(matches!(recovery.next().await, Some(AgentEvent::Status(_))));
            assert!(recovery.next().await.is_none());
            assert_eq!(recovery.take_result(), Some(true));
            assert_eq!(started.elapsed(), Duration::from_secs(seconds));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn cancellation_interrupts_stream_retry_backoff() {
        let agent = Agent::builder(Arc::new(UnusedProvider)).build_sync();
        let mut conversation = Conversation::new();
        let cancel = CancellationToken::new();
        let error = LlmError::new(LlmErrorKind::StreamError, "Incomplete response").into();
        let mut attempts = RecoveryAttempts::default();
        let mut recovery = agent.recover(&mut conversation, &cancel, &error, &mut attempts);
        assert!(matches!(recovery.next().await, Some(AgentEvent::Status(_))));
        let started = Instant::now();
        cancel.cancel();
        assert!(recovery.next().await.is_none());
        assert_eq!(recovery.take_result(), Some(false));
        assert_eq!(started.elapsed(), std::time::Duration::ZERO);
    }

    fn unreachable(local: bool) -> anyhow::Error {
        anyhow::anyhow!("Connection refused")
            .context(ProviderUnreachable { local })
            .context(LlmError::new(LlmErrorKind::StreamError, "Request failed"))
    }

    /// How long each recovery waits, and whether it lets the turn go on.
    async fn waits(
        attempts: &mut RecoveryAttempts,
        error: &anyhow::Error,
        times: usize,
    ) -> Vec<(u64, bool)> {
        let agent = Agent::builder(Arc::new(UnusedProvider)).build_sync();
        let mut conversation = Conversation::new();
        let cancel = CancellationToken::new();
        let mut waits = Vec::new();
        for _ in 0..times {
            let started = tokio::time::Instant::now();
            let mut recovery = agent.recover(&mut conversation, &cancel, error, attempts);
            while recovery.next().await.is_some() {}
            let retried = recovery.take_result().unwrap();
            waits.push((started.elapsed().as_secs(), retried));
        }
        waits
    }

    #[tokio::test(start_paused = true)]
    async fn a_message_from_the_user_ends_the_wait() {
        let (sender, receiver) = watch::channel(false);
        let mut attempts = RecoveryAttempts {
            message_waiting: Some(receiver),
            stream_retries: 6,
            ..RecoveryAttempts::default()
        };
        let error = LlmError::new(LlmErrorKind::StreamError, "Incomplete response").into();
        let steer = async {
            tokio::time::sleep(Duration::from_secs(1)).await;
            sender.send_replace(true);
        };
        let (woken, ()) = tokio::join!(waits(&mut attempts, &error, 1), steer);
        assert_eq!(woken, [(1, true)]);
        // Sent before the stream broke: no wait at all.
        assert_eq!(waits(&mut attempts, &error, 1).await, [(0, true)]);
        // Read by the model, or nobody left to send one: the full wait.
        sender.send_replace(false);
        assert_eq!(waits(&mut attempts, &error, 1).await, [(60, true)]);
        drop(sender);
        assert_eq!(waits(&mut attempts, &error, 1).await, [(60, true)]);
    }

    #[tokio::test(start_paused = true)]
    async fn waiting_for_the_network_leaves_the_retry_budget_alone() {
        let mut attempts = RecoveryAttempts {
            network_limit: Duration::MAX,
            ..RecoveryAttempts::default()
        };
        let offline = waits(&mut attempts, &unreachable(false), 12).await;
        assert_eq!(offline[..5], [5, 10, 20, 40, 60].map(|wait| (wait, true)));
        assert!(offline[5..].iter().all(|wait| *wait == (60, true)));
        assert_eq!(attempts.stream_retries, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn waiting_for_the_network_ends_at_its_limit() {
        let mut attempts = RecoveryAttempts {
            network_limit: Duration::from_secs(100),
            ..RecoveryAttempts::default()
        };
        // 5, 10, 20, 40 and 60 seconds are 135.
        let waits = waits(&mut attempts, &unreachable(false), 6).await;
        assert_eq!(waits[4], (60, true));
        assert_eq!(waits[5], (0, false));
    }

    #[tokio::test(start_paused = true)]
    async fn a_local_provider_or_an_unattended_run_gives_up() {
        for (network_limit, local) in [(Duration::MAX, true), (Duration::ZERO, false)] {
            let mut attempts = RecoveryAttempts {
                network_limit,
                ..RecoveryAttempts::default()
            };
            let waits = waits(&mut attempts, &unreachable(local), 11).await;
            assert_eq!(waits[10], (0, false));
        }
    }

    #[tokio::test]
    async fn cancellation_does_not_consume_a_retry() {
        let agent = Agent::builder(Arc::new(UnusedProvider)).build_sync();
        let mut conversation = Conversation::new();
        let cancel = CancellationToken::new();
        cancel.cancel();
        let error = LlmError::new(LlmErrorKind::StreamError, "Incomplete response").into();
        let mut attempts = RecoveryAttempts::default();
        let mut recovery = agent.recover(&mut conversation, &cancel, &error, &mut attempts);
        assert!(recovery.next().await.is_none());
        assert_eq!(recovery.take_result(), Some(false));
        drop(recovery);
        assert_eq!(attempts.stream_retries, 0);
    }

    #[tokio::test]
    async fn rejected_content_is_retried_without_the_attachment_once() {
        let agent = Agent::builder(Arc::new(UnusedProvider)).build_sync();
        let mut conversation = Conversation::new();
        conversation.add(ConversationEntry::tool_with_parts(
            "call",
            "Read Statement.pdf",
            vec![flashmind_types::ContentPart::Document {
                media_type: "application/pdf".into(),
                filename: "Statement.pdf".into(),
                data: "cGRm".into(),
            }],
        ));
        let cancel = CancellationToken::new();
        let error =
            LlmError::classify("LLM provider stream error (400): Provider returned error").into();
        let mut attempts = RecoveryAttempts::default();
        let mut recovery = agent.recover(&mut conversation, &cancel, &error, &mut attempts);
        while recovery.next().await.is_some() {}
        assert_eq!(recovery.take_result(), Some(true));
        drop(recovery);
        let sent = serde_json::to_string(&conversation.to_messages()).unwrap();
        assert!(!sent.contains("cGRm"), "{sent}");
        assert!(sent.contains("The model rejected the attachment"), "{sent}");
        // Nothing left to strip: the history is summarized, which fails here.
        let mut recovery = agent.recover(&mut conversation, &cancel, &error, &mut attempts);
        while recovery.next().await.is_some() {}
        assert_eq!(recovery.take_result(), Some(false));
    }

    #[tokio::test]
    async fn a_configuration_error_is_not_retried() {
        let agent = Agent::builder(Arc::new(UnusedProvider)).build_sync();
        let mut conversation = Conversation::new();
        let cancel = CancellationToken::new();
        let error = LlmError::classify("openrouter error: API error 401 Unauthorized: {}").into();
        let mut attempts = RecoveryAttempts::default();
        let mut recovery = agent.recover(&mut conversation, &cancel, &error, &mut attempts);
        assert!(recovery.next().await.is_none());
        assert_eq!(recovery.take_result(), Some(false));
    }

    #[tokio::test(start_paused = true)]
    async fn a_content_filtered_response_is_not_retried() {
        let agent = Agent::builder(Arc::new(UnusedProvider)).build_sync();
        let mut conversation = Conversation::new();
        let cancel = CancellationToken::new();
        let error = LlmError::new(
            LlmErrorKind::ContentFiltered,
            "Provider refused the request",
        )
        .into();
        let mut attempts = RecoveryAttempts::default();
        for _ in 0..3 {
            let mut recovery = agent.recover(&mut conversation, &cancel, &error, &mut attempts);
            assert!(recovery.next().await.is_none());
            assert_eq!(recovery.take_result(), Some(false));
        }
        assert_eq!(attempts.stream_retries, 0);
    }

    /// How the provider answers one request. Every answer starts with a
    /// reasoning delta.
    #[derive(Clone, Copy)]
    enum Step {
        /// A stream error after this long.
        Drop(Duration),
        /// No connection, after this long.
        Unreachable(Duration),
        ToolCall,
        Reply,
    }

    struct DroppingProvider {
        steps: Vec<Step>,
        requests: std::sync::Mutex<Vec<(ReasoningLevel, String)>>,
    }

    #[async_trait]
    impl LlmProvider for DroppingProvider {
        fn name(&self) -> &str {
            "dropping"
        }

        fn provider(&self) -> Provider {
            Provider::Ollama
        }

        fn complete(&self, request: CompletionRequest) -> CompletionStream {
            crate::tool_pairs::assert_tool_pairs(&request.messages);
            let mut requests = self.requests.lock().unwrap();
            let step = self.steps[requests.len()];
            requests.push((
                request.reasoning,
                serde_json::to_string(&request.messages).unwrap(),
            ));
            Box::pin(async_stream::stream! {
                yield Ok(StreamEvent::ReasoningDelta("thinking".into()));
                match step {
                    Step::Drop(after) => {
                        tokio::time::sleep(after).await;
                        yield Err(LlmError::classify("LLM provider stream error (502): Network connection lost").into());
                    }
                    Step::Unreachable(after) => {
                        tokio::time::sleep(after).await;
                        yield Err(unreachable(false));
                    }
                    Step::ToolCall => {
                        yield Ok(StreamEvent::ToolCallStart { index: 0, id: "call".into(), name: "noop".into() });
                        yield Ok(StreamEvent::ToolCallDelta { index: 0, arguments: "{}".into() });
                        yield Ok(StreamEvent::Finished(FinishReason::ToolCalls));
                    }
                    Step::Reply => {
                        yield Ok(StreamEvent::ContentDelta("done".into()));
                        yield Ok(StreamEvent::Finished(FinishReason::Stop));
                    }
                }
            })
        }
    }

    struct Noop;

    #[async_trait]
    impl Tool for Noop {
        fn name(&self) -> &str {
            "noop"
        }

        fn description(&self) -> &str {
            "test tool"
        }

        fn parameters(&self) -> serde_json::Value {
            serde_json::json!({"type": "object"})
        }

        async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
            Ok(ToolResult::success(ctx.tool_call_id, "ok"))
        }
    }

    /// Runs one user turn against `steps` and returns the provider, the
    /// agent's configured level afterwards and the status notices.
    async fn run_with_steps(
        steps: Vec<Step>,
    ) -> (Arc<DroppingProvider>, ReasoningLevel, Vec<String>) {
        let provider = Arc::new(DroppingProvider {
            steps,
            requests: Default::default(),
        });
        let mut agent = Agent::builder(provider.clone()).build_sync();
        agent.llm_mut().reasoning = ReasoningLevel::High;
        agent.tools_mut().register(Arc::new(Noop));
        let mut conversation = Conversation::new();
        let events: Vec<AgentEvent> = agent
            .start(
                &mut conversation,
                CancellationToken::new(),
                AgentInput::user("go"),
                None,
            )
            .collect()
            .await;
        let statuses = events
            .into_iter()
            .filter_map(|event| match event {
                AgentEvent::Status(text) => Some(text),
                _ => None,
            })
            .collect();
        (provider, agent.llm().reasoning, statuses)
    }

    fn levels(provider: &DroppingProvider) -> Vec<ReasoningLevel> {
        let requests = provider.requests.lock().unwrap();
        requests.iter().map(|(level, _)| *level).collect()
    }

    fn notes(provider: &DroppingProvider) -> Vec<bool> {
        let requests = provider.requests.lock().unwrap();
        requests
            .iter()
            .map(|(_, sent)| sent.contains("Work in smaller steps"))
            .collect()
    }

    #[tokio::test(start_paused = true)]
    async fn repeated_long_silent_drops_lower_reasoning_for_the_run_and_steer_smaller_steps() {
        use ReasoningLevel::*;
        let long = Step::Drop(Duration::from_secs(400));
        let (provider, configured, statuses) =
            run_with_steps(vec![long, long, Step::ToolCall, Step::Reply]).await;
        // The request after the tool round follows a success and stays lowered.
        assert_eq!(levels(&provider), [High, High, Medium, Medium]);
        assert_eq!(notes(&provider), [false, false, true, true]);
        assert!(
            statuses.iter().any(|text| text.contains("smaller steps")),
            "{statuses:?}"
        );
        assert_eq!(configured, High);
    }

    #[tokio::test(start_paused = true)]
    async fn later_short_drops_do_not_lower_again() {
        use ReasoningLevel::*;
        let long = Step::Drop(Duration::from_secs(400));
        let short = Step::Drop(Duration::ZERO);
        let (provider, _, _) = run_with_steps(vec![long, long, short, short, Step::Reply]).await;
        assert_eq!(levels(&provider), [High, High, Medium, Medium, Medium]);
        assert_eq!(notes(&provider), [false, false, true, true, true]);
    }

    #[tokio::test(start_paused = true)]
    async fn short_drops_do_not_lower_reasoning() {
        let short = Step::Drop(Duration::ZERO);
        let (provider, _, statuses) = run_with_steps(vec![short, short, Step::Reply]).await;
        assert!(
            levels(&provider)
                .iter()
                .all(|level| *level == ReasoningLevel::High)
        );
        assert!(notes(&provider).iter().all(|noted| !noted));
        assert!(
            statuses.iter().all(|text| !text.contains("smaller steps")),
            "{statuses:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_provider_out_of_reach_does_not_lower_reasoning() {
        let long = Step::Unreachable(Duration::from_secs(120));
        let (provider, _, _) = run_with_steps(vec![long, long, Step::Reply]).await;
        assert_eq!(levels(&provider), [ReasoningLevel::High; 3]);
    }
}
