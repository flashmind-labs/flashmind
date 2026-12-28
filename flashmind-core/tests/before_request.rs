//! What happens when the next request would not fit the context window.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use flashmind_core::{Agent, AgentRun, CancellationToken, Conversation, RunBoundary};
use flashmind_types::{
    AgentEvent, AgentInput, CompletionRequest, CompletionStream, ContentPart, FinishReason,
    LlmProvider, Model, NativeCompaction, NativeReasoningFormat, Provider, ReasoningDetails,
    StreamEvent, TokenUsage,
};
use futures_util::{StreamExt, stream};

/// Answers with a text and the prompt tokens it took, or fails.
type Reply = Result<(&'static str, u32), &'static str>;

struct Models {
    replies: Mutex<VecDeque<Reply>>,
    requests: Mutex<Vec<CompletionRequest>>,
    native: bool,
}

#[async_trait]
impl LlmProvider for Models {
    fn name(&self) -> &str {
        "models"
    }

    fn provider(&self) -> Provider {
        Provider::OpenAi
    }

    async fn context_window(&self, model: &Model) -> Option<u32> {
        Some(match model.name() {
            "large" => 1_000_000,
            "tiny" => 20_000,
            _ => 100_000,
        })
    }

    fn complete(&self, request: CompletionRequest) -> CompletionStream {
        self.requests.lock().unwrap().push(request);
        let reply = self.replies.lock().unwrap().pop_front().unwrap();
        Box::pin(stream::iter(match reply {
            Ok((text, prompt_tokens)) => vec![
                Ok(StreamEvent::ContentDelta(text.into())),
                Ok(StreamEvent::Usage(TokenUsage {
                    prompt_tokens,
                    completion_tokens: 10,
                    total_tokens: prompt_tokens + 10,
                    ..TokenUsage::default()
                })),
                Ok(StreamEvent::Finished(FinishReason::Stop)),
            ],
            Err(error) => vec![Err(anyhow::anyhow!(error))],
        }))
    }

    async fn compact(
        &self,
        request: CompletionRequest,
        _: &str,
    ) -> anyhow::Result<Option<NativeCompaction>> {
        if !self.native {
            return Ok(None);
        }
        self.requests.lock().unwrap().push(request);
        let block = serde_json::json!({"type": "compaction", "encrypted_content": "opaque"});
        Ok(Some(NativeCompaction {
            context: ReasoningDetails::native(NativeReasoningFormat::Responses, vec![block]),
            summary: "native checkpoint".into(),
            usage: TokenUsage::default(),
        }))
    }
}

struct Chat {
    models: Arc<Models>,
    agent: Agent,
    conversation: Conversation,
}

impl Chat {
    async fn new(model: &str, native: bool, replies: impl IntoIterator<Item = Reply>) -> Self {
        let models = Arc::new(Models {
            replies: Mutex::new(replies.into_iter().collect()),
            requests: Mutex::default(),
            native,
        });
        let mut chat = Self {
            agent: Agent::builder(models.clone()).build().await,
            models,
            conversation: Conversation::with_system("sys"),
        };
        chat.switch(model).await;
        chat
    }

    async fn switch(&mut self, model: &str) {
        let model = format!("openai:{model}").parse().unwrap();
        self.agent.switch_model(self.models.clone(), model).await;
    }

    async fn say(&mut self, content: &str, image: Option<&str>) -> Vec<AgentEvent> {
        let input = AgentInput::User {
            content: content.into(),
            context: None,
            parts: image.map(|data| {
                vec![ContentPart::Image {
                    media_type: "image/png".into(),
                    data: data.into(),
                }]
            }),
        };
        let mut run = AgentRun::new(&mut self.conversation, input, None);
        let cancel = CancellationToken::new();
        let mut events = Vec::new();
        loop {
            let mut step = run.advance(&mut self.agent, &mut self.conversation, &cancel);
            events.extend(step.by_ref().collect::<Vec<_>>().await);
            if let RunBoundary::Done(_) = step.take_result().unwrap().unwrap() {
                return events;
            }
        }
    }

    /// The model and the text of each request so far.
    fn requests(&self) -> Vec<(String, String)> {
        let requests = self.models.requests.lock().unwrap();
        requests
            .iter()
            .map(|request| {
                let sent = serde_json::to_string(&request.messages).unwrap();
                (request.model.name().to_owned(), sent)
            })
            .collect()
    }
}

#[tokio::test]
async fn a_long_message_is_compacted_for_and_sent_as_it_is() {
    for native in [false, true] {
        let mut replies = vec![
            Ok(("First answer.", 70_000)),
            Ok(("Second answer.", 60_000)),
        ];
        if !native {
            replies.insert(1, Ok(("The summary.", 100)));
        }
        let mut chat = Chat::new("small", native, replies).await;
        chat.say("First question.", None).await;
        let paste = "pasted ".repeat(10_000);
        chat.say(&paste, Some("cG5n")).await;

        let requests = chat.requests();
        assert_eq!(requests.len(), 3, "native: {native}");
        assert!(requests[1].1.contains("First answer."));
        assert!(!requests[1].1.contains("pasted"), "not summarized");
        assert_eq!(requests[2].1.matches(&paste).count(), 1);
        assert!(requests[2].1.contains("cG5n"));
        assert!(!requests[2].1.contains("First answer."));
    }
}

#[tokio::test]
async fn images_count_toward_the_size_of_the_next_request() {
    let replies = [
        Ok(("First answer.", 82_000)),
        Ok(("The summary.", 100)),
        Ok(("Second answer.", 5_000)),
    ];
    let mut chat = Chat::new("small", false, replies).await;
    chat.say("First question.", None).await;
    chat.say("What is this?", Some("cG5n")).await;
    assert_eq!(chat.requests().len(), 3);
}

#[tokio::test]
async fn the_model_that_can_hold_the_history_summarizes_it_after_a_switch() {
    let replies = [
        Ok(("First answer.", 300_000)),
        Ok(("The summary.", 100)),
        Ok(("Second answer.", 5_000)),
    ];
    // Its own checkpoint would mean nothing to the next model.
    let mut chat = Chat::new("large", true, replies).await;
    chat.say("First question.", None).await;
    chat.switch("small").await;
    chat.say("Second question.", None).await;

    let models: Vec<_> = chat
        .requests()
        .into_iter()
        .map(|(model, _)| model)
        .collect();
    assert_eq!(models, ["large", "large", "small"]);
    assert!(chat.requests()[2].1.contains("The summary."));
}

#[tokio::test]
async fn the_new_model_summarizes_when_the_old_one_cannot() {
    let replies = [
        Ok(("First answer.", 300_000)),
        Err("this model is gone"),
        Ok(("The summary.", 100)),
        Ok(("Second answer.", 5_000)),
    ];
    let mut chat = Chat::new("large", false, replies).await;
    chat.say("First question.", None).await;
    chat.switch("small").await;
    let events = chat.say("Second question.", None).await;

    let models: Vec<_> = chat
        .requests()
        .into_iter()
        .map(|(model, _)| model)
        .collect();
    assert_eq!(models, ["large", "large", "small", "small"]);
    let failed = |event: &AgentEvent| matches!(event, AgentEvent::Error(_));
    assert!(!events.iter().any(failed), "the turn went on");
}

#[tokio::test]
async fn switching_there_and_back_or_with_room_left_costs_nothing() {
    for (used, back) in [(300_000, "large"), (50_000, "small")] {
        let replies = [Ok(("First answer.", used)), Ok(("Second answer.", used))];
        let mut chat = Chat::new("large", false, replies).await;
        chat.say("First question.", None).await;
        chat.switch("small").await;
        chat.switch(back).await;
        chat.say("Second question.", None).await;
        assert_eq!(chat.requests().len(), 2);
    }
}

#[tokio::test]
async fn a_failed_compaction_still_sends_the_request() {
    let replies = [
        Ok(("First answer.", 70_000)),
        Err("no summary today"),
        Ok(("Second answer.", 80_000)),
    ];
    let mut chat = Chat::new("small", false, replies).await;
    chat.say("First question.", None).await;
    chat.say(&"pasted ".repeat(10_000), None).await;
    assert_eq!(chat.requests().len(), 3);
    assert!(chat.requests()[2].1.contains("First answer."));
}

#[tokio::test]
async fn compaction_turned_off_stays_off() {
    let replies = [
        Ok(("First answer.", 70_000)),
        Ok(("Second answer.", 80_000)),
    ];
    let mut chat = Chat::new("small", false, replies).await;
    chat.agent.set_auto_compact(false);
    chat.say("First question.", None).await;
    chat.say(&"pasted ".repeat(10_000), None).await;
    assert_eq!(chat.requests().len(), 2);
}

#[tokio::test]
async fn a_reply_that_takes_the_history_past_the_trigger_is_not_missed() {
    // The trigger is 83,616 tokens. The prompt was below it, and the reply of
    // ten tokens took it past.
    let replies = [
        Ok(("First answer.", 83_610)),
        Ok(("The summary.", 100)),
        Ok(("Second answer.", 5_000)),
    ];
    let mut chat = Chat::new("small", false, replies).await;
    chat.say("First question.", None).await;
    chat.say("Second question.", None).await;
    assert_eq!(chat.requests().len(), 3);
}

#[tokio::test]
async fn the_last_model_reads_its_own_checkpoint_to_summarize_it() {
    let replies = [
        Ok(("First answer.", 300_000)),
        Ok(("Second answer.", 300_000)),
        Ok(("The summary.", 100)),
        Ok(("Third answer.", 5_000)),
    ];
    let mut chat = Chat::new("large", true, replies).await;
    chat.say("Never touch the parser.", None).await;
    let model = chat.agent.llm().model.clone();
    let compacted =
        flashmind_core::compaction::compact_manually(&mut chat.conversation, &*chat.models, &model);
    compacted.collect::<Vec<_>>().await;
    chat.say("Second question.", None).await;
    chat.switch("small").await;
    chat.say("Third question.", None).await;

    let requests = chat.requests();
    assert_eq!(requests.len(), 5);
    assert_eq!(requests[3].0, "large");
    let summarized = &chat.models.requests.lock().unwrap()[3].messages;
    let opaque = |message: &flashmind_types::Message| !message.reasoning_details.is_empty();
    assert!(summarized.iter().any(opaque), "{summarized:?}");
    let last = &requests[4].1;
    assert!(last.contains("The summary."));
    assert!(last.contains("Second answer."));
    assert_eq!(last.matches("Never touch the parser.").count(), 1);
    assert_eq!(last.matches("Second question.").count(), 1);
}

#[tokio::test]
async fn a_summary_for_a_smaller_window_is_sized_for_it() {
    let replies = [
        Ok(("First answer.", 300_000)),
        Ok(("The summary.", 100)),
        Ok(("Second answer.", 5_000)),
    ];
    let mut chat = Chat::new("large", false, replies).await;
    chat.say(&"pasted ".repeat(4_000), None).await;
    chat.switch("tiny").await;
    chat.say("Second question.", None).await;

    let requests = chat.models.requests.lock().unwrap();
    assert_eq!(requests[1].max_tokens, Some(5_000));
    // Over a tenth of the new window, so it is not repeated.
    let last = serde_json::to_string(&requests[2].messages).unwrap();
    assert!(!last.contains("pasted"));
}
