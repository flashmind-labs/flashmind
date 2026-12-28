use std::sync::{Arc, Mutex};

use flashmind_core::{CancellationToken, Conversation, MAX_CONTINUATIONS};
use flashmind_types::{AgentEvent, AgentInput, FinishReason, Role, StreamEvent};
use futures_util::StreamExt;
use serde_json::{Value, json};

use common::{ScriptedProvider, Setup, setup};

mod common;

struct Run {
    provider: Arc<ScriptedProvider>,
    executed: Arc<Mutex<Vec<Value>>>,
    events: Vec<AgentEvent>,
}

async fn run(responses: Vec<Vec<StreamEvent>>) -> Run {
    let Setup {
        mut agent,
        provider,
        executed,
    } = setup(responses);
    let mut conversation = Conversation::new();
    let events = agent
        .start(
            &mut conversation,
            CancellationToken::new(),
            AgentInput::user("Make the example change."),
            Some(10),
        )
        .collect()
        .await;
    Run {
        provider,
        executed,
        events,
    }
}

fn tool_call(arguments: &str, reason: FinishReason) -> Vec<StreamEvent> {
    vec![
        StreamEvent::ToolCallStart {
            index: 0,
            id: "example-call".into(),
            name: "change".into(),
        },
        StreamEvent::ToolCallDelta {
            index: 0,
            arguments: arguments.into(),
        },
        StreamEvent::Finished(reason),
    ]
}

fn answer() -> Vec<StreamEvent> {
    vec![
        StreamEvent::ContentDelta("Finished.".into()),
        StreamEvent::Finished(FinishReason::Stop),
    ]
}

#[tokio::test]
async fn truncated_calls_with_valid_json_wait_for_complete_replacements() {
    let run = run(vec![
        tool_call(r#"{"text":"partial"}"#, FinishReason::Length),
        tool_call(
            r#"{"text":"complete replacement"}"#,
            FinishReason::ToolCalls,
        ),
        answer(),
    ])
    .await;

    assert_eq!(
        *run.executed.lock().unwrap(),
        [json!({"text": "complete replacement"})]
    );
    assert_eq!(
        run.events
            .iter()
            .filter(|event| matches!(event, AgentEvent::ToolStart { .. }))
            .count(),
        1
    );
    let requests = run.provider.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    let retry = &requests[1].messages;
    assert!(retry.iter().any(|message| {
        message.role == Role::Developer
            && message.content.to_lowercase().contains("complete")
            && message.content.to_lowercase().contains("tool")
    }));
    let rejected_call = retry
        .iter()
        .filter_map(|message| message.tool_calls.as_ref())
        .flatten()
        .find(|call| call.arguments == json!({"text": "partial"}))
        .expect("The rejected call remains in the retry transcript.");
    assert!(retry.iter().any(|message| {
        message.role == Role::Tool && message.tool_call_id.as_ref() == Some(&rejected_call.id)
    }));
    assert!(
        run.events
            .iter()
            .any(|event| matches!(event, AgentEvent::Done(text) if text == "Finished."))
    );
}

#[tokio::test]
async fn malformed_truncated_calls_never_reach_tools() {
    let run = run(vec![
        tool_call(r#"{"text":"unfinished"#, FinishReason::Length),
        answer(),
    ])
    .await;

    assert!(run.executed.lock().unwrap().is_empty());
    assert!(
        !run.events
            .iter()
            .any(|event| matches!(event, AgentEvent::ToolStart { .. }))
    );
    assert_eq!(run.provider.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn repeated_truncated_calls_stop_at_the_continuation_limit() {
    let responses = (0..usize::from(MAX_CONTINUATIONS) + 2)
        .map(|_| tool_call(r#"{"text":"partial"}"#, FinishReason::Length))
        .collect();
    let run = run(responses).await;

    assert!(run.executed.lock().unwrap().is_empty());
    assert_eq!(
        run.provider.requests.lock().unwrap().len(),
        usize::from(MAX_CONTINUATIONS) + 1
    );
    assert!(
        !run.events
            .iter()
            .any(|event| matches!(event, AgentEvent::ToolStart { .. }))
    );
}
