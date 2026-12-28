use flashmind_core::{CancellationToken, Conversation, ConversationEntry};
use flashmind_types::{AgentInput, FinishReason, InteractionMode, Role, StreamEvent};
use futures_util::StreamExt;

use common::setup;

mod common;

fn answer() -> Vec<StreamEvent> {
    vec![
        StreamEvent::ContentDelta("Example answer.".into()),
        StreamEvent::Finished(FinishReason::Stop),
    ]
}

#[tokio::test]
async fn mode_is_a_developer_instruction_and_keeps_tools_available() {
    let mut setup = setup(vec![
        vec![
            StreamEvent::ToolCallStart {
                index: 0,
                id: "example-call".into(),
                name: "change".into(),
            },
            StreamEvent::ToolCallDelta {
                index: 0,
                arguments: "{}".into(),
            },
            StreamEvent::Finished(FinishReason::ToolCalls),
        ],
        answer(),
        answer(),
    ]);
    let mut conversation = Conversation::with_system("Example system instructions.");
    for mode in [InteractionMode::Read, InteractionMode::Act] {
        conversation.set_interaction_mode(mode);
        let stream = setup.agent.start(
            &mut conversation,
            CancellationToken::new(),
            AgentInput::user("Example request."),
            None,
        );
        stream.collect::<Vec<_>>().await;
    }
    assert_eq!(setup.executed.lock().unwrap().len(), 1);
    let requests = setup.provider.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    for (request, mode) in requests.iter().zip([
        InteractionMode::Read,
        InteractionMode::Read,
        InteractionMode::Act,
    ]) {
        let instructions: Vec<_> = request
            .messages
            .iter()
            .filter(|message| message.content.contains("You are in "))
            .collect();
        assert_eq!(instructions.len(), 1);
        assert_eq!(instructions[0].role, Role::Developer);
        assert_eq!(instructions[0].content, mode.developer_instruction());
        assert_eq!(request.tools.len(), 1);
    }
}

#[test]
fn switching_modes_replaces_the_instruction_and_survives_serialization() {
    let mut conversation = Conversation::with_system("Example instructions.");
    assert_eq!(conversation.interaction_mode(), InteractionMode::Act);
    conversation.add(ConversationEntry::user("Example question."));
    for mode in [
        InteractionMode::Read,
        InteractionMode::Act,
        InteractionMode::Read,
    ] {
        conversation.set_interaction_mode(mode);
        assert_eq!(conversation.entries().len(), 3);
        assert_eq!(conversation.interaction_mode(), mode);
        assert_eq!(
            conversation.to_messages().last().unwrap().role,
            Role::Developer
        );
    }
    let saved = serde_json::to_string(&conversation).unwrap();
    let restored: Conversation = serde_json::from_str(&saved).unwrap();
    assert_eq!(restored.interaction_mode(), InteractionMode::Read);
}
