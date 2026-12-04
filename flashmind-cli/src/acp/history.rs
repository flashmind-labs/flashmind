//! Replay the stored transcript before answering session/load.

use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::v1::schema::{
    Content, ContentBlock, ContentChunk, ImageContent, SessionId, SessionNotification,
    SessionUpdate, TextContent, ToolCall, ToolCallContent, ToolCallStatus, ToolCallUpdate,
    ToolCallUpdateFields,
};
use agent_client_protocol::{Client, Error};
use flashmind_core::{ConversationEntry, EntryKind};
use flashmind_memory::session::SessionStore;
use tokio::sync::mpsc;

use crate::session::{INTERRUPTED_TOOL, session_to_conv, undone_lines};

/// Lines read ahead of the client.
const LINES_IN_FLIGHT: usize = 32;
use flashmind_types::ContentPart;

/// Send the saved transcript to the client one line at a time. Only the
/// line being sent is in memory. Lines a rewind undid are left out, and tool
/// calls that never got a result are answered as a resumed session does.
pub(super) async fn replay(
    cx: &ConnectionTo<Client>,
    id: &SessionId,
    store: &SessionStore,
) -> Result<(), Error> {
    let internal = |error: &dyn std::fmt::Display| Error::internal_error().data(error.to_string());
    let undone = {
        let lines = store.read(id.0.as_ref()).map_err(|e| internal(&e))?;
        tokio::task::spawn_blocking(move || undone_lines(lines))
            .await
            .map_err(|e| internal(&e))?
            .map_err(|e| internal(&e))?
    };
    let lines = store.read(id.0.as_ref()).map_err(|e| internal(&e))?;
    let (sender, mut received) = mpsc::channel(LINES_IN_FLIGHT);
    let reader = tokio::task::spawn_blocking(move || {
        for (number, line) in lines.enumerate() {
            if undone.contains(&number) {
                continue;
            }
            if sender.blocking_send(line).is_err() {
                break;
            }
        }
    });
    // The calls of the latest tool round, and which have a result.
    let mut open: Vec<String> = Vec::new();
    while let Some(line) = received.recv().await {
        let entry = session_to_conv(&line.map_err(|e| internal(&e))?);
        match &entry.kind {
            EntryKind::Assistant {
                tool_calls: Some(calls),
                ..
            } if !calls.is_empty() => open = calls.iter().map(|call| call.id.clone()).collect(),
            EntryKind::Tool { call_id, .. } => open.retain(|id| id != call_id),
            _ => {}
        }
        for update in updates(&entry) {
            cx.send_notification(SessionNotification::new(id.clone(), update))?;
        }
    }
    reader.await.map_err(|e| internal(&e))?;
    for call_id in open {
        let answer = ConversationEntry::tool(call_id, INTERRUPTED_TOOL);
        for update in updates(&answer) {
            cx.send_notification(SessionNotification::new(id.clone(), update))?;
        }
    }
    Ok(())
}

fn chunk(text: &str) -> ContentChunk {
    ContentChunk::new(ContentBlock::Text(TextContent::new(text)))
}

fn updates(entry: &ConversationEntry) -> Vec<SessionUpdate> {
    let mut updates = Vec::new();
    match &entry.kind {
        EntryKind::User { content, parts } => {
            if !content.is_empty() {
                updates.push(SessionUpdate::UserMessageChunk(chunk(content)));
            }
            for part in parts.iter().flatten() {
                let block = match part {
                    ContentPart::Text { text } => ContentBlock::Text(TextContent::new(text)),
                    ContentPart::Image { media_type, data } => {
                        ContentBlock::Image(ImageContent::new(data.clone(), media_type.clone()))
                    }
                    _ => continue,
                };
                updates.push(SessionUpdate::UserMessageChunk(ContentChunk::new(block)));
            }
        }
        EntryKind::Assistant {
            content,
            reasoning,
            tool_calls,
            ..
        } => {
            if let Some(reasoning) = reasoning.as_ref().filter(|text| !text.is_empty()) {
                updates.push(SessionUpdate::AgentThoughtChunk(chunk(reasoning)));
            }
            if !content.is_empty() {
                updates.push(SessionUpdate::AgentMessageChunk(chunk(content)));
            }
            for call in tool_calls.iter().flatten() {
                updates.push(SessionUpdate::ToolCall(
                    ToolCall::new(call.id.clone(), call.name.clone())
                        .raw_input(call.arguments.clone())
                        .status(ToolCallStatus::InProgress),
                ));
            }
        }
        EntryKind::Tool {
            call_id, output, ..
        } => {
            let fields = ToolCallUpdateFields::new()
                .status(ToolCallStatus::Completed)
                .content(vec![ToolCallContent::Content(Content::new(
                    ContentBlock::Text(TextContent::new(output)),
                ))]);
            updates.push(SessionUpdate::ToolCallUpdate(ToolCallUpdate::new(
                call_id.clone(),
                fields,
            )));
        }
        _ => {}
    }
    updates
}

#[cfg(test)]
mod tests {
    use super::*;
    use flashmind_types::ToolCall as StoredToolCall;
    use serde_json::json;

    #[test]
    fn replay_preserves_message_thought_and_tool_order() {
        let entries = [
            ConversationEntry::system("private instructions"),
            ConversationEntry::user("question"),
            ConversationEntry::assistant_with_tool_calls(
                "checking",
                vec![StoredToolCall {
                    id: "call-1".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "example.txt"}),
                }],
                Some("thought".into()),
            ),
            ConversationEntry::tool("call-1", "result"),
            ConversationEntry::assistant("answer"),
        ];
        let replayed = entries.iter().flat_map(updates).collect::<Vec<_>>();
        assert_eq!(replayed.len(), 6);
        assert!(matches!(replayed[0], SessionUpdate::UserMessageChunk(_)));
        assert!(matches!(replayed[1], SessionUpdate::AgentThoughtChunk(_)));
        assert!(matches!(replayed[2], SessionUpdate::AgentMessageChunk(_)));
        assert!(
            matches!(&replayed[3], SessionUpdate::ToolCall(call) if call.tool_call_id.0.as_ref() == "call-1" && call.raw_input == Some(json!({"path":"example.txt"})))
        );
        assert!(
            matches!(&replayed[4], SessionUpdate::ToolCallUpdate(call) if call.tool_call_id.0.as_ref() == "call-1")
        );
        assert!(matches!(replayed[5], SessionUpdate::AgentMessageChunk(_)));
    }
}
