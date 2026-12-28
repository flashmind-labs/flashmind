//! Checks the messages that tests send to a scripted model.
//! `flashmind-cli` includes this file for its own tests.

use flashmind_types::{Message, Role};

/// Panics unless each tool call has one result before the next reply, as
/// providers demand.
pub(crate) fn assert_tool_pairs(messages: &[Message]) {
    if let Err(problem) = check(messages) {
        panic!("a provider would refuse this request: {problem}");
    }
}

fn check(messages: &[Message]) -> Result<(), String> {
    let mut open: Vec<&str> = Vec::new();
    for message in messages {
        if message.role == Role::Tool {
            let id = message.tool_call_id.as_deref().unwrap_or_default();
            let Some(call) = open.iter().position(|call| *call == id) else {
                return Err(format!("the result '{id}' answers no open call"));
            };
            open.remove(call);
        } else if message.role == Role::Assistant {
            if let Some(id) = open.first() {
                return Err(format!("the call '{id}' has no result"));
            }
            let calls = message.tool_calls.iter().flatten();
            open.extend(calls.map(|call| call.id.as_str()));
        }
    }
    match open.first() {
        Some(id) => Err(format!("the call '{id}' has no result")),
        None => Ok(()),
    }
}

#[test]
fn unpaired_calls_and_results_are_found() {
    let call = |id: &str| {
        let mut message = Message::assistant("");
        message.tool_calls = Some(vec![flashmind_types::ToolCall {
            id: id.into(),
            name: "example".into(),
            arguments: serde_json::json!({}),
        }]);
        message
    };
    let result = |id: &str| Message::tool_result(id, "done");
    assert!(check(&[call("a"), result("a"), call("a"), result("a")]).is_ok());
    for messages in [
        vec![call("a")],
        vec![result("a")],
        vec![call("a"), result("a"), result("a")],
        vec![call("a"), Message::assistant("next"), result("a")],
    ] {
        assert!(check(&messages).is_err());
    }
}
