//! Asks the client about commands that a command rule holds up.

use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::v1::schema::{
    PermissionOption, PermissionOptionKind, RequestPermissionOutcome, RequestPermissionRequest,
    SessionId, ToolCallUpdate, ToolCallUpdateFields, ToolKind,
};
use agent_client_protocol::{Client, Error};

use crate::command_rules::{Answer, Question, Questions};

/// Sends each question to the client until the session's tools are gone.
pub(super) async fn relay(
    cx: ConnectionTo<Client>,
    id: SessionId,
    mut questions: Questions,
) -> Result<(), Error> {
    while let Some(question) = questions.recv().await {
        // Each on its own, so an open question does not hold up the next.
        cx.spawn(ask(cx.clone(), id.clone(), question))?;
    }
    Ok(())
}

async fn ask(cx: ConnectionTo<Client>, id: SessionId, question: Question) -> Result<(), Error> {
    if question.is_stale() {
        return Ok(());
    }
    // The client has its own way to stop a turn.
    let choices: Vec<_> = question
        .choices()
        .into_iter()
        .filter(|(answer, _)| *answer != Answer::Stop)
        .collect();
    let options = choices
        .iter()
        .map(|(answer, label)| {
            let kind = match answer {
                Answer::Once => PermissionOptionKind::AllowOnce,
                Answer::Session | Answer::Always => PermissionOptionKind::AllowAlways,
                Answer::No | Answer::Stop => PermissionOptionKind::RejectOnce,
            };
            PermissionOption::new(option_id(*answer), label.clone(), kind)
        })
        .collect();
    let call = ToolCallUpdate::new(
        question.call_id.clone(),
        ToolCallUpdateFields::new()
            .kind(ToolKind::Execute)
            .title(question.command.clone())
            .content(vec![question.reason.clone().into()])
            .raw_input(serde_json::json!({"command": question.command})),
    );
    let request = RequestPermissionRequest::new(id.clone(), call, options);
    let chosen = match cx.send_request(request).block_task().await {
        Ok(response) => match response.outcome {
            RequestPermissionOutcome::Selected(selected) => choices
                .iter()
                .map(|(answer, _)| *answer)
                .find(|answer| option_id(*answer) == selected.option_id.0.as_ref()),
            _ => None,
        },
        Err(error) => {
            tracing::warn!(%error, "the client did not answer a permission request");
            None
        }
    };
    if let Some(notice) = question.answer(chosen.unwrap_or(Answer::No)) {
        super::server::say(&cx, &id, &notice)?;
    }
    Ok(())
}

fn option_id(answer: Answer) -> &'static str {
    match answer {
        Answer::Once => "once",
        Answer::Session => "session",
        Answer::Always => "always",
        Answer::No | Answer::Stop => "no",
    }
}
