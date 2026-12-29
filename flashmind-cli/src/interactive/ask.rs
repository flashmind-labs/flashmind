//! Asks the user about a command that a command rule holds up.

use std::io;
use std::task::{Context, Poll};

use flashmind_tui::Tui;
use flashmind_tui::widgets::{ChoiceOption, ChoicePicker};
use ratatui::text::Line;

use crate::command_rules::{Answer, Question, Questions};
use crate::setup::run_choice;

/// The questions of the session's tools, and the terminal to ask them on.
pub(super) struct AskUser {
    pub questions: Option<Questions>,
    pub tui: Tui,
}

impl AskUser {
    /// The next question, for a caller that waits for other things as well.
    pub fn poll(&mut self, cx: &mut Context<'_>) -> Poll<Question> {
        match &mut self.questions {
            Some(questions) => match questions.poll_recv(cx) {
                Poll::Ready(Some(question)) => Poll::Ready(question),
                _ => Poll::Pending,
            },
            None => Poll::Pending,
        }
    }

    /// A question that is waiting now.
    pub fn waiting(&mut self) -> Option<Question> {
        self.questions.as_mut()?.try_recv().ok()
    }

    /// Asks `question` and gives the answer to its call. Returns whether the
    /// user wants to stop the turn.
    pub fn ask(&mut self, question: Question) -> io::Result<bool> {
        if question.is_stale() {
            return Ok(false);
        }
        let choices = question.choices();
        let mut picker = picker(&question, &choices);
        let answer = run_choice(&mut self.tui, &mut picker)?
            .and_then(|choice| choices.get(choice.selected))
            .map_or(Answer::No, |(answer, _)| *answer);
        if let Some(notice) = question.answer(answer) {
            // The session draws it with its next frame.
            self.tui
                .append_lines(&[Line::from(format!("  {notice}"))])?;
        }
        Ok(answer == Answer::Stop)
    }
}

fn picker(question: &Question, choices: &[(Answer, String)]) -> ChoicePicker {
    let options = choices
        .iter()
        .map(|(_, label)| ChoiceOption {
            label: label.clone(),
            accepts_input: false,
        })
        .collect();
    let preview = format!("{}\n\n{}", question.reason, question.command);
    let mut picker = ChoicePicker::new("Run this command?".into(), options)
        .with_previews(vec![preview; choices.len()])
        .whole_previews();
    // The question can open while the user types, and Enter must not approve
    // a command they have not read.
    picker.selected = choices
        .iter()
        .position(|(answer, _)| *answer == Answer::No)
        .unwrap_or_default();
    picker
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::command_rules::{CommandRule, ExecGate, RuleAction};
    use flashmind_types::ToolCall;
    use flashmind_types::tool::ToolGate;

    #[tokio::test]
    async fn the_question_starts_on_no_and_shows_the_command() {
        let rule = CommandRule {
            prefix: vec![],
            action: RuleAction::Ask,
            reason: Some("check first".into()),
        };
        let mut gate = ExecGate::new(vec![rule], None);
        let mut ask = AskUser {
            questions: Some(gate.ask()),
            tui: Tui::default(),
        };
        let call = ToolCall {
            id: "1".into(),
            name: "exec".into(),
            arguments: serde_json::json!({"command": "cargo test"}),
        };
        let waits = gate.check(&call).await;
        let question = ask.waiting().unwrap();
        let choices = question.choices();
        let picker = picker(&question, &choices);
        assert_eq!(choices[picker.selected].0, Answer::No);
        let text: String = picker.lines().iter().map(|line| line.to_string()).collect();
        assert!(text.contains("cargo test"), "{text}");
        assert!(text.contains("check first"), "{text}");
        assert!(text.contains("`cargo test`"), "{text}");
        drop(waits);
        assert!(question.is_stale());
        assert!(!ask.ask(question).unwrap());
    }
}
