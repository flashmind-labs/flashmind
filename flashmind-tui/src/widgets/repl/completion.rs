//! Autocomplete for slash commands, their arguments and `@mention`s.

use super::{Dropdown, Repl};

impl<'a> Repl<'a> {
    /// Replace the token the dropdown is completing with its selected value.
    /// Returns `false` when no dropdown selection is available.
    pub(super) fn accept_dropdown(&mut self) -> bool {
        let Some(value) = self
            .dropdown
            .as_ref()
            .filter(|d| !d.is_empty())
            .and_then(|d| d.selected_value())
            .map(str::to_owned)
        else {
            return false;
        };
        let text = self.textarea.text();
        if let Some(start) = self.mention.take() {
            let cursor = self.textarea.cursor_byte_offset();
            let token_end = cursor.min(text.len());
            let trigger = text.as_bytes().get(start).copied();
            let replacement = if trigger == Some(b'#') {
                // #search result: "file:line: content" -> @file:line
                let file_line = value.split(": ").next().unwrap_or(&value);
                format!("@{file_line} ")
            } else {
                format!("@{value} ")
            };
            let new_text = format!("{}{}{}", &text[..start], replacement, &text[token_end..]);
            self.textarea.set_text(&new_text);
            let new_cursor = start + replacement.len();
            self.textarea.set_cursor_byte_offset(new_cursor);
        } else if let Some(start) = self.argument_start.take() {
            let start = start.min(text.len());
            self.textarea
                .set_text(&format!("{}{value}", &text[..start]));
        } else {
            // Slash command: replace the whole input.
            self.textarea.set_text(&format!("{value} "));
        }
        self.dropdown = None;
        true
    }

    /// Update the autocomplete dropdown based on current textarea content.
    ///
    /// Shows matching slash commands when the input starts with `/` and is a
    /// single line.  Hides the dropdown otherwise.
    pub(super) fn update_autocomplete(&mut self) {
        self.prune_removed_tokens();
        // Shell commands get no slash command or file completion.
        if self.shell_mode {
            self.clear_completion();
            return;
        }
        let text = self.textarea.text();
        let cursor = self.textarea.cursor_byte_offset();

        // --- @mention file completion (takes priority), then #content search ---
        if let Some(provider) = self.config.mention_provider.clone()
            && let Some(start) =
                detect_token(&text, cursor, '@').or_else(|| detect_token(&text, cursor, '#'))
        {
            let query = &text[start + 1..cursor];
            let candidates = match text.as_bytes()[start] {
                b'@' => provider.complete(query),
                _ if query.len() >= 3 => provider.search_content(query),
                _ => Vec::new(),
            };
            self.mention = (!candidates.is_empty()).then_some(start);
            self.show_candidates(candidates);
            return;
        }

        // Not in a mention or search token: clear any lingering state.
        self.mention = None;
        self.argument_start = None;

        // --- slash-command argument completion ---
        if let Some(provider) = self.config.argument_provider.clone()
            && !text.contains('\n')
            && let Some(rest) = text.strip_prefix('/')
            && let Some((name, query)) = rest.split_once(' ')
        {
            let command = format!("/{name}");
            let candidates = provider.complete(&command, query);
            let descriptions = candidates
                .iter()
                .map(|candidate| provider.description(&command, candidate))
                .collect();
            self.argument_start = (!candidates.is_empty()).then_some(command.len() + 1);
            self.show_candidates(candidates);
            if let Some(dropdown) = &mut self.dropdown {
                dropdown.set_descriptions(descriptions);
            }
            self.update_command_hint();
            return;
        }

        // --- slash-command completion ---
        if !text.starts_with('/')
            || text.contains('\n')
            || self.config.available_commands.is_empty()
        {
            self.dropdown = None;
            self.update_command_hint();
            return;
        }
        let prefix = text.trim_end();
        let matches: Vec<_> = self
            .config
            .available_commands
            .iter()
            .filter(|cmd| cmd.name.starts_with(prefix) && cmd.name != prefix)
            .collect();
        let descriptions = matches
            .iter()
            .map(|cmd| cmd.description.lines().next().map(str::to_owned))
            .collect();
        self.show_candidates(matches.iter().map(|cmd| cmd.name.clone()).collect());
        if let Some(dropdown) = &mut self.dropdown {
            dropdown.set_descriptions(descriptions);
        }
        self.update_command_hint();
    }

    /// Show `candidates` in the dropdown, or hide it when there are none.
    fn show_candidates(&mut self, candidates: Vec<String>) {
        if candidates.is_empty() {
            self.dropdown = None;
            return;
        }
        match &mut self.dropdown {
            Some(dd) => dd.set_candidates(candidates),
            None => self.dropdown = Some(Dropdown::new("", candidates)),
        }
    }

    pub(super) fn clear_completion(&mut self) {
        self.dropdown = None;
        self.mention = None;
        self.argument_start = None;
    }

    /// Refresh the dim ghost-text suffix based on the current input.
    fn update_command_hint(&mut self) {
        let hint = self.command_hint().unwrap_or_default();
        self.textarea.set_ghost_suffix(&hint);
    }

    /// The rest of the command name and its args hint, for a single line that
    /// starts one of [`available_commands`](super::ReplConfig::available_commands).
    fn command_hint(&self) -> Option<String> {
        let [line] = self.textarea.lines() else {
            return None;
        };
        let (typed, argument) = match line.split_once(' ') {
            Some((typed, argument)) => (typed, Some(argument)),
            None => (line.as_str(), None),
        };
        if !typed.starts_with('/') {
            return None;
        }
        let commands = &self.config.available_commands;
        let command = commands.iter().find(|c| c.name == typed).or_else(|| {
            commands
                .iter()
                .find(|c| typed != "/" && c.name.starts_with(typed))
        })?;
        let args = &command.args_hint;
        match argument {
            None if args.is_empty() => Some(command.name[typed.len()..].to_owned()),
            None => Some(format!("{} {args}", &command.name[typed.len()..])),
            Some("") => Some(args.clone()),
            Some(_) => None,
        }
    }
}

/// Detect a token that begins with `trigger` and ends at `cursor` in `text`.
///
/// Returns the byte offset of the trigger if it is at the start of the text
/// or preceded by ASCII whitespace, with no whitespace between it and the
/// cursor.  This keeps a mention "live" while the user types a path but
/// dismisses it once they space away.
fn detect_token(text: &str, cursor: usize, trigger: char) -> Option<usize> {
    if cursor == 0 || cursor > text.len() {
        return None;
    }
    let before = &text[..cursor];
    let pos = before.rfind(trigger)?;
    if pos > 0 && !before.as_bytes()[pos - 1].is_ascii_whitespace() {
        return None;
    }
    if text[pos + 1..cursor].contains(char::is_whitespace) {
        return None;
    }
    Some(pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::widgets::repl::{ArgumentProvider, CommandInfo, KeyAction, ReplConfig};
    use ratatui::crossterm::event::{self, KeyCode, KeyModifiers};
    use std::sync::Arc;

    #[derive(Debug)]
    struct Models;

    impl ArgumentProvider for Models {
        fn complete(&self, command: &str, query: &str) -> Vec<String> {
            [
                "openrouter:z-ai/glm-4.6",
                "openrouter:z-ai/glm-4.5",
                "ollama:qwen3",
            ]
            .into_iter()
            .filter(|m| command == "/model" && m.contains(query))
            .map(String::from)
            .collect()
        }

        fn description(&self, _command: &str, _candidate: &str) -> Option<String> {
            Some("$0.25/m in, $1.5/m out".to_string())
        }
    }

    fn repl() -> Repl<'static> {
        Repl::new(ReplConfig {
            available_commands: vec![CommandInfo::new("/model", "Switch model")],
            argument_provider: Some(Arc::new(Models)),
            ..Default::default()
        })
    }

    fn press(repl: &mut Repl<'_>, code: KeyCode) -> KeyAction {
        repl.process_key(event::KeyEvent::new(code, KeyModifiers::NONE))
    }

    fn type_text(repl: &mut Repl<'_>, text: &str) {
        for character in text.chars() {
            press(repl, KeyCode::Char(character));
        }
    }

    fn submitted(action: KeyAction) -> String {
        match action {
            KeyAction::Submit { text, .. } => text,
            _ => panic!("expected a submit"),
        }
    }

    #[test]
    fn bang_on_an_empty_input_enters_shell_mode_without_completion() {
        let mut repl = repl();
        press(&mut repl, KeyCode::Char('!'));
        assert!(repl.shell_mode);
        assert!(repl.textarea.is_empty());
        type_text(&mut repl, "/model glm");
        assert!(repl.dropdown.is_none());
        assert_eq!(submitted(press(&mut repl, KeyCode::Enter)), "!/model glm");
        assert!(!repl.shell_mode);
    }

    #[test]
    fn shell_mode_ends_on_backspace_or_esc_and_bang_mid_text_is_literal() {
        let mut repl = repl();
        press(&mut repl, KeyCode::Char('!'));
        press(&mut repl, KeyCode::Backspace);
        assert!(!repl.shell_mode);
        press(&mut repl, KeyCode::Char('!'));
        press(&mut repl, KeyCode::Esc);
        assert!(!repl.shell_mode);
        type_text(&mut repl, "hi!");
        assert!(!repl.shell_mode);
        assert_eq!(repl.textarea.text(), "hi!");
    }

    #[test]
    fn history_recall_restores_shell_mode() {
        let mut repl = repl();
        press(&mut repl, KeyCode::Char('!'));
        type_text(&mut repl, "ls");
        submitted(press(&mut repl, KeyCode::Enter));
        press(&mut repl, KeyCode::Up);
        assert!(repl.shell_mode);
        assert_eq!(repl.textarea.text(), "ls");
        press(&mut repl, KeyCode::Down);
        assert!(!repl.shell_mode);
        assert!(repl.textarea.is_empty());
    }

    #[test]
    fn typing_an_argument_lists_matching_models() {
        let mut repl = repl();
        type_text(&mut repl, "/model glm");
        let dropdown = repl.dropdown.as_ref().expect("glm matches two models");
        assert_eq!(
            dropdown.candidates,
            ["openrouter:z-ai/glm-4.6", "openrouter:z-ai/glm-4.5"]
        );
        let lines = dropdown.lines(80);
        assert!(lines[0].to_string().contains("$0.25/m in, $1.5/m out"));
    }

    #[test]
    fn enter_on_a_selected_model_submits_the_command() {
        let mut repl = repl();
        type_text(&mut repl, "/model glm");
        press(&mut repl, KeyCode::Down);
        match press(&mut repl, KeyCode::Enter) {
            KeyAction::Submit { text, .. } => assert_eq!(text, "/model openrouter:z-ai/glm-4.5"),
            _ => panic!("enter on an argument candidate submits"),
        }
    }

    #[test]
    fn tab_fills_the_model_without_submitting() {
        let mut repl = repl();
        type_text(&mut repl, "/model qwen");
        press(&mut repl, KeyCode::Tab);
        assert_eq!(repl.textarea.text(), "/model ollama:qwen3");
        assert!(repl.dropdown.is_none());
    }

    #[test]
    fn unknown_commands_get_no_argument_candidates() {
        let mut repl = repl();
        type_text(&mut repl, "/other glm");
        assert!(repl.dropdown.is_none());
    }

    #[test]
    fn command_candidates_show_the_first_line_of_their_description() {
        let mut repl = Repl::new(ReplConfig {
            available_commands: vec![
                CommandInfo::new("/model", "Switch model"),
                CommandInfo::new(
                    "/brainstorming",
                    format!(
                        "{}\nsecond line",
                        "Explore ideas before building. ".repeat(5)
                    ),
                ),
            ],
            ..Default::default()
        });
        type_text(&mut repl, "/");
        let dropdown = repl.dropdown.as_ref().expect("both commands match");
        let lines: Vec<String> = dropdown
            .lines(60)
            .iter()
            .map(|line| line.to_string())
            .collect();
        assert!(lines[0].contains("/model") && lines[0].contains("Switch model"));
        assert!(lines[1].contains("/brainstorming"), "{lines:#?}");
        assert!(lines[1].contains("Explore ideas") && lines[1].ends_with('\u{2026}'));
        assert!(!lines[1].contains("second line"));
    }
}
