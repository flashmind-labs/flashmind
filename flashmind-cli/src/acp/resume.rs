//! What a session reopened in a new process gets back, and what it lost.

use std::path::{Path, PathBuf};

use anyhow::Result;
use flashmind_core::ConversationEntry;

use super::open::Opened;

/// Restores the working directory a resumed session last used, and tells the
/// model about it and about subagents that did not survive the restart.
/// Returns the directory the session works in.
pub(super) async fn restore(opened: &mut Opened, cwd: &Path) -> Result<PathBuf> {
    let saved_dir = match &opened.saved {
        Some(saved) => saved
            .store
            .header(&opened.key)
            .await?
            .and_then(|summary| summary.working_dir)
            .map(PathBuf::from),
        None => None,
    };
    let mut notes = Vec::new();
    let mut dir = cwd.to_path_buf();
    match saved_dir {
        Some(saved) if saved != cwd && saved.is_dir() => {
            notes.push(format!(
                "The working directory is now {}, where this session worked before it was resumed. Subsequent commands and file tools use this directory.",
                saved.display()
            ));
            opened.agent.set_working_dir(saved.clone());
            dir = saved;
        }
        Some(saved) if saved != cwd => notes.push(format!(
            "This session worked in {} before it was resumed, which no longer exists. It now works in {}.",
            saved.display(),
            cwd.display()
        )),
        _ => {}
    }
    let lost = lost_agents(opened.conversation.entries());
    if !lost.is_empty() {
        notes.push(format!(
            "The session was resumed in a new process. {LOST} {}. Delegate again if their work is still needed.",
            lost.join(", ")
        ));
    }
    if !notes.is_empty() {
        opened
            .conversation
            .add(ConversationEntry::system_message(notes.join("\n")));
    }
    Ok(dir)
}

/// Marks the note about lost subagents, so a later resume does not report
/// them again.
const LOST: &str =
    "These subagents were still working and are gone, with any work they had not reported:";

/// Subagents the conversation started and never heard back from, by the
/// label `delegate` gave them.
fn lost_agents(entries: &[ConversationEntry]) -> Vec<String> {
    // The 8 hex digits that start an agent's ID, with its label.
    let mut running: Vec<(String, String)> = Vec::new();
    for entry in entries {
        let content = entry.content();
        if content.contains(LOST) {
            // Every agent before an earlier resume was already reported.
            running.clear();
        } else if let Some(label) = content.strip_prefix("Agent spawned: ") {
            let label = label.lines().next().unwrap_or_default().trim();
            let short = label
                .rsplit_once('(')
                .and_then(|(_, id)| id.strip_suffix(')'))
                .unwrap_or(label);
            running.push((short.to_owned(), label.to_owned()));
        } else if let Some(rest) = content.strip_prefix("Subagent ")
            && let Some((_, id)) = rest.lines().next().unwrap_or_default().split_once(" (")
        {
            running.retain(|(short, _)| !id.starts_with(short.as_str()));
        }
    }
    running.into_iter().map(|(_, label)| label).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agents_without_a_result_are_lost() {
        let entries = [
            ConversationEntry::tool("one", "Agent spawned: indexer (0a1b2c3d)"),
            ConversationEntry::tool("two", "Agent spawned: 4e5f6a7b"),
            ConversationEntry::tool("three", "Agent spawned: writer (8c9d0e1f)"),
            ConversationEntry::system_message(
                "Subagent indexer (0a1b2c3d-0000-4000-8000-000000000000) completed:\nDone.\nTask: Index.",
            ),
        ];
        assert_eq!(lost_agents(&entries), ["4e5f6a7b", "writer (8c9d0e1f)"]);

        let later = [
            ConversationEntry::tool("one", "Agent spawned: indexer (0a1b2c3d)"),
            ConversationEntry::system_message(format!(
                "The session was resumed in a new process. {LOST} indexer (0a1b2c3d)."
            )),
            ConversationEntry::tool("two", "Agent spawned: writer (8c9d0e1f)"),
        ];
        assert_eq!(lost_agents(&later), ["writer (8c9d0e1f)"]);
    }
}
