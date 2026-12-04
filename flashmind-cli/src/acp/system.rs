//! Additional system instructions entered during an ACP session.

use std::sync::Mutex;

use anyhow::Result;
use flashmind_core::{Conversation, ConversationEntry, EntryKind};

use super::open::Saved;
use crate::session::{SYSTEM_INSTRUCTIONS_TAG, append_unsaved_after};

#[derive(Default)]
pub(crate) struct SystemInstructions {
    /// Additions the transcript does not have yet.
    unsaved: Mutex<Vec<String>>,
}

impl SystemInstructions {
    pub(super) fn append(&self, conversation: &mut Conversation, instructions: &str) {
        Self::apply(conversation, instructions);
        lock(&self.unsaved).push(instructions.to_owned());
    }

    fn apply(conversation: &mut Conversation, instructions: &str) {
        let mut system = Self::current(conversation).to_owned();
        system.push_str("\n\n");
        system.push_str(instructions);
        conversation.set_system(system);
    }

    pub(super) fn current(conversation: &Conversation) -> &str {
        conversation
            .entries()
            .first()
            .filter(|entry| entry.is_system())
            .map_or("", |entry| entry.content())
    }

    /// Reapply the additions a transcript recorded after refreshing the
    /// launch prompt and files.
    pub(super) fn restore(conversation: &mut Conversation, additions: &[String]) -> Self {
        let timestamp = conversation.entries().first().map(|entry| entry.timestamp);
        for addition in additions {
            Self::apply(conversation, addition);
        }
        if let Some(timestamp) = timestamp
            && let Some(system) = conversation.entries_mut().first_mut()
        {
            system.timestamp = timestamp;
        }
        Self::default()
    }

    /// Append the new additions and the conversation's unsaved entries.
    pub(super) async fn save(
        &self,
        saved: &Saved,
        key: &str,
        conversation: &mut Conversation,
    ) -> Result<()> {
        let additions = std::mem::take(&mut *lock(&self.unsaved));
        let lines = additions
            .iter()
            .map(|addition| ConversationEntry {
                kind: EntryKind::Developer {
                    content: addition.clone(),
                    tag: Some(SYSTEM_INSTRUCTIONS_TAG.into()),
                    metadata: None,
                },
                timestamp: chrono::Utc::now(),
            })
            .collect();
        let result =
            append_unsaved_after(&saved.store, key, conversation, saved.writer.clone(), lines)
                .await;
        if result.is_err() {
            let mut unsaved = lock(&self.unsaved);
            let newer = std::mem::replace(&mut *unsaved, additions);
            unsaved.extend(newer);
        }
        result.map(drop)
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
