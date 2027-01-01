//! What each conversation was last told about a file, so that diagnostics
//! that did not change are not repeated after every edit.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use super::protocol::{Diagnostic, render_diagnostics};

/// Files remembered across all conversations. The longest unedited goes first.
const MAX_FILES: usize = 256;
/// Diagnostics listed after one edit.
const LIMIT: usize = 20;

#[derive(PartialEq, Eq)]
struct Key {
    conversation: u64,
    path: PathBuf,
}

/// Diagnostics reported per conversation and file, least recently edited first.
#[derive(Default)]
pub(super) struct DiagnosticHistory {
    files: VecDeque<(Key, Vec<Diagnostic>)>,
}

impl DiagnosticHistory {
    /// Describe `current` relative to the last report for `path`, and keep it.
    pub(super) fn report(
        &mut self,
        conversation: u64,
        path: &Path,
        current: Vec<Diagnostic>,
    ) -> String {
        let key = Key {
            conversation,
            path: path.to_path_buf(),
        };
        let previous = self
            .files
            .iter()
            .position(|(known, _)| *known == key)
            .and_then(|index| self.files.remove(index));
        let output = match previous {
            Some((_, previous)) => changes(path, previous, &current),
            None => render_diagnostics(path, &current, LIMIT),
        };
        if self.files.len() == MAX_FILES {
            self.files.pop_front();
        }
        self.files.push_back((key, current));
        output
    }
}

/// New diagnostics in full, with counts of the unchanged and cleared ones.
/// Positions are ignored when matching, since an edit above moves them.
fn changes(path: &Path, mut previous: Vec<Diagnostic>, current: &[Diagnostic]) -> String {
    let mut new = Vec::new();
    for diagnostic in current {
        let known = previous.iter().position(|old| {
            old.severity == diagnostic.severity && old.message == diagnostic.message
        });
        match known {
            Some(index) => {
                previous.swap_remove(index);
            }
            None => new.push(diagnostic.clone()),
        }
    }
    let cleared = previous.len();
    let unchanged = current.len() - new.len();
    if current.is_empty() && cleared > 0 {
        return format!("No diagnostics reported. {cleared} earlier cleared.");
    }
    let mut lines = Vec::new();
    if !new.is_empty() || current.is_empty() {
        lines.push(render_diagnostics(path, &new, LIMIT));
    }
    if unchanged > 0 {
        lines.push(format!(
            "{unchanged} unchanged diagnostics in {} not repeated (`lsp` diagnostics lists all).",
            path.display()
        ));
    }
    if cleared > 0 {
        lines.push(format!("{cleared} earlier diagnostics cleared."));
    }
    lines.join("\n")
}
