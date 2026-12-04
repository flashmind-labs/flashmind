//! Line diffs between a file's old and new content.
//!
//! Tools read the file before they change it and diff against that, so
//! nothing is cached between calls.

use std::path::{Path, PathBuf};

use similar::{ChangeTag, TextDiff};

use crate::file_ops::to_relative_path;
use flashmind_types::tool::{DiffLine, FileDiff};

/// Number of unchanged context lines to keep on each side of a change.
const CONTEXT: usize = 2;

/// Compute structured diff lines between `old_content` and `new_content`.
///
/// Returns `None` if the contents are equal.
///
/// Unchanged lines more than `CONTEXT` lines away from a change are
/// elided; each elided run is marked by a `Context` line with `line: 0`.
pub fn diff(old_content: &str, new_content: &str) -> Option<Vec<DiffLine>> {
    if old_content == new_content {
        return None;
    }

    let text_diff = TextDiff::from_lines(old_content, new_content);

    let raw: Vec<DiffLine> = text_diff
        .iter_all_changes()
        .map(|change| {
            let line = change.old_index().or(change.new_index()).unwrap_or(0) as u64 + 1;
            let content = change.to_string_lossy().trim_end_matches('\n').to_string();
            match change.tag() {
                ChangeTag::Insert => DiffLine::Added { line, content },
                ChangeTag::Delete => DiffLine::Removed { line, content },
                ChangeTag::Equal => DiffLine::Context { line, content },
            }
        })
        .collect();

    // Keep every Added/Removed line plus up to `CONTEXT` unchanged lines
    // on each side of it.
    let n = raw.len();
    let mut keep = vec![false; n];
    for (i, entry) in raw.iter().enumerate() {
        if !matches!(entry, DiffLine::Context { .. }) {
            let lo = i.saturating_sub(CONTEXT);
            let hi = (i + CONTEXT).min(n - 1);
            keep[lo..=hi].fill(true);
        }
    }

    let elision = || DiffLine::Context {
        line: 0,
        content: String::new(),
    };
    let mut lines = Vec::new();
    for (i, entry) in raw.into_iter().enumerate() {
        if !keep[i] {
            continue;
        }
        // Mark the gap before this kept run.
        if i > 0 && !keep[i - 1] {
            lines.push(elision());
        }
        lines.push(entry);
    }
    // Mark a trailing gap at the end of the file.
    if !lines.is_empty() && !keep[n - 1] {
        lines.push(elision());
    }

    if lines.is_empty() {
        return None;
    }

    Some(lines)
}

/// Compute diff and return as a `Vec<FileDiff>` (empty if no diff).
pub fn diff_vec(
    path: &Path,
    old_content: &str,
    new_content: &str,
    working_dir: Option<&PathBuf>,
) -> Vec<FileDiff> {
    diff(old_content, new_content)
        .map(|diff| {
            let path = to_relative_path(path, working_dir);
            vec![FileDiff { path, diff }]
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbered(changed: Option<(usize, &str)>, n: usize) -> String {
        (1..=n)
            .map(|i| match changed {
                Some((at, text)) if at == i => format!("{text}\n"),
                _ => format!("line {i}\n"),
            })
            .collect()
    }

    #[test]
    fn diff_returns_none_when_content_unchanged() {
        assert!(diff("no changes here\n", "no changes here\n").is_none());
    }

    #[test]
    fn diff_produces_structured_diff_on_change() {
        let result = diff(
            "line one\nline two\nline three\n",
            "line one\nline TWO\nline three\n",
        )
        .expect("expected a diff");

        assert_eq!(result.len(), 4);
        assert!(matches!(&result[0], DiffLine::Context { content, .. } if content == "line one"));
        assert!(matches!(&result[1], DiffLine::Removed { content, .. } if content == "line two"));
        assert!(matches!(&result[2], DiffLine::Added { content, .. } if content == "line TWO"));
        assert!(matches!(&result[3], DiffLine::Context { content, .. } if content == "line three"));
    }

    #[test]
    fn diff_context_window_trims_distant_unchanged_lines() {
        let result = diff(&numbered(None, 20), &numbered(Some((10, "line TEN")), 20)).unwrap();

        // Context 8,9 + Removed + Added + Context 11,12, plus a marker each side.
        assert_eq!(result.len(), 8);
        let has = |text: &str| {
            result
                .iter()
                .any(|d| matches!(d, DiffLine::Context { content, .. } if content == text))
        };
        assert!(has("line 8"));
        assert!(has("line 12"));
        assert!(!has("line 1"));
        assert!(!has("line 20"));
        assert_eq!(
            result
                .iter()
                .filter(|d| matches!(d, DiffLine::Context { line: 0, .. }))
                .count(),
            2
        );
    }

    #[test]
    fn diff_vec_is_empty_without_changes() {
        assert!(diff_vec(Path::new("/srv/a.txt"), "a\n", "a\n", None).is_empty());
    }
}
