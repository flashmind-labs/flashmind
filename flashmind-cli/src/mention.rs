//! `@mention` file-path autocompletion for the REPL.
//!
//! [`CwdMentionProvider`] walks the current working directory (respecting
//! common ignore directories) and returns matching relative paths for the
//! [`flashmind_tui::MentionProvider`] trait.  [`extract_mentions`] parses
//! `@path` tokens out of submitted text so the caller can attach file contents
//! as context.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use flashmind_tui::MentionProvider;

/// Directories that are never offered as mention candidates (fallback when
/// `.gitignore` is absent or doesn't cover these).
const IGNORED_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "target",
    "dist",
    "build",
    ".next",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "Pods",
    ".gradle",
    ".idea",
    ".vscode",
    "coverage",
    ".cache",
];

/// Maximum number of candidates to surface.
const MAX_CANDIDATES: usize = 40;
/// Maximum file size (in bytes) we'll attach as context.
const MAX_CONTEXT_BYTES: usize = 256 * 1024;
/// Maximum number of content search results.
const MAX_SEARCH_RESULTS: usize = 20;

/// Cwd-scoped file-path completion provider.
///
/// Walks the working directory once (lazily, on first [`complete`](Self::complete)
/// call) and caches the relative path list.  Subsequent calls filter the cache
/// by case-insensitive substring match, preferring paths whose *file name*
/// contains the query.  Hidden files are left out unless the query names a
/// hidden path segment, such as `.claude/`, which uses a second index.
#[derive(Debug)]
pub struct CwdMentionProvider {
    root: PathBuf,
    files: Mutex<Option<Vec<String>>>,
    hidden_files: Mutex<Option<Vec<String>>>,
}

impl CwdMentionProvider {
    pub fn new(root: PathBuf) -> Self {
        Self {
            root,
            files: Mutex::new(None),
            hidden_files: Mutex::new(None),
        }
    }
}

/// Relative paths of files under `root`, shortest first.  With `hidden`, only
/// files below a hidden path segment are returned; otherwise hidden files are
/// skipped.
fn index_files(root: &Path, hidden: bool) -> Vec<String> {
    let mut out = Vec::new();
    for entry in walker(root, hidden).flatten() {
        if out.len() >= 2000 {
            break;
        }
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if is_ignored(&rel_str) {
            continue;
        }
        if hidden {
            if !has_hidden_segment(&rel_str) {
                continue;
            }
        } else if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && name.starts_with('.')
            && name != ".well-known"
        {
            continue;
        }
        out.push(rel_str);
    }
    out.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    out
}

/// Whether a relative path has a segment starting with `.`, other than `.`
/// and `..`.
fn has_hidden_segment(path: &str) -> bool {
    path.split('/')
        .any(|seg| seg.starts_with('.') && seg != "." && seg != "..")
}

impl MentionProvider for CwdMentionProvider {
    fn complete(&self, query: &str) -> Vec<String> {
        // Strip `:N` line-number suffix from query before matching.
        let (path_query, _line) = split_line_ref(query);
        let q = path_query.to_lowercase();

        let hidden = has_hidden_segment(&q);
        let cache = if hidden {
            &self.hidden_files
        } else {
            &self.files
        };
        let mut guard = cache.lock().unwrap();
        let all = guard.get_or_insert_with(|| index_files(&self.root, hidden));

        if q.is_empty() {
            return all.iter().take(MAX_CANDIDATES).cloned().collect();
        }

        // Two buckets: file-name matches (preferred) then full-path matches.
        let mut name_hits: Vec<&String> = Vec::new();
        let mut path_hits: Vec<&String> = Vec::new();
        for f in all {
            let lower = f.to_lowercase();
            if !lower.contains(&q) {
                continue;
            }
            let basename = f.rsplit(['/', '\\']).next().unwrap_or(f);
            if basename.to_lowercase().contains(&q) {
                name_hits.push(f);
            } else {
                path_hits.push(f);
            }
            if name_hits.len() + path_hits.len() >= MAX_CANDIDATES {
                break;
            }
        }
        name_hits
            .iter()
            .chain(path_hits.iter())
            .map(|s| (*s).clone())
            .collect()
    }

    fn search_content(&self, query: &str) -> Vec<String> {
        search_content(&self.root, query)
    }
}

/// A resolved `@path` or `@path:line` mention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MentionRef {
    pub path: String,
    pub line: Option<usize>,
}

/// Split a path reference into `(path, optional_line)`.
fn split_line_ref(s: &str) -> (&str, Option<usize>) {
    if let Some(colon) = s.rfind(':') {
        let after = &s[colon + 1..];
        if !after.is_empty()
            && after.chars().all(|c| c.is_ascii_digit())
            && let Ok(n) = after.parse::<usize>()
        {
            return (&s[..colon], Some(n));
        }
    }
    (s, None)
}

/// Parse `@path` and `@path:line` tokens out of `text`.
///
/// A mention is an `@` at the start of the text or preceded by ASCII
/// whitespace, followed by a non-empty run of non-whitespace characters.  The
/// leading `@` is stripped.  Duplicates are removed while preserving order.
pub fn extract_mentions(text: &str) -> Vec<MentionRef> {
    let mut out: Vec<MentionRef> = Vec::new();
    for token in sigil_tokens(text, b'@') {
        let (path, line) = split_line_ref(token);
        if !out.iter().any(|m| m.path == path && m.line == line) {
            out.push(MentionRef {
                path: path.to_string(),
                line,
            });
        }
    }
    out
}

/// Parse `#query` tokens out of `text` for content search. A query has a
/// letter, and `##`, `#!` and `#[` start a heading, a script or an attribute.
pub fn extract_content_searches(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for token in sigil_tokens(text, b'#') {
        if token.starts_with(['#', '!', '[']) || !token.contains(char::is_alphabetic) {
            continue;
        }
        if !out.iter().any(|query| query == token) {
            out.push(token.to_string());
        }
    }
    out
}

/// Tokens that start with `sigil` at the start of `text` or after ASCII
/// whitespace and run to the next whitespace. The sigil and trailing
/// punctuation are removed; tokens left empty are skipped.
fn sigil_tokens(text: &str, sigil: u8) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == sigil && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && !bytes[end].is_ascii_whitespace() {
                end += 1;
            }
            let token = text[start..end].trim_end_matches([',', '.', ';', '!', '?', ')']);
            if !token.is_empty() {
                out.push(token);
            }
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

/// Walk `root` to depth 7, skipping git-ignored files, and hidden files
/// unless `hidden` is set.
fn walker(root: &Path, hidden: bool) -> ignore::Walk {
    let mut builder = ignore::WalkBuilder::new(root);
    builder
        .max_depth(Some(7))
        .hidden(!hidden)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true);
    builder.build()
}

/// Whether a root-relative path lies under one of [`IGNORED_DIRS`].
fn is_ignored(rel: &str) -> bool {
    IGNORED_DIRS
        .iter()
        .any(|d| rel.starts_with(d) || rel.contains(&format!("/{d}/")))
}

/// Search file contents under `root` for lines matching `query`.
fn search_content(root: &Path, query: &str) -> Vec<String> {
    let q_lower = query.to_lowercase();
    let mut results = Vec::new();
    for entry in walker(root, false).flatten() {
        if results.len() >= MAX_SEARCH_RESULTS {
            break;
        }
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let rel_str = rel.to_string_lossy();
        if is_ignored(&rel_str) {
            continue;
        }

        let Ok(file) = std::fs::File::open(path) else {
            continue;
        };
        let reader = BufReader::new(file);
        for (line_num, line) in reader.lines().enumerate() {
            if results.len() >= MAX_SEARCH_RESULTS {
                break;
            }
            let Ok(line) = line else { break };
            if line.to_lowercase().contains(&q_lower) {
                let preview: String = line.chars().take(80).collect();
                results.push(format!("{}:{}: {}", rel_str, line_num + 1, preview));
            }
        }
    }
    results
}

/// Read a mentioned file's contents, capped at [`MAX_CONTEXT_BYTES`].
///
/// Returns `None` for missing files, binary/non-UTF-8 files, or oversized
/// files (in which case a placeholder is returned instead so the model knows
/// the file exists but is too large).
pub fn read_mentioned_file(cwd: &Path, rel: &str) -> Option<String> {
    let path = cwd.join(rel);
    let meta = std::fs::metadata(&path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let bytes = std::fs::read(&path).ok()?;
    // Binary detection: NUL byte in the first 8KB ⇒ skip.
    let sniff = &bytes[..bytes.len().min(8192)];
    if sniff.contains(&0u8) {
        return Some(format!("<binary file, {} bytes>", bytes.len()));
    }
    if bytes.len() > MAX_CONTEXT_BYTES {
        return Some(format!(
            "<file too large: {} bytes; truncated>",
            bytes.len()
        ));
    }
    let content = String::from_utf8(bytes).ok()?;
    Some(content)
}

const FILES_INTRO: &str = "The user referenced the following files with @mentions.";
const SEARCH_INTRO: &str = "The user searched for the following content with #queries:";

/// Build a single context block string for a set of mentioned files.
///
/// Files that cannot be read are noted by name so the model is aware they were
/// referenced but inaccessible.  Returns `None` if no mentions resolved to any
/// content (readable or not).
pub fn build_context_block(cwd: &Path, mentions: &[MentionRef]) -> Option<String> {
    if mentions.is_empty() {
        return None;
    }
    let mut block = format!("{FILES_INTRO} Their contents are included below for context:\n");
    for mention in mentions {
        let rel = &mention.path;
        match (read_mentioned_file(cwd, rel), mention.line) {
            (Some(content), Some(line)) => {
                let lines: Vec<&str> = content.lines().collect();
                let start = line.saturating_sub(11);
                let end = (line + 20).min(lines.len());
                let window: String = lines
                    .get(start..end)
                    .unwrap_or(&[])
                    .iter()
                    .enumerate()
                    .map(|(i, l)| format!("{:>4} {l}", start + i + 1))
                    .collect::<Vec<_>>()
                    .join("\n");
                block.push_str(&format!(
                    "\n<file path=\"{rel}\" lines=\"{}-{}\">\n{window}\n</file>\n",
                    start + 1,
                    end
                ));
            }
            (Some(content), None) => {
                block.push_str(&format!("\n<file path=\"{rel}\">\n{content}\n</file>\n"));
            }
            (None, _) => {
                block.push_str(&format!(
                    "\n<file path=\"{rel}\">\n(unable to read: not found, not a file, or unreadable)\n</file>\n"
                ));
            }
        }
    }
    Some(block)
}

/// Whether `content` is one of the context blocks attached to a prompt.
pub(crate) fn is_context_block(content: &str) -> bool {
    content.starts_with(FILES_INTRO) || content.starts_with(SEARCH_INTRO)
}

/// The results of the `#query` searches in `prompt`. They read many files, so
/// they run on a blocking thread.
pub async fn search_context(cwd: &Path, prompt: &str) -> Option<String> {
    let queries = extract_content_searches(prompt);
    if queries.is_empty() {
        return None;
    }
    let cwd = cwd.to_path_buf();
    tokio::task::spawn_blocking(move || build_search_context_block(&cwd, &queries))
        .await
        .unwrap_or_else(|error| {
            tracing::warn!(%error, "content search failed");
            None
        })
}

/// Build context from `#query` content search results.
pub fn build_search_context_block(cwd: &Path, queries: &[String]) -> Option<String> {
    if queries.is_empty() {
        return None;
    }
    let mut block = format!("{SEARCH_INTRO}\n");
    let mut any = false;
    for query in queries {
        let results = search_content(cwd, query);
        if results.is_empty() {
            continue;
        }
        any = true;
        block.push_str(&format!("\n## Results for #{query}\n"));
        for result in &results {
            block.push_str(&format!("  {result}\n"));
        }
    }
    if any { Some(block) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mref(path: &str) -> MentionRef {
        MentionRef {
            path: path.to_string(),
            line: None,
        }
    }

    fn mref_line(path: &str, line: usize) -> MentionRef {
        MentionRef {
            path: path.to_string(),
            line: Some(line),
        }
    }

    #[test]
    fn extracts_simple_mentions() {
        let text = "look at @src/main.rs and @README.md please";
        assert_eq!(
            extract_mentions(text),
            vec![mref("src/main.rs"), mref("README.md")]
        );
    }

    #[test]
    fn ignores_at_inside_words() {
        assert!(extract_mentions("paco@hello.com").is_empty());
        assert_eq!(extract_mentions("email me at @x"), vec![mref("x")]);
    }

    #[test]
    fn deduplicates() {
        assert_eq!(extract_mentions("@a @a @b"), vec![mref("a"), mref("b")]);
        assert_eq!(extract_mentions("@a @b @a"), vec![mref("a"), mref("b")]);
    }

    #[test]
    fn trims_trailing_punctuation() {
        assert_eq!(
            extract_mentions("see @src/main.rs, then @lib.rs."),
            vec![mref("src/main.rs"), mref("lib.rs")]
        );
    }

    #[test]
    fn start_of_text_mention() {
        assert_eq!(
            extract_mentions("@Cargo.toml is great"),
            vec![mref("Cargo.toml")]
        );
    }

    #[test]
    fn extracts_line_references() {
        assert_eq!(
            extract_mentions("@src/main.rs:42"),
            vec![mref_line("src/main.rs", 42)]
        );
        assert_eq!(
            extract_mentions("check @lib.rs:100 and @util.rs"),
            vec![mref_line("lib.rs", 100), mref("util.rs")]
        );
    }

    #[test]
    fn extracts_content_searches() {
        assert_eq!(
            extract_content_searches("look for #ToolContext in code"),
            vec!["ToolContext"]
        );
        assert!(extract_content_searches("no hash").is_empty());
        assert_eq!(extract_content_searches("#foo #bar"), vec!["foo", "bar"]);
        assert_eq!(
            extract_content_searches("Fix this:\n#größe\nand #2fa_code, #_private"),
            vec!["größe", "2fa_code", "_private"]
        );
    }

    #[test]
    fn pasted_headings_comments_and_issue_numbers_start_no_search() {
        for text in [
            "# Title\n\n## Heading\n### More ###\n####",
            "See #42, #1.2 and (#7).",
            "#!/usr/bin/env python3\n# A comment.\n    # Another one.\nprint(1)  # done",
            "#!/bin/sh\n#\n#----\n######\necho $#",
            "#[derive(Debug)]\nstruct Example;\n#![allow(unused)]",
            "##Heading without a space",
        ] {
            assert_eq!(extract_content_searches(text), Vec::<String>::new());
        }
    }

    #[test]
    fn completes_hidden_files_only_for_hidden_queries() {
        let dir = tempfile::tempdir().expect("temp dir");
        let skills = dir.path().join(".claude/skills");
        std::fs::create_dir_all(&skills).expect("create dirs");
        std::fs::write(skills.join("SKILL.md"), "skill").expect("write");
        std::fs::create_dir_all(dir.path().join(".git")).expect("create dirs");
        std::fs::write(dir.path().join(".git/config"), "git").expect("write");
        std::fs::write(dir.path().join("README.md"), "readme").expect("write");

        let provider = CwdMentionProvider::new(dir.path().to_path_buf());
        assert_eq!(provider.complete("skill"), Vec::<String>::new());
        assert_eq!(
            provider.complete(".claude/"),
            vec![".claude/skills/SKILL.md"]
        );
        assert_eq!(provider.complete(".git"), Vec::<String>::new());
        assert_eq!(provider.complete("read"), vec!["README.md"]);
    }
}
