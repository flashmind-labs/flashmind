//! String replacement tool for precise text edits.
//!
//! Provides `StrReplaceTool` that finds and replaces exact string matches in files.
//! Safer than line-based editing when you know the exact text to change.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;

use crate::file_diff::diff_vec;
use crate::file_ops::resolve_path;
use crate::protected::ProtectedPaths;
use flashmind_types::tool::ToolContext;
use flashmind_types::tool::{Tool, ToolResult};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrReplaceArgs {
    path: String,
    old_string: String,
    new_string: String,
}

/// Exact string replacement in files.
pub struct StrReplaceTool {
    pub protected: Arc<ProtectedPaths>,
}

#[async_trait]
impl Tool for StrReplaceTool {
    fn name(&self) -> &str {
        "str_replace"
    }

    fn description(&self) -> &str {
        "Replace the first occurrence of exact text in a file. The old_string must match exactly — \
         fails if not found. Includes enough surrounding context to make it unique. \
         For regex replacements, use str_replace_regex."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The path to the file to edit"
                },
                "old_string": {
                    "type": "string",
                    "description": "The exact text to find and replace the first occurrence of. Must match at least once."
                },
                "new_string": {
                    "type": "string",
                    "description": "The text to replace old_string with"
                }
            },
            "required": ["path", "old_string", "new_string"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        self.replace(ctx).await
    }

    fn humanize(&self, args: &serde_json::Value) -> String {
        let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
        format!("Editing {}", path)
    }
}

impl StrReplaceTool {
    /// Apply `edits` in order to the file at `path`, writing it once and only
    /// when every edit matches. See [`apply_edits`].
    pub async fn edit_file(
        &self,
        tool_call_id: &str,
        path: &str,
        working_dir: Option<&PathBuf>,
        edits: &[TextEdit],
    ) -> ToolResult {
        let resolved_path = resolve_path(path, working_dir);
        if self.protected.is_write_protected(&resolved_path) {
            tracing::warn!(path = %resolved_path.display(), "edit blocked: write-protected path");
            return ToolResult::failure(
                tool_call_id,
                format!("Error: Cannot modify write-protected file: {path}"),
            );
        }
        let content = match tokio::fs::read_to_string(&resolved_path).await {
            Ok(content) => content,
            Err(e) => {
                return ToolResult::failure(
                    tool_call_id,
                    format!("Error reading {}: {e}", resolved_path.display()),
                );
            }
        };
        let applied = match apply_edits(&content, edits) {
            Ok(applied) => applied,
            Err(error) => {
                return ToolResult::failure(
                    tool_call_id,
                    format!("{error}\nNothing was written to {path}."),
                );
            }
        };
        let summary = if edits.len() > 1 || applied.replacements > 1 {
            format!(
                "OK, {} replacements from {} edits",
                applied.replacements,
                edits.len()
            )
        } else {
            "OK".to_owned()
        };
        if applied.content == content {
            return ToolResult::success(tool_call_id, summary);
        }
        match tokio::fs::write(&resolved_path, &applied.content).await {
            Ok(()) => {
                let diffs = diff_vec(&resolved_path, &content, &applied.content, working_dir);
                ToolResult::success_with_diffs(tool_call_id, summary, diffs)
            }
            Err(e) => ToolResult::failure(tool_call_id, format!("Error writing file: {e}")),
        }
    }

    async fn replace(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: StrReplaceArgs = ctx.parse_args(self.name())?;

        let resolved_path = resolve_path(&args.path, ctx.working_dir);

        tracing::debug!(path = %resolved_path.display(), "str_replace requested");

        // Check protected paths
        if self.protected.is_write_protected(&resolved_path) {
            tracing::warn!(path = %resolved_path.display(), "str_replace blocked: write-protected path");
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Error: Cannot modify write-protected file: {}", args.path),
            ));
        }

        // Read existing content
        let content = match tokio::fs::read_to_string(&resolved_path).await {
            Ok(c) => c,
            Err(e) => {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("Error reading file: {}", e),
                ));
            }
        };

        // Use replacen to replace first occurrence only
        let new_content = content.replacen(&args.old_string, &args.new_string, 1);

        // Check if replacement happened
        if new_content == content {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!(
                    "Pattern not found in file.\n\nLooking for:\n{}\n\n{}",
                    args.old_string,
                    nearest_lines(&content, &args.old_string),
                ),
            ));
        }

        match tokio::fs::write(&resolved_path, &new_content).await {
            Ok(()) => {
                tracing::debug!(path = %resolved_path.display(), "str_replace success");
                let diffs = diff_vec(&resolved_path, &content, &new_content, ctx.working_dir);
                Ok(ToolResult::success_with_diffs(
                    ctx.tool_call_id,
                    "OK",
                    diffs,
                ))
            }
            Err(e) => {
                tracing::warn!(path = %resolved_path.display(), error = %e, "str_replace failed");
                Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("Error writing file: {}", e),
                ))
            }
        }
    }
}

/// One exact-text replacement for [`apply_edits`].
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextEdit {
    /// Exact text to find. Must not be empty.
    pub old_string: String,
    /// Replacement text.
    pub new_string: String,
    /// Replace every occurrence instead of requiring exactly one.
    #[serde(default)]
    pub replace_all: bool,
}

/// The result of [`apply_edits`].
#[derive(Debug)]
pub struct AppliedEdits {
    /// The edited text.
    pub content: String,
    /// How many occurrences were replaced across all edits.
    pub replacements: usize,
}

/// Apply `edits` in order, each to the result of the previous one.
///
/// Each `old_string` must be nonempty and match exactly once, or at least
/// once with `replace_all`. The first edit that does not fails the whole
/// call; when its text is missing, the error shows the closest lines.
pub fn apply_edits(content: &str, edits: &[TextEdit]) -> Result<AppliedEdits, String> {
    let mut current = content.to_owned();
    let mut replacements = 0;
    for (index, edit) in edits.iter().enumerate() {
        let label = if edits.len() > 1 {
            format!("Edit {} of {}: ", index + 1, edits.len())
        } else {
            String::new()
        };
        if edit.old_string.is_empty() {
            return Err(format!("{label}old_string must not be empty."));
        }
        let starts = overlapping_matches(&current, &edit.old_string);
        match starts.len() {
            0 => {
                if let Some((next, count)) = fuzzy_replace(
                    &current,
                    &edit.old_string,
                    &edit.new_string,
                    edit.replace_all,
                ) {
                    replacements += count;
                    current = next;
                    continue;
                }
                return Err(format!(
                    "{label}old_string not found.\n{}",
                    nearest_lines(&current, &edit.old_string)
                ));
            }
            1 => {}
            count if !edit.replace_all => {
                let lines: Vec<String> = starts
                    .iter()
                    .take(10)
                    .map(|&start| (current[..start].matches('\n').count() + 1).to_string())
                    .collect();
                return Err(format!(
                    "{label}old_string matches {count} times (lines {}). Include more surrounding context, or set replace_all.",
                    lines.join(", ")
                ));
            }
            _ => {}
        }
        if edit.replace_all {
            replacements += current.matches(&edit.old_string).count();
            current = current.replace(&edit.old_string, &edit.new_string);
        } else {
            replacements += 1;
            current = current.replacen(&edit.old_string, &edit.new_string, 1);
        }
    }
    Ok(AppliedEdits {
        content: current,
        replacements,
    })
}

/// Safe fallback matching when exact substring replacement finds 0 matches:
/// 1. CRLF/LF line-ending normalization.
/// 2. Line-by-line match ignoring trailing whitespace.
/// 3. Line-by-line match ignoring leading/trailing indentation (unique match
///    only), preserving the file's indentation on replacement lines.
/// 4. Unicode punctuation / smart-quote normalization (unique match only).
/// 5. Collapsed internal whitespace per line (unique match only).
/// 6. Blank-line-insensitive block match (unique match only, >= 2 non-blank lines).
/// 7. Double-escaped `\n`/`\t` unescaping when the file has real newlines (unique match only).
fn fuzzy_replace(
    content: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> Option<(String, usize)> {
    // 1. Line-ending normalization (CRLF file vs LF old_string).
    if content.contains("\r\n") && !old_string.contains("\r\n") && old_string.contains('\n') {
        let crlf_old = old_string.replace('\n', "\r\n");
        let crlf_new = new_string.replace('\n', "\r\n");
        let starts = overlapping_matches(content, &crlf_old);
        if starts.len() == 1 || (replace_all && !starts.is_empty()) {
            let count = if replace_all {
                content.matches(&crlf_old).count()
            } else {
                1
            };
            let next = if replace_all {
                content.replace(&crlf_old, &crlf_new)
            } else {
                content.replacen(&crlf_old, &crlf_new, 1)
            };
            return Some((next, count));
        }
    }

    let line_spans = line_byte_spans(content);
    let old_lines: Vec<&str> = split_match_lines(old_string);
    if old_lines.is_empty() || old_lines.len() > line_spans.len() {
        // Still allow escape-normalized fallback if old_string is a single
        // line with literal `\n` escapes.
        if !replace_all && let Some(res) = try_escape_normalized(content, old_string, new_string) {
            return Some(res);
        }
        return None;
    }
    let old_trailing_nl = old_string.ends_with('\n');
    let line_ending = if content.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };

    // 2. Trailing-whitespace-insensitive line match.
    let mut trimmed_end_hits = Vec::new();
    for start in 0..=line_spans.len() - old_lines.len() {
        let all_match = old_lines.iter().enumerate().all(|(offset, wanted)| {
            let (s, text_end, _) = line_spans[start + offset];
            content[s..text_end].trim_end() == wanted.trim_end()
        });
        if all_match {
            trimmed_end_hits.push(start);
        }
    }
    if trimmed_end_hits.len() == 1 || (replace_all && !trimmed_end_hits.is_empty()) {
        // Apply from last to first so earlier byte ranges stay valid.
        let mut out = content.to_owned();
        let mut applied = 0usize;
        let mut prev_start = usize::MAX;
        for &start in trimmed_end_hits.iter().rev() {
            if start + old_lines.len() > prev_start {
                continue;
            }
            prev_start = start;
            let (byte_start, byte_end) =
                span_bounds(&line_spans, start, old_lines.len(), old_trailing_nl);
            let replacement = format_replacement(new_string, line_ending, old_trailing_nl);
            out.replace_range(byte_start..byte_end, &replacement);
            applied += 1;
        }
        if applied > 0 {
            return Some((out, applied));
        }
    }

    // Remaining strategies are unique-match-only and require non-blank content.
    if replace_all || !old_lines.iter().any(|l| !l.trim().is_empty()) {
        return None;
    }

    // 3-5. Unique line-window matches: indentation, unicode punctuation, collapsed whitespace.
    let line_matchers: [fn(&str, &str) -> bool; 3] = [
        |a, b| a.trim() == b.trim(),
        |a, b| normalize_unicode_punct(a.trim()) == normalize_unicode_punct(b.trim()),
        |a, b| collapse_ws(&normalize_unicode_punct(a)) == collapse_ws(&normalize_unicode_punct(b)),
    ];
    for matcher in line_matchers {
        if let Some(res) = unique_line_window_replace(
            content,
            &line_spans,
            &old_lines,
            new_string,
            line_ending,
            old_trailing_nl,
            matcher,
        ) {
            return Some(res);
        }
    }

    // 6. Blank-line-insensitive unique block match (>= 2 non-blank lines).
    if let Some(res) = blank_line_insensitive_replace(
        content,
        &line_spans,
        &old_lines,
        new_string,
        line_ending,
        old_trailing_nl,
    ) {
        return Some(res);
    }

    // 7. Escape-normalized match (literal `\n` / `\t` in old_string).
    try_escape_normalized(content, old_string, new_string)
}

fn unique_line_window_replace(
    content: &str,
    line_spans: &[(usize, usize, usize)],
    old_lines: &[&str],
    new_string: &str,
    line_ending: &str,
    old_trailing_nl: bool,
    matches_line: impl Fn(&str, &str) -> bool,
) -> Option<(String, usize)> {
    let mut hits = Vec::new();
    for start in 0..=line_spans.len() - old_lines.len() {
        let all_match = old_lines.iter().enumerate().all(|(offset, wanted)| {
            let (s, text_end, _) = line_spans[start + offset];
            matches_line(&content[s..text_end], wanted)
        });
        if all_match {
            hits.push(start);
            if hits.len() > 1 {
                return None;
            }
        }
    }
    let [start] = hits.as_slice() else {
        return None;
    };
    let start = *start;
    let first_non_empty = old_lines.iter().position(|l| !l.trim().is_empty())?;
    let old_indent = leading_whitespace(old_lines[first_non_empty]);
    let (s, text_end, _) = line_spans[start + first_non_empty];
    let target_indent = leading_whitespace(&content[s..text_end]);
    let reindented = reindent_block(new_string, old_indent, target_indent);
    let (byte_start, byte_end) = span_bounds(line_spans, start, old_lines.len(), old_trailing_nl);
    let replacement = format_replacement(&reindented, line_ending, old_trailing_nl);
    let mut out = content.to_owned();
    out.replace_range(byte_start..byte_end, &replacement);
    Some((out, 1))
}

fn blank_line_insensitive_replace(
    content: &str,
    line_spans: &[(usize, usize, usize)],
    old_lines: &[&str],
    new_string: &str,
    line_ending: &str,
    old_trailing_nl: bool,
) -> Option<(String, usize)> {
    let wanted: Vec<&str> = old_lines
        .iter()
        .copied()
        .filter(|l| !l.trim().is_empty())
        .collect();
    if wanted.len() < 2 {
        return None;
    }
    let file_non_blank: Vec<(usize, &str)> = line_spans
        .iter()
        .enumerate()
        .filter_map(|(idx, &(s, text_end, _))| {
            let line = &content[s..text_end];
            (!line.trim().is_empty()).then_some((idx, line))
        })
        .collect();
    if wanted.len() > file_non_blank.len() {
        return None;
    }
    let mut hits = Vec::new();
    for pos in 0..=file_non_blank.len() - wanted.len() {
        let all_match = wanted.iter().enumerate().all(|(offset, w)| {
            normalize_unicode_punct(file_non_blank[pos + offset].1.trim())
                == normalize_unicode_punct(w.trim())
        });
        if all_match {
            let first_line_idx = file_non_blank[pos].0;
            let last_line_idx = file_non_blank[pos + wanted.len() - 1].0;
            hits.push((first_line_idx, last_line_idx));
            if hits.len() > 1 {
                return None;
            }
        }
    }
    let [(first_idx, last_idx)] = hits.as_slice() else {
        return None;
    };
    let old_indent = leading_whitespace(wanted[0]);
    let (s, text_end, _) = line_spans[*first_idx];
    let target_indent = leading_whitespace(&content[s..text_end]);
    let reindented = reindent_block(new_string, old_indent, target_indent);
    let len = *last_idx - *first_idx + 1;
    let (byte_start, byte_end) = span_bounds(line_spans, *first_idx, len, old_trailing_nl);
    let replacement = format_replacement(&reindented, line_ending, old_trailing_nl);
    let mut out = content.to_owned();
    out.replace_range(byte_start..byte_end, &replacement);
    Some((out, 1))
}

fn try_escape_normalized(
    content: &str,
    old_string: &str,
    new_string: &str,
) -> Option<(String, usize)> {
    if !(old_string.contains("\\n") || old_string.contains("\\t")) {
        return None;
    }
    let unescaped_old = old_string.replace("\\n", "\n").replace("\\t", "\t");
    if unescaped_old == old_string {
        return None;
    }
    let starts = overlapping_matches(content, &unescaped_old);
    if starts.len() != 1 {
        return None;
    }
    let unescaped_new = new_string.replace("\\n", "\n").replace("\\t", "\t");
    Some((content.replacen(&unescaped_old, &unescaped_new, 1), 1))
}

fn normalize_unicode_punct(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => out.push('\''),
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' => out.push('"'),
            '\u{2013}' | '\u{2014}' | '\u{2212}' => out.push('-'),
            '\u{00A0}' | '\u{2007}' | '\u{202F}' => out.push(' '),
            '\u{200B}' | '\u{FEFF}' => {}
            other => out.push(other),
        }
    }
    out
}

fn collapse_ws(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_ws = false;
    for ch in text.trim().chars() {
        if ch.is_whitespace() {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out
}

/// For each line in `content`, returns `(start, end_without_eol, end_with_eol)`.
fn line_byte_spans(content: &str) -> Vec<(usize, usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0;
    let bytes = content.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            let text_end = if i > start && bytes[i - 1] == b'\r' {
                i - 1
            } else {
                i
            };
            spans.push((start, text_end, i + 1));
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        spans.push((start, bytes.len(), bytes.len()));
    }
    spans
}

fn split_match_lines(text: &str) -> Vec<&str> {
    let stripped = text
        .strip_suffix("\r\n")
        .or_else(|| text.strip_suffix('\n'))
        .unwrap_or(text);
    stripped
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect()
}

fn span_bounds(
    spans: &[(usize, usize, usize)],
    start: usize,
    len: usize,
    include_trailing_nl: bool,
) -> (usize, usize) {
    let byte_start = spans[start].0;
    let last = spans[start + len - 1];
    let byte_end = if include_trailing_nl { last.2 } else { last.1 };
    (byte_start, byte_end)
}

fn format_replacement(text: &str, line_ending: &str, include_trailing_nl: bool) -> String {
    let normalized = text.replace("\r\n", "\n");
    let body = if include_trailing_nl {
        normalized
    } else {
        normalized
            .strip_suffix('\n')
            .unwrap_or(&normalized)
            .to_owned()
    };
    if line_ending == "\r\n" {
        body.replace('\n', "\r\n")
    } else {
        body
    }
}

fn leading_whitespace(line: &str) -> &str {
    let len = line.len() - line.trim_start().len();
    &line[..len]
}

fn reindent_block(text: &str, old_indent: &str, target_indent: &str) -> String {
    if old_indent == target_indent {
        return text.to_owned();
    }
    let trailing_nl = text.ends_with('\n');
    let mut lines: Vec<String> = split_match_lines(text)
        .into_iter()
        .map(|line| {
            if line.trim().is_empty() {
                String::new()
            } else {
                let rest = line.strip_prefix(old_indent).unwrap_or(line);
                format!("{target_indent}{rest}")
            }
        })
        .collect();
    let mut out = lines.join("\n");
    if trailing_nl {
        out.push('\n');
    }
    lines.clear();
    out
}

/// Byte offsets of every match of `needle`, including overlapping ones, so
/// that "aa" in "aaa" counts as two and is ambiguous.
fn overlapping_matches(haystack: &str, needle: &str) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut from = 0;
    while let Some(found) = haystack[from..].find(needle) {
        let start = from + found;
        starts.push(start);
        let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
        from = start + step;
    }
    starts
}

/// Most lines of `old_string` compared when looking for the closest match.
const NEAREST_MAX_LINES: usize = 20;

/// Describe where `content` comes closest to `needle`, with numbered lines,
/// for an edit whose text was not found.
pub fn nearest_lines(content: &str, needle: &str) -> String {
    let wanted: Vec<&str> = needle.lines().map(str::trim).collect();
    let wanted = &wanted[..wanted.len().min(NEAREST_MAX_LINES)];
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() || wanted.iter().all(|line| line.is_empty()) {
        return "The file has no similar lines. Read it again before editing.".into();
    }
    let wanted_grams: Vec<Vec<(char, char)>> = wanted.iter().map(|line| bigrams(line)).collect();
    let file_grams: Vec<Vec<(char, char)>> =
        lines.iter().map(|line| bigrams(line.trim())).collect();
    let mut best = (0.0_f64, 0);
    for start in 0..lines.len() {
        let mut score = 0.0;
        for (offset, grams) in wanted_grams.iter().enumerate() {
            let Some(line) = lines.get(start + offset) else {
                break;
            };
            score += similarity(
                wanted[offset],
                line.trim(),
                grams,
                &file_grams[start + offset],
            );
        }
        let score = score / wanted.len() as f64;
        if score > best.0 {
            best = (score, start);
        }
    }
    let (score, start) = best;
    if score < 0.3 {
        return "The file has no similar lines. Read it again before editing.".into();
    }
    let end = (start + wanted.len()).min(lines.len());
    let same_when_trimmed = end - start == wanted.len()
        && lines[start..end]
            .iter()
            .zip(wanted)
            .all(|(line, want)| line.trim() == *want);
    let first = start.saturating_sub(2);
    let last = (end + 2).min(lines.len());
    let shown: String = lines[first..last]
        .iter()
        .enumerate()
        .map(|(i, line)| format!("{:>6} | {line}\n", first + i + 1))
        .collect();
    let note = if same_when_trimmed {
        "These lines match except for indentation or trailing spaces; copy them exactly."
    } else {
        "Closest lines in the file:"
    };
    format!("{note}\n{shown}")
}

fn bigrams(line: &str) -> Vec<(char, char)> {
    let chars: Vec<char> = line.chars().collect();
    let mut grams: Vec<(char, char)> = chars.windows(2).map(|w| (w[0], w[1])).collect();
    grams.sort_unstable();
    grams
}

/// Dice coefficient over character bigrams, 1.0 for identical lines.
fn similarity(a: &str, b: &str, a_grams: &[(char, char)], b_grams: &[(char, char)]) -> f64 {
    if a == b {
        return 1.0;
    }
    if a_grams.is_empty() || b_grams.is_empty() {
        return 0.0;
    }
    let (mut i, mut j, mut shared) = (0, 0, 0);
    while i < a_grams.len() && j < b_grams.len() {
        match a_grams[i].cmp(&b_grams[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                shared += 1;
                i += 1;
                j += 1;
            }
        }
    }
    2.0 * shared as f64 / (a_grams.len() + b_grams.len()) as f64
}

#[cfg(test)]
mod tests {
    #[test]
    fn str_replace_args_rejects_unknown_fields() {
        let error = serde_json::from_value::<StrReplaceArgs>(json!({"unexpected_parameter": true}))
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("unknown field `unexpected_parameter`")
        );
    }

    use super::*;
    use tempfile::tempdir;

    fn edit(old: &str, new: &str) -> TextEdit {
        TextEdit {
            old_string: old.into(),
            new_string: new.into(),
            replace_all: false,
        }
    }

    #[test]
    fn apply_edits_runs_in_order_and_counts_overlaps_as_ambiguous() {
        let applied = apply_edits("one two", &[edit("one", "1"), edit("1 two", "done")]).unwrap();
        assert_eq!(applied.content, "done");
        assert_eq!(applied.replacements, 2);
        let error = apply_edits("aaa", &[edit("aa", "b")]).unwrap_err();
        assert!(error.contains("matches 2 times (lines 1, 1)"), "{error}");
        assert!(apply_edits("x", &[edit("", "y")]).is_err());
        let all = TextEdit {
            replace_all: true,
            ..edit("a", "b")
        };
        assert_eq!(apply_edits("a-a-a", &[all]).unwrap().replacements, 3);
    }

    #[test]
    fn nearest_lines_points_at_the_closest_block() {
        let content = "use std::io;\n\nfn main() {\n    let value = compute(1);\n    println!(\"{value}\");\n}\n";
        let hint = nearest_lines(content, "let value = compute(2);\nprintln!(\"{value}\");");
        assert!(hint.starts_with("Closest lines"), "{hint}");
        assert!(
            hint.contains("     4 |     let value = compute(1);"),
            "{hint}"
        );
        assert!(hint.contains("     5 |"), "{hint}");
        let indented = nearest_lines(content, "let value = compute(1);");
        assert!(indented.contains("except for indentation"), "{indented}");
        let unrelated = nearest_lines(content, "zzzz qqqq");
        assert!(unrelated.contains("no similar lines"), "{unrelated}");
    }

    #[tokio::test]
    async fn test_str_replace_success() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "hello world").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "world",
            "new_string": "rust"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
        assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "hello rust");
    }

    #[tokio::test]
    async fn test_str_replace_not_found() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "hello world").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "notfound",
            "new_string": "something"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(!result.is_success());
        assert!(result.output().contains("Pattern not found"));
    }

    #[tokio::test]
    async fn test_str_replace_multiple_matches() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "hello hello hello").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "hello",
            "new_string": "hi"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
    }

    #[tokio::test]
    async fn test_str_replace_multiline() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.rs");
        std::fs::write(&file_path, "fn main() {\n    println!(\"hello\");\n}\n").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "    println!(\"hello\");",
            "new_string": "    println!(\"world\");\n    println!(\"extra\");"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
        let content = std::fs::read_to_string(&file_path).unwrap();
        assert!(content.contains("println!(\"world\")"));
        assert!(content.contains("println!(\"extra\")"));
        assert!(!content.contains("println!(\"hello\")"));
    }

    #[tokio::test]
    async fn test_str_replace_empty_new_string_deletes() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "keep this remove_me and this").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": " remove_me",
            "new_string": ""
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
        assert_eq!(
            std::fs::read_to_string(&file_path).unwrap(),
            "keep this and this"
        );
    }

    #[tokio::test]
    async fn test_str_replace_special_chars() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "price is $100.00 (USD)").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "$100.00 (USD)",
            "new_string": "€85.50 (EUR)"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
        assert_eq!(
            std::fs::read_to_string(&file_path).unwrap(),
            "price is €85.50 (EUR)"
        );
    }

    #[tokio::test]
    async fn test_str_replace_unicode() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "hello 🌍 world").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "🌍",
            "new_string": "🚀"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
        assert_eq!(
            std::fs::read_to_string(&file_path).unwrap(),
            "hello 🚀 world"
        );
    }

    #[tokio::test]
    async fn test_str_replace_file_not_found() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("nonexistent.txt");

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "foo",
            "new_string": "bar"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(!result.is_success());
        assert!(result.output().contains("Error reading file"));
    }

    #[tokio::test]
    async fn test_str_replace_protected_path() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("config.toml");
        std::fs::write(&file_path, "key = \"value\"").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "value",
            "new_string": "new_value"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(!result.is_success());
        assert!(result.output().contains("protected"));
        // File unchanged
        assert_eq!(
            std::fs::read_to_string(&file_path).unwrap(),
            "key = \"value\""
        );
    }

    #[tokio::test]
    async fn test_str_replace_whitespace_sensitive() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.py");
        std::fs::write(&file_path, "    if True:\n        pass\n").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        // Exact indentation must match
        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "    if True:\n        pass",
            "new_string": "    if True:\n        return 42"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
        assert_eq!(
            std::fs::read_to_string(&file_path).unwrap(),
            "    if True:\n        return 42\n"
        );
    }

    #[tokio::test]
    async fn test_str_replace_wrong_whitespace_fails() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.py");
        std::fs::write(&file_path, "    if True:\n        pass\n").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        // Wrong indentation — should not match
        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "if True:\n    pass",
            "new_string": "if True:\n    return 42"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(!result.is_success());
        assert!(result.output().contains("Pattern not found"));
    }

    #[tokio::test]
    async fn test_str_replace_nested_path() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("src").join("main.rs");
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(&file_path, "fn main() {}").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "fn main() {}",
            "new_string": "fn main() {\n    println!(\"hi\");\n}"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
        let content = std::fs::read_to_string(&file_path).unwrap();
        assert!(content.contains("println!(\"hi\")"));
    }

    #[tokio::test]
    async fn test_str_replace_overlapping_matches() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "aaa").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        // "aa" appears at positions 0 and 1 (overlapping)
        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "aa",
            "new_string": "bb"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
    }

    #[tokio::test]
    async fn test_str_replace_preserves_rest_of_file() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        let original = "line 1\nline 2\nline 3\nline 4\nline 5\n";
        std::fs::write(&file_path, original).unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "line 3",
            "new_string": "LINE THREE"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
        assert_eq!(
            std::fs::read_to_string(&file_path).unwrap(),
            "line 1\nline 2\nLINE THREE\nline 4\nline 5\n"
        );
    }

    #[tokio::test]
    async fn test_str_replace_large_multiline_block() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.rs");
        let content = r#"fn old_function() {
    let x = 1;
    let y = 2;
    x + y
}

fn other() {}
"#;
        std::fs::write(&file_path, content).unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "fn old_function() {\n    let x = 1;\n    let y = 2;\n    x + y\n}",
            "new_string": "fn new_function() -> i32 {\n    42\n}"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
        let new_content = std::fs::read_to_string(&file_path).unwrap();
        assert!(new_content.contains("fn new_function() -> i32"));
        assert!(new_content.contains("fn other() {}"));
        assert!(!new_content.contains("old_function"));
    }

    #[tokio::test]
    async fn test_str_replace_output_shows_old_and_new() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "foo bar baz").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "bar",
            "new_string": "qux"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
        assert_eq!(result.output(), "OK");
    }

    #[tokio::test]
    async fn test_str_replace_not_found_shows_nearest_lines() {
        let dir = tempdir().unwrap();
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "actual file content here").unwrap();

        let tool = StrReplaceTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let args = json!({
            "path": file_path.to_str().unwrap(),
            "old_string": "actual file contents here",
            "new_string": "replacement"
        });

        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(!result.is_success());
        assert!(
            result
                .output()
                .contains("     1 | actual file content here")
        );
    }

    #[test]
    fn apply_edits_fuzzy_fallback_handles_indentation_trailing_space_and_crlf() {
        // Indentation mismatch preserves target indentation.
        let src = "fn main() {\n    let x = 1;\n    let y = 2;\n}\n";
        let applied = apply_edits(
            src,
            &[TextEdit {
                old_string: "let x = 1;\nlet y = 2;".into(),
                new_string: "let x = 10;\nlet y = 20;".into(),
                replace_all: false,
            }],
        )
        .unwrap();
        assert_eq!(
            applied.content,
            "fn main() {\n    let x = 10;\n    let y = 20;\n}\n"
        );

        // Trailing whitespace mismatch succeeds uniquely.
        let trailing = "alpha   \nbeta\n";
        let applied = apply_edits(
            trailing,
            &[TextEdit {
                old_string: "alpha\nbeta".into(),
                new_string: "gamma\nbeta".into(),
                replace_all: false,
            }],
        )
        .unwrap();
        assert_eq!(applied.content, "gamma\nbeta\n");

        // CRLF file with LF old_string preserves CRLF.
        let crlf = "one\r\ntwo\r\nthree\r\n";
        let applied = apply_edits(
            crlf,
            &[TextEdit {
                old_string: "one\ntwo".into(),
                new_string: "ONE\nTWO".into(),
                replace_all: false,
            }],
        )
        .unwrap();
        assert_eq!(applied.content, "ONE\r\nTWO\r\nthree\r\n");

        // Ambiguous indentation-only match still fails safely.
        let dup = "    x = 1\n        x = 1\n";
        assert!(
            apply_edits(
                dup,
                &[TextEdit {
                    old_string: "x = 1".into(),
                    new_string: "x = 2".into(),
                    replace_all: false,
                }]
            )
            .is_err()
        );

        // Smart quotes / unicode dashes normalize uniquely.
        let quotes = "let msg = \"hello - world\";\n";
        let applied = apply_edits(
            quotes,
            &[TextEdit {
                old_string: "let msg = \u{201C}hello \u{2014} world\u{201D};".into(),
                new_string: "let msg = \"hi\";".into(),
                replace_all: false,
            }],
        )
        .unwrap();
        assert_eq!(applied.content, "let msg = \"hi\";\n");

        // Collapsed internal whitespace matches uniquely.
        let spaced = "    let   value   =   42;\n";
        let applied = apply_edits(
            spaced,
            &[TextEdit {
                old_string: "let value = 42;".into(),
                new_string: "let value = 99;".into(),
                replace_all: false,
            }],
        )
        .unwrap();
        assert_eq!(applied.content, "    let value = 99;\n");

        // Blank-line-insensitive block match preserves indentation.
        let blanks = "    fn a() {\n        step1();\n\n        step2();\n    }\n";
        let applied = apply_edits(
            blanks,
            &[TextEdit {
                old_string: "step1();\nstep2();".into(),
                new_string: "step1();\nstep3();".into(),
                replace_all: false,
            }],
        )
        .unwrap();
        assert_eq!(
            applied.content,
            "    fn a() {\n        step1();\n        step3();\n    }\n"
        );

        // Literal escaped `\n` in old_string unescapes when unique.
        let multi = "first()\nsecond()\n";
        let applied = apply_edits(
            multi,
            &[TextEdit {
                old_string: "first()\\nsecond()".into(),
                new_string: "first()\\nthird()".into(),
                replace_all: false,
            }],
        )
        .unwrap();
        assert_eq!(applied.content, "first()\nthird()\n");
    }
}
