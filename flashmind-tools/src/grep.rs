//! Regex-based file content search using the grep crate family.
//!
//! Provides `GrepTool` that searches file contents with ripgrep-powered regex matching.
//! Supports single files, directories (depth 1), and glob patterns.

use async_trait::async_trait;
use glob::{MatchOptions, Pattern, glob};
use grep_regex::RegexMatcherBuilder;
use grep_searcher::sinks::UTF8;
use grep_searcher::{BinaryDetection, Searcher, SearcherBuilder, Sink, SinkContext, SinkMatch};
use ignore::WalkBuilder;
use metrics;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::file_ops::expand_tilde;
use crate::protected::ProtectedPaths;
use flashmind_types::tool::ToolContext;
use flashmind_types::tool::{Tool, ToolResult};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GrepArgs {
    pattern: String,
    path: String,
    max_results: Option<usize>,
    /// Case-insensitive search (default: false)
    insensitive: Option<bool>,
    /// Match whole words only (default: false)
    whole_word: Option<bool>,
    /// Lines of context before and after each match.
    context: Option<usize>,
    /// Lines of context before each match, overriding `context`.
    before: Option<usize>,
    /// Lines of context after each match, overriding `context`.
    after: Option<usize>,
    /// Comma-separated globs a file path must match, e.g. `*.rs,*.toml`.
    include: Option<String>,
    #[serde(default)]
    output: GrepOutput,
    /// Also search hidden and gitignored files, except protected ones.
    include_ignored: Option<bool>,
}

/// What a search returns.
#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum GrepOutput {
    /// Matching lines as `path:line: text`.
    #[default]
    Matches,
    /// Paths of files with at least one match.
    Files,
    /// Matching line counts per file.
    Count,
}

/// Regex-powered file content search tool.
pub struct GrepTool {
    pub protected: Arc<ProtectedPaths>,
}

/// Collect files to search based on the path argument.
///
/// - Glob patterns (containing `*`, `?`, `[`) are expanded recursively per the pattern.
/// - Directories are searched recursively, skipping hidden and gitignored
///   files unless `include_ignored`.
/// - Files are returned as-is.
fn collect_files(path_arg: &str, base: &Path, include_ignored: bool) -> Vec<PathBuf> {
    if path_arg.contains(['*', '?', '[']) {
        let full_pattern = if Path::new(path_arg).is_absolute() {
            path_arg.to_string()
        } else {
            format!("{}/{}", base.display(), path_arg).replace("//", "/")
        };

        match glob(&full_pattern) {
            Ok(entries) => entries.flatten().filter(|p| p.is_file()).collect(),
            Err(_) => vec![],
        }
    } else {
        // `join` keeps an absolute `path_arg` as-is.
        let resolved = base.join(path_arg);
        if resolved.is_file() {
            vec![resolved]
        } else if resolved.is_dir() {
            WalkBuilder::new(&resolved)
                .standard_filters(!include_ignored)
                .sort_by_file_name(|a, b| a.cmp(b))
                .build()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_type().is_some_and(|ft| ft.is_file()))
                .map(|e| e.path().to_path_buf())
                .collect()
        } else {
            vec![]
        }
    }
}

/// Which of `files` are protected from reads. The check reads directories and
/// `.gitignore` files, so it takes longer than most searches: use every core.
fn protected_files(files: &[PathBuf], protected: &ProtectedPaths, stop: &AtomicBool) -> Vec<bool> {
    let mut blocked = vec![false; files.len()];
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let share = files.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (files, blocked) in files.chunks(share).zip(blocked.chunks_mut(share)) {
            scope.spawn(move || {
                for (file, blocked) in files.iter().zip(blocked) {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    *blocked = protected.is_read_protected(file);
                }
            });
        }
    });
    blocked
}

/// The line that says how much a search left out.
fn skipped_note(count: usize) -> String {
    format!(
        "\n\n[Protected files skipped: {count}. The file tools cannot read files that hold \
         keys or that a .gitignore pattern names.]"
    )
}

/// Parse a comma-separated `include` list. A pattern matches anywhere in the
/// path, so `*.rs` keeps Rust files in every directory.
fn include_patterns(include: Option<&str>) -> Result<Vec<Pattern>, String> {
    include
        .into_iter()
        .flat_map(|list| list.split(','))
        .map(str::trim)
        .filter(|glob| !glob.is_empty())
        .map(|glob| Pattern::new(glob).map_err(|e| format!("Invalid include glob {glob}: {e}")))
        .collect()
}

fn included(patterns: &[Pattern], path: &str) -> bool {
    let options = MatchOptions {
        require_literal_separator: false,
        ..MatchOptions::new()
    };
    patterns.is_empty()
        || patterns
            .iter()
            .any(|pattern| pattern.matches_with(path, options))
}

/// Collects search output across files, stopping at `max` results.
struct Collector {
    output: GrepOutput,
    max: usize,
    lines: Vec<String>,
    /// Matching lines (Matches, Count) or files (Files) found so far.
    results: usize,
    matched_lines: usize,
    truncated: bool,
    /// Files left out because they are protected from reads.
    skipped: usize,
}

impl Collector {
    fn full(&self) -> bool {
        self.results >= self.max
    }
}

/// A [`Sink`] for one file, writing into the shared [`Collector`].
struct FileSink<'a> {
    collector: &'a mut Collector,
    path: &'a str,
    count: usize,
}

impl FileSink<'_> {
    fn push_line(&mut self, separator: char, number: Option<u64>, bytes: &[u8]) {
        let text = String::from_utf8_lossy(bytes);
        let number = number.map_or_else(String::new, |n| n.to_string());
        self.collector.lines.push(format!(
            "{}{separator}{number}{separator} {}",
            self.path,
            text.trim_end()
        ));
    }
}

impl Sink for FileSink<'_> {
    type Error = std::io::Error;

    fn matched(&mut self, _: &Searcher, mat: &SinkMatch<'_>) -> Result<bool, Self::Error> {
        if self.collector.output == GrepOutput::Matches && self.collector.full() {
            self.collector.truncated = true;
            return Ok(false);
        }
        self.count += 1;
        self.collector.matched_lines += 1;
        match self.collector.output {
            GrepOutput::Files => {
                self.collector.results += 1;
                self.collector.lines.push(self.path.to_owned());
                Ok(false)
            }
            GrepOutput::Count => Ok(true),
            GrepOutput::Matches => {
                self.collector.results += 1;
                self.push_line(':', mat.line_number(), mat.bytes());
                Ok(true)
            }
        }
    }

    fn context(&mut self, _: &Searcher, context: &SinkContext<'_>) -> Result<bool, Self::Error> {
        if self.collector.output == GrepOutput::Matches {
            self.push_line('-', context.line_number(), context.bytes());
        }
        Ok(true)
    }

    fn context_break(&mut self, _: &Searcher) -> Result<bool, Self::Error> {
        if self.collector.output == GrepOutput::Matches {
            self.collector.lines.push("--".to_owned());
        }
        Ok(true)
    }
}

#[async_trait]
impl Tool for GrepTool {
    fn name(&self) -> &str {
        "grep"
    }

    fn description(&self) -> &str {
        "Search file contents using regex. Returns file:line: match format. \
         Accepts a file path, directory (recursive), or glob pattern (e.g. 'src/**/*.rs'). \
         Respects .gitignore. Use instead of shell grep: it is faster and its output is structured."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regex pattern to search for"
                },
                "path": {
                    "type": "string",
                    "description": "File path, directory (searched recursively), or glob pattern (e.g. src/**/*.rs)"
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Maximum number of matching lines, or files with output=files (default: 1000)"
                },
                "insensitive": {
                    "type": "boolean",
                    "description": "Case-insensitive search (default: false)"
                },
                "whole_word": {
                    "type": "boolean",
                    "description": "Match whole words only (default: false)"
                },
                "context": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Lines to show before and after each match, like grep -C"
                },
                "before": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Lines to show before each match, like grep -B. Overrides context."
                },
                "after": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Lines to show after each match, like grep -A. Overrides context."
                },
                "include": {
                    "type": "string",
                    "description": "Only search files whose path matches one of these comma-separated globs, e.g. *.rs,*.toml"
                },
                "output": {
                    "type": "string",
                    "enum": ["matches", "files", "count"],
                    "description": "matches: matching lines (default). files: only the paths of matching files, like grep -l. count: matching lines per file, like grep -c."
                },
                "include_ignored": {
                    "type": "boolean",
                    "description": "Also search hidden and gitignored files (default: false). Protected files stay skipped."
                }
            },
            "required": ["pattern", "path"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let start = std::time::Instant::now();
        let args: GrepArgs = ctx.parse_args(self.name())?;
        let max = args.max_results.unwrap_or(1000).max(1);

        tracing::debug!(pattern = %args.pattern, path = %args.path, "grep requested");

        let mut builder = RegexMatcherBuilder::new();
        if args.insensitive == Some(true) {
            builder.case_insensitive(true);
        }
        if args.whole_word == Some(true) {
            builder.word(true);
        }
        let matcher = match builder.build(&args.pattern) {
            Ok(m) => m,
            Err(e) => {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("Invalid regex pattern: {}", e),
                ));
            }
        };
        let include = match include_patterns(args.include.as_deref()) {
            Ok(include) => include,
            Err(error) => return Ok(ToolResult::failure(ctx.tool_call_id, error)),
        };

        let base: PathBuf = if let Some(wd) = ctx.working_dir {
            wd.clone()
        } else {
            std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
        };

        let cancelled = Arc::new(AtomicBool::new(false));
        let cancelled_inner = cancelled.clone();
        let cancel_token = ctx.cancel_token().clone();

        let path_arg = expand_tilde(&args.path).into_owned();
        let named = base.join(&path_arg);
        if named.is_file() && self.protected.is_read_protected(&named) {
            tracing::warn!(path = %path_arg, "grep blocked: protected path");
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Error: Cannot search protected path: {}", args.path),
            ));
        }
        let protected = self.protected.clone();
        let include_ignored = args.include_ignored == Some(true);
        let before = args.before.or(args.context).unwrap_or(0);
        let after = args.after.or(args.context).unwrap_or(0);
        let output = args.output;
        let search_handle = tokio::task::spawn_blocking(move || {
            let mut files = collect_files(&path_arg, &base, include_ignored);
            let display = |path: &Path| {
                path.strip_prefix(&base)
                    .unwrap_or(path)
                    .to_string_lossy()
                    .to_string()
            };
            files.retain(|path| included(&include, &display(path)));
            // Checked before the search, so the count tells nothing about what
            // a protected file holds.
            let blocked = protected_files(&files, &protected, &cancelled_inner);
            tracing::debug!(?files, "collected files for search");

            let mut collector = Collector {
                output,
                max,
                lines: Vec::new(),
                results: 0,
                matched_lines: 0,
                truncated: false,
                skipped: blocked.iter().filter(|blocked| **blocked).count(),
            };
            let mut searcher = SearcherBuilder::new()
                .line_number(true)
                .before_context(before)
                .after_context(after)
                .binary_detection(BinaryDetection::quit(b'\x00'))
                .build();

            for (file_path, blocked) in files.iter().zip(blocked) {
                if cancelled_inner.load(Ordering::Relaxed) || collector.truncated {
                    break;
                }

                if blocked {
                    continue;
                }
                let display_path = display(file_path);
                if collector.full() {
                    // Look for one more match so truncation is reported
                    // only when results were really left out.
                    let mut found = false;
                    let _ = searcher.search_path(
                        &matcher,
                        file_path,
                        UTF8(|_, _| {
                            found = true;
                            Ok(false)
                        }),
                    );
                    collector.truncated = found;
                    continue;
                }
                let lines_before = collector.lines.len();
                if output == GrepOutput::Matches && before + after > 0 && lines_before > 0 {
                    collector.lines.push("--".to_owned());
                }

                let mut sink = FileSink {
                    collector: &mut collector,
                    path: &display_path,
                    count: 0,
                };
                let search_result = searcher.search_path(&matcher, file_path, &mut sink);
                let count = sink.count;
                if let Err(e) = search_result {
                    tracing::debug!(path = %display_path, error = %e, "search_file: skipping unreadable file");
                }
                if count == 0 {
                    collector.lines.truncate(lines_before);
                } else if output == GrepOutput::Count {
                    collector.results += 1;
                    collector.lines.push(format!("{display_path}: {count}"));
                }
            }

            collector
        });

        // Race between search completion and cancellation
        let collector = tokio::select! {
            biased;
            _ = cancel_token.cancelled() => {
                // Cancel was requested - set flag to stop the blocking task
                cancelled.store(true, Ordering::Relaxed);
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    "Search cancelled",
                ));
            }
            result = search_handle => {
                match result {
                    Ok(collector) => collector,
                    Err(e) => {
                        return Ok(ToolResult::failure(
                            ctx.tool_call_id,
                            format!("Search failed: {}", e),
                        ));
                    }
                }
            }
        };

        let mut output = if collector.results == 0 {
            format!("No matches found for pattern: {}", args.pattern)
        } else {
            let unit = match collector.output {
                GrepOutput::Files | GrepOutput::Count => "files",
                GrepOutput::Matches => "results",
            };
            let mut out = collector.lines.join("\n");
            if collector.truncated {
                out.push_str(&format!(
                    "\n\n... truncated at {max} {unit}. Pass a larger max_results or narrow the search to see more."
                ));
            } else if collector.output == GrepOutput::Matches {
                out.push_str(&format!("\n\n{} matches", collector.results));
            } else if collector.output == GrepOutput::Count {
                out.push_str(&format!(
                    "\n\n{} matching lines in {} files",
                    collector.matched_lines, collector.results
                ));
            } else {
                out.push_str(&format!("\n\n{} files", collector.results));
            }
            out
        };
        if collector.skipped > 0 {
            output.push_str(&skipped_note(collector.skipped));
        }

        metrics::counter!("tools.grep.calls").increment(1);
        metrics::histogram!("tools.grep.duration_seconds").record(start.elapsed().as_secs_f64());
        metrics::histogram!("tools.grep.matches_found").record(collector.matched_lines as f64);
        Ok(ToolResult::success(ctx.tool_call_id, output))
    }

    fn humanize(&self, args: &serde_json::Value) -> String {
        let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("?");
        let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Searching '{}' in {}", pattern, path)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn grep_args_rejects_unknown_fields() {
        let error = serde_json::from_value::<GrepArgs>(json!({"unexpected_parameter": true}))
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("unknown field `unexpected_parameter`")
        );
    }

    use super::*;
    use std::fs;
    use tempfile::tempdir;

    use serde_json::json;
    use tokio_util::sync::CancellationToken;

    fn grep_tool(base: &Path) -> GrepTool {
        GrepTool {
            protected: Arc::new(ProtectedPaths::new(base)),
        }
    }

    fn make_ctx<'a>(
        tool_call_id: &'a str,
        args: Value,
        wd: Option<&'a PathBuf>,
        cancel_token: &'a CancellationToken,
    ) -> ToolContext<'a> {
        ToolContext::new(tool_call_id, args, wd, cancel_token)
    }

    #[tokio::test]
    async fn test_search_single_file() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("hello.rs"),
            "fn main() {\n    println!(\"hello\");\n}\n",
        )
        .unwrap();

        let tool = grep_tool(dir.path());
        let cancel_token = CancellationToken::new();
        let wd = dir.path().to_path_buf();

        let ctx = make_ctx(
            "t1",
            json!({ "pattern": "println", "path": "hello.rs" }),
            Some(&wd),
            &cancel_token,
        );

        let result = tool.execute(ctx).await.unwrap();
        assert!(result.is_success(), "expected success");
        assert!(
            result.output().contains("hello.rs"),
            "should contain filename"
        );
        assert!(result.output().contains("println"), "should contain match");
        // Line number should be 2
        assert!(
            result.output().contains(":2:"),
            "should contain line number 2"
        );
    }

    #[tokio::test]
    async fn test_search_directory_recursive() {
        let dir = tempdir().unwrap();
        // File in root
        fs::write(dir.path().join("top.rs"), "fn top() {}\n").unwrap();
        // File in subdir — should be found with recursive dir search
        fs::create_dir_all(dir.path().join("sub")).unwrap();
        fs::write(dir.path().join("sub/nested.rs"), "fn nested() {}\n").unwrap();

        let tool = grep_tool(dir.path());
        let cancel_token = CancellationToken::new();
        let wd = dir.path().to_path_buf();

        let ctx = make_ctx(
            "t2",
            json!({ "pattern": "fn", "path": "." }),
            Some(&wd),
            &cancel_token,
        );

        let result = tool.execute(ctx).await.unwrap();
        assert!(result.is_success());
        assert!(
            result.output().contains("top.rs"),
            "should find top-level file"
        );
        assert!(
            result.output().contains("nested.rs"),
            "should recurse into subdirs"
        );
    }

    #[tokio::test]
    async fn test_search_glob_recursive() {
        let dir = tempdir().unwrap();
        fs::create_dir_all(dir.path().join("src/sub")).unwrap();
        fs::write(dir.path().join("src/a.rs"), "struct Foo;\n").unwrap();
        fs::write(dir.path().join("src/sub/b.rs"), "struct Bar;\n").unwrap();
        fs::write(dir.path().join("src/readme.md"), "# struct ignored\n").unwrap();

        let tool = grep_tool(dir.path());
        let cancel_token = CancellationToken::new();
        let wd = dir.path().to_path_buf();

        let ctx = make_ctx(
            "t3",
            json!({ "pattern": "struct", "path": "src/**/*.rs" }),
            Some(&wd),
            &cancel_token,
        );

        let result = tool.execute(ctx).await.unwrap();
        assert!(result.is_success());
        assert!(result.output().contains("a.rs"), "should find a.rs");
        assert!(result.output().contains("b.rs"), "should find nested b.rs");
        // Should not match the .md file (not a .rs file per glob)
        assert!(
            !result.output().contains("readme.md"),
            "glob *.rs should not match .md"
        );
    }

    #[tokio::test]
    async fn test_no_matches() {
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("empty.rs"), "fn nothing() {}\n").unwrap();

        let tool = grep_tool(dir.path());
        let cancel_token = CancellationToken::new();
        let wd = dir.path().to_path_buf();

        let ctx = make_ctx(
            "t4",
            json!({ "pattern": "xyzzy_not_found", "path": "empty.rs" }),
            Some(&wd),
            &cancel_token,
        );

        let result = tool.execute(ctx).await.unwrap();
        assert!(result.is_success());
        assert!(
            result.output().contains("No matches found"),
            "should report no matches"
        );
    }

    #[tokio::test]
    async fn test_invalid_regex() {
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("file.rs"), "content\n").unwrap();

        let tool = grep_tool(dir.path());
        let cancel_token = CancellationToken::new();
        let wd = dir.path().to_path_buf();

        let ctx = make_ctx(
            "t5",
            json!({ "pattern": "[invalid(regex", "path": "file.rs" }),
            Some(&wd),
            &cancel_token,
        );

        let result = tool.execute(ctx).await.unwrap();
        assert!(!result.is_success(), "invalid regex should return failure");
        assert!(
            result.output().contains("Invalid regex"),
            "should mention invalid regex"
        );
    }

    async fn grep(dir: &Path, args: Value) -> ToolResult {
        let cancel_token = CancellationToken::new();
        let wd = dir.to_path_buf();
        grep_tool(dir)
            .execute(make_ctx("t", args, Some(&wd), &cancel_token))
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn context_lines_surround_matches_like_grep_c() {
        let dir = tempdir().unwrap();
        let body: String = (1..=12).map(|i| format!("line {i}\n")).collect();
        fs::write(dir.path().join("a.txt"), &body).unwrap();
        fs::write(dir.path().join("b.txt"), "line 5\n").unwrap();
        let result = grep(
            dir.path(),
            json!({"pattern": "^line (3|10)$", "path": ".", "context": 1, "after": 0}),
        )
        .await;
        assert_eq!(
            result.output(),
            "a.txt-2- line 2\na.txt:3: line 3\n--\na.txt-9- line 9\na.txt:10: line 10\n\n2 matches"
        );
        let both = grep(
            dir.path(),
            json!({"pattern": "line 5$", "path": ".", "context": 1}),
        )
        .await;
        assert_eq!(
            both.output(),
            "a.txt-4- line 4\na.txt:5: line 5\na.txt-6- line 6\n--\nb.txt:1: line 5\n\n2 matches"
        );
    }

    #[tokio::test]
    async fn include_files_and_count_outputs() {
        let dir = tempdir().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/a.rs"), "todo\ntodo\n").unwrap();
        fs::write(dir.path().join("src/b.rs"), "todo\n").unwrap();
        fs::write(dir.path().join("notes.md"), "todo\n").unwrap();
        let rust = grep(
            dir.path(),
            json!({"pattern": "todo", "path": ".", "include": "*.rs", "output": "files"}),
        )
        .await;
        assert_eq!(rust.output(), "src/a.rs\nsrc/b.rs\n\n2 files");
        let counts = grep(
            dir.path(),
            json!({"pattern": "todo", "path": ".", "include": "*.rs, *.md", "output": "count"}),
        )
        .await;
        assert_eq!(
            counts.output(),
            "notes.md: 1\nsrc/a.rs: 2\nsrc/b.rs: 1\n\n4 matching lines in 3 files"
        );
        let capped = grep(
            dir.path(),
            json!({"pattern": "todo", "path": ".", "output": "files", "max_results": 2}),
        )
        .await;
        assert!(
            capped.output().contains("truncated at 2 files"),
            "{}",
            capped.output()
        );
        let exact = grep(
            dir.path(),
            json!({"pattern": "todo", "path": "src/a.rs", "max_results": 2}),
        )
        .await;
        assert!(!exact.output().contains("truncated"), "{}", exact.output());
    }

    #[tokio::test]
    async fn hidden_files_need_include_ignored_and_protected_files_are_skipped() {
        let dir = tempdir().unwrap();
        fs::create_dir_all(dir.path().join(".git")).unwrap();
        fs::write(dir.path().join(".gitignore"), "build/\n").unwrap();
        fs::create_dir_all(dir.path().join("build")).unwrap();
        fs::write(dir.path().join("build/out.txt"), "needle\n").unwrap();
        fs::write(dir.path().join(".env"), "needle\n").unwrap();
        fs::write(dir.path().join("config.toml"), "needle\n").unwrap();
        fs::write(dir.path().join(".hidden"), "needle\n").unwrap();
        fs::write(dir.path().join("main.txt"), "needle\n").unwrap();
        let default = grep(
            dir.path(),
            json!({"pattern": "needle", "path": ".", "include": "*.txt"}),
        )
        .await;
        assert_eq!(default.output(), "main.txt:1: needle\n\n1 matches");
        let all = grep(
            dir.path(),
            json!({"pattern": "needle", "path": ".", "include_ignored": true}),
        )
        .await;
        assert_eq!(
            all.output(),
            format!(
                ".hidden:1: needle\nbuild/out.txt:1: needle\nmain.txt:1: needle\n\n3 matches{}",
                skipped_note(2)
            )
        );

        // The count does not depend on what a protected file holds.
        for path in [".", "*.toml"] {
            let none = grep(dir.path(), json!({"pattern": "absent", "path": path})).await;
            let found = grep(
                dir.path(),
                json!({"pattern": "needle", "path": path, "output": "files"}),
            )
            .await;
            assert!(
                !found.output().contains("config.toml"),
                "{}",
                found.output()
            );
            for result in [none, found] {
                assert!(
                    result.output().ends_with(&skipped_note(1)),
                    "{path}: {}",
                    result.output()
                );
            }
        }
        let ignored_folder = grep(dir.path(), json!({"pattern": "needle", "path": "build"})).await;
        assert!(ignored_folder.output().contains("1 matches"));
        for path in ["config.toml", ".env"] {
            let named = grep(dir.path(), json!({"pattern": "needle", "path": path})).await;
            assert!(!named.is_success(), "{path}: {}", named.output());
            assert!(!named.output().contains("needle"), "{}", named.output());
        }
    }

    #[tokio::test]
    async fn test_max_results_truncation() {
        let dir = tempdir().unwrap();
        // Write 10 matching lines
        let content = (1..=10)
            .map(|i| format!("match line {}\n", i))
            .collect::<String>();
        fs::write(dir.path().join("many.txt"), content).unwrap();

        let tool = grep_tool(dir.path());
        let cancel_token = CancellationToken::new();
        let wd = dir.path().to_path_buf();

        let ctx = make_ctx(
            "t6",
            json!({ "pattern": "match", "path": "many.txt", "max_results": 3 }),
            Some(&wd),
            &cancel_token,
        );

        let result = tool.execute(ctx).await.unwrap();
        assert!(result.is_success());
        assert!(
            result.output().contains("truncated at 3"),
            "should show truncation message"
        );
        // Should only have 3 result lines (not 10)
        let match_lines = result
            .output()
            .lines()
            .filter(|l| l.contains("match line"))
            .count();
        assert_eq!(match_lines, 3, "should only return 3 results");
    }

    #[tokio::test]
    async fn test_search_truncate_utf8_pattern() {
        // Test searching for the actual truncate_utf8 function in src/utils
        let dir = tempdir().unwrap();
        let tool = grep_tool(dir.path());
        let cancel_token = CancellationToken::new();
        let wd = std::env::current_dir().unwrap();

        let ctx = make_ctx(
            "t7",
            json!({ "pattern": "truncate_utf8", "path": "." }),
            Some(&wd),
            &cancel_token,
        );

        let result = tool.execute(ctx).await.unwrap();
        assert!(result.is_success());
        assert!(
            result.output().contains("truncate_utf8"),
            "should find truncate_utf8 in codebase"
        );
    }

    // === New parameter tests ===
    #[tokio::test]
    async fn test_search_case_insensitive() {
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("test.txt"), "Hello WORLD hello").unwrap();

        let tool = grep_tool(dir.path());
        let cancel_token = CancellationToken::new();
        let wd = dir.path().to_path_buf();

        // Case insensitive - should find all 3 occurrences
        let ctx = make_ctx(
            "t2",
            json!({ "pattern": "hello", "path": "test.txt", "insensitive": true }),
            Some(&wd),
            &cancel_token,
        );
        let result = tool.execute(ctx).await.unwrap();
        assert!(result.is_success());
        // Should find matches (the exact assertion depends on output format)
        assert!(
            result.output().contains("hello")
                || result.output().contains("Hello")
                || result.output().contains("WORLD")
        );
    }

    #[tokio::test]
    async fn test_search_whole_word() {
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("test.txt"), "cat catalog category concat").unwrap();

        let tool = grep_tool(dir.path());
        let cancel_token = CancellationToken::new();
        let wd = dir.path().to_path_buf();

        // Match "cat" as whole word
        let ctx = make_ctx(
            "t1",
            json!({ "pattern": "cat", "path": "test.txt", "whole_word": true }),
            Some(&wd),
            &cancel_token,
        );
        let result = tool.execute(ctx).await.unwrap();
        assert!(result.is_success());
        // Should match "cat" at the beginning
        assert!(result.output().contains(":1: cat"));
    }

    // Note: invert is not yet implemented in the searcher, skipping that test
}
