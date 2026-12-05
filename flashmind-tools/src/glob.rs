//! Glob pattern matching for file discovery.
//!
//! Provides `GlobTool` that finds files matching glob patterns like `**/*.rs`.

use async_trait::async_trait;
use metrics;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::protected::ProtectedPaths;
use flashmind_types::tool::ToolContext;
use flashmind_types::tool::{Tool, ToolResult};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GlobArgs {
    pattern: String,
    max_results: Option<usize>,
}

/// Paths listed when the caller does not pass `max_results`.
const DEFAULT_MAX_RESULTS: usize = 20;

/// Pattern-based file discovery tool.
pub struct GlobTool {
    pub protected: Arc<ProtectedPaths>,
}

#[async_trait]
impl Tool for GlobTool {
    fn name(&self) -> &str {
        "glob"
    }

    fn description(&self) -> &str {
        "Find files by name pattern. Use ** for recursive matching (e.g. src/**/*.rs). Returns matching file paths. Use grep to search file contents instead."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern to match (e.g., **/*.rs, src/**/*.toml). Relative to working directory."
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Most paths to list (default: 20)"
                }
            },
            "required": ["pattern"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let start = std::time::Instant::now();
        let args: GlobArgs = ctx.parse_args(self.name())?;

        // Use working directory as base for relative patterns, or current dir if no workspace
        let base: PathBuf = if let Some(wd) = ctx.working_dir {
            wd.clone()
        } else {
            std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
        };

        tracing::debug!(pattern = %args.pattern, "glob requested");

        // Build glob pattern from base + pattern
        let full_pattern = if args.pattern.starts_with('/') {
            args.pattern.clone()
        } else {
            format!("{}/{}", base.display(), args.pattern).replace("//", "/")
        };

        // Run glob in spawn_blocking and race it against cancellation. The OS
        // thread can't be aborted from the outside, so we share an AtomicBool
        // and check it between entries.
        let base_clone = base.clone();
        let pattern_clone = full_pattern.clone();
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancelled_inner = cancelled.clone();
        let cancel_token = ctx.cancel_token().clone();

        let glob_handle = tokio::task::spawn_blocking(move || {
            let mut results: Vec<String> = Vec::new();
            let entries = glob::glob(&pattern_clone).map_err(|e| e.to_string())?;

            for entry in entries.flatten() {
                if cancelled_inner.load(Ordering::Relaxed) {
                    break;
                }
                if entry.is_file() {
                    let rel_path = entry
                        .strip_prefix(&base_clone)
                        .unwrap_or(&entry)
                        .to_string_lossy()
                        .to_string();
                    results.push(rel_path);
                }
            }

            results.sort();
            Ok::<_, String>(results)
        });

        let matches = tokio::select! {
            biased;
            _ = cancel_token.cancelled() => {
                cancelled.store(true, Ordering::Relaxed);
                return Ok(ToolResult::failure(ctx.tool_call_id, "Glob cancelled"));
            }
            joined = glob_handle => match joined {
                Ok(Ok(m)) => m,
                Ok(Err(e)) => {
                    return Ok(ToolResult::failure(
                        ctx.tool_call_id,
                        format!("Invalid glob pattern: {}", e),
                    ));
                }
                Err(e) => {
                    return Ok(ToolResult::failure(
                        ctx.tool_call_id,
                        format!("Glob task failed: {}", e),
                    ));
                }
            },
        };

        let max = args.max_results.unwrap_or(DEFAULT_MAX_RESULTS).max(1);
        let result = if matches.is_empty() {
            format!("No files found matching pattern: {}", args.pattern)
        } else {
            let count = matches.len();
            let preview = matches[..count.min(max)].join("\n");
            if count > max {
                format!(
                    "Found {count} files:\n{preview}\n...and {} more. Pass a larger max_results to see more.",
                    count - max
                )
            } else {
                format!("Found {count} files:\n{preview}")
            }
        };

        metrics::counter!("tools.glob.calls").increment(1);
        metrics::histogram!("tools.glob.duration_seconds").record(start.elapsed().as_secs_f64());
        metrics::histogram!("tools.glob.matches_found").record(matches.len() as f64);
        Ok(ToolResult::success(ctx.tool_call_id, result))
    }

    fn humanize(&self, args: &serde_json::Value) -> String {
        let pattern = args.get("pattern").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Finding files matching {}", pattern)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn glob_args_rejects_unknown_fields() {
        let error = serde_json::from_value::<GlobArgs>(json!({"unexpected_parameter": true}))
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

    #[tokio::test]
    async fn test_glob_basic() {
        let dir = tempdir().unwrap();

        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/main.rs"), "").unwrap();
        fs::write(dir.path().join("src/lib.rs"), "").unwrap();

        let tool = GlobTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        use tokio_util::sync::CancellationToken;

        let cancel_token = CancellationToken::new();
        let wd = dir.path().to_path_buf();
        let ctx = ToolContext::new(
            "test-id",
            json!({ "pattern": "**/*.rs" }),
            Some(&wd),
            &cancel_token,
        );

        let result = tool.execute(ctx).await.unwrap();

        assert!(result.is_success());
        assert!(result.output().contains("main.rs"));
        assert!(result.output().contains("lib.rs"));
    }

    #[tokio::test]
    async fn max_results_controls_how_many_paths_are_listed() {
        use tokio_util::sync::CancellationToken;

        let dir = tempdir().unwrap();
        for i in 0..30 {
            fs::write(dir.path().join(format!("f{i:02}.rs")), "").unwrap();
        }
        let tool = GlobTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };
        let cancel_token = CancellationToken::new();
        let wd = dir.path().to_path_buf();
        let run = |args| tool.execute(ToolContext::new("t", args, Some(&wd), &cancel_token));
        let default = run(json!({"pattern": "*.rs"})).await.unwrap();
        assert!(default.output().contains("f19.rs"));
        assert!(!default.output().contains("f20.rs"));
        assert!(
            default
                .output()
                .contains("...and 10 more. Pass a larger max_results")
        );
        let all = run(json!({"pattern": "*.rs", "max_results": 30}))
            .await
            .unwrap();
        assert!(all.output().contains("f29.rs"));
        assert!(!all.output().contains("more"));
    }

    #[tokio::test]
    async fn test_glob_returns_failure_when_pre_cancelled() {
        use tokio_util::sync::CancellationToken;

        let dir = tempdir().unwrap();
        fs::write(dir.path().join("a.rs"), "").unwrap();

        let tool = GlobTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
        };

        let cancel_token = CancellationToken::new();
        cancel_token.cancel();

        let wd = dir.path().to_path_buf();
        let ctx = ToolContext::new(
            "test-id",
            json!({ "pattern": "**/*.rs" }),
            Some(&wd),
            &cancel_token,
        );

        // Should return promptly with a cancellation failure, NOT block on
        // the spawn_blocking task completing.
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), tool.execute(ctx))
            .await
            .expect("glob did not return within 2s of cancellation")
            .unwrap();

        assert!(!result.is_success(), "expected failure on cancel");
        assert!(
            result.output().contains("cancel"),
            "expected cancellation message, got: {}",
            result.output()
        );
    }
}
