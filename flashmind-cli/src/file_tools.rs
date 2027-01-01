use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use async_trait::async_trait;
use flashmind_core::CancellationToken;
use flashmind_tools::file_ops::{
    DirListing, FileWriteTool, expand_tilde, list_dir, number_lines, resolve_path, select_lines,
};
use flashmind_tools::glob::GlobTool;
use flashmind_tools::grep::GrepTool;
use flashmind_tools::lsp::{LspManager, RenamePlan, RenameRequest};
use flashmind_tools::protected::ProtectedPaths;
use flashmind_tools::text_replace::{StrReplaceTool, TextEdit};
use flashmind_types::tool::{Tool, ToolConcurrency, ToolContext, ToolRegistry, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Tracks file contents seen or written in this session so blind overwrites of
/// unread files and stale edits after external disk changes are caught.
#[derive(Default)]
struct FileReadTracker {
    seen: Mutex<HashMap<PathBuf, FileStamp>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    len: usize,
    hash: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrackedState {
    NotRead,
    Fresh,
    Stale,
}

impl FileStamp {
    fn from_bytes(bytes: &[u8]) -> Self {
        // Fast FNV-1a 64-bit hash; immune to coarse filesystem mtime granularity.
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        Self {
            len: bytes.len(),
            hash,
        }
    }
}

impl FileReadTracker {
    fn record(&self, path: &Path, bytes: &[u8]) {
        let key = normalize_file_key(path);
        crate::lock(&self.seen).insert(key, FileStamp::from_bytes(bytes));
    }

    fn verify(&self, path: &Path, current_bytes: &[u8]) -> TrackedState {
        let key = normalize_file_key(path);
        let seen = crate::lock(&self.seen);
        match seen.get(&key) {
            None => TrackedState::NotRead,
            Some(&stamp) if stamp == FileStamp::from_bytes(current_bytes) => TrackedState::Fresh,
            Some(_) => TrackedState::Stale,
        }
    }

    async fn check_before_mutate(
        &self,
        path: &Path,
        display_path: &str,
        require_read: bool,
    ) -> Result<(), String> {
        let Ok(current_bytes) = tokio::fs::read(path).await else {
            return Ok(());
        };
        match self.verify(path, &current_bytes) {
            TrackedState::Fresh => Ok(()),
            TrackedState::NotRead if require_read => Err(format!(
                "Refusing to overwrite existing file `{display_path}` without reading it first. Call `read` first, or use `edit`."
            )),
            TrackedState::NotRead => Ok(()),
            TrackedState::Stale => {
                let verb = if require_read {
                    "overwriting"
                } else {
                    "editing"
                };
                Err(format!(
                    "File `{display_path}` changed on disk since you last read it. Call `read` again before {verb}."
                ))
            }
        }
    }
}

fn truncate_preview(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        text.to_owned()
    } else {
        format!("{}...", &text[..text.floor_char_boundary(max_bytes)])
    }
}

/// Normalize a path for tracker and concurrency keys even before the file exists.
fn normalize_file_key(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name())
        && let Ok(canon_parent) = std::fs::canonicalize(parent)
    {
        return canon_parent.join(name);
    }
    path.to_path_buf()
}

fn path_concurrency_key(path: &str, working_dir: Option<&PathBuf>) -> String {
    let abs = absolute_path(path, working_dir);
    format!("file:{}", normalize_file_key(&abs).display())
}

pub fn register_file_tools(
    registry: &mut ToolRegistry,
    protected: &Arc<ProtectedPaths>,
    lsp: Option<Arc<LspManager>>,
) {
    let tracker = Arc::new(FileReadTracker::default());
    registry.register(Arc::new(ReadTool {
        protected: protected.clone(),
        tracker: tracker.clone(),
    }));
    registry.register(Arc::new(WriteTool {
        tool: FileWriteTool {
            protected: protected.clone(),
        },
        lsp: lsp.clone(),
        tracker: tracker.clone(),
    }));
    registry.register(Arc::new(EditTool {
        tool: StrReplaceTool {
            protected: protected.clone(),
        },
        lsp: lsp.clone(),
        tracker: tracker.clone(),
    }));
    if let Some(lsp) = lsp {
        registry.register(Arc::new(RenameTool {
            lsp,
            protected: protected.clone(),
            tracker,
        }));
    }
    registry.register(Arc::new(FindTool {
        files: GlobTool {
            protected: protected.clone(),
        },
        contents: GrepTool {
            protected: protected.clone(),
        },
    }));
    registry.alias("file_read", "read");
    registry.alias("read_lines", "read");
    registry.alias("file_write", "write");
    registry.alias("str_replace", "edit");
}

/// `path` with `~` expanded and made absolute against the working directory.
fn absolute_path(path: &str, working_dir: Option<&PathBuf>) -> PathBuf {
    resolve_path(&expand_tilde(path), working_dir)
}

/// The path a call names. `file_path` is what other harnesses call it.
fn path_arg(args: &Value) -> Option<&str> {
    args.get("path")
        .or_else(|| args.get("file_path"))
        .and_then(Value::as_str)
}

/// Calls that write the same file run one after another.
fn write_concurrency(args: &Value, working_dir: Option<&PathBuf>) -> ToolConcurrency {
    path_arg(args).map_or(ToolConcurrency::Serial, |path| {
        ToolConcurrency::WriteKeys(vec![path_concurrency_key(path, working_dir)])
    })
}

async fn append_diagnostics(
    result: &mut ToolResult,
    lsp: Option<&LspManager>,
    path: &Path,
    cwd: Option<&Path>,
    cancel: &CancellationToken,
    prior_syntax_error: Option<&str>,
    conversation: u64,
) {
    if !result.is_success() {
        return;
    }
    if let Some(lsp) = lsp {
        match lsp
            .diagnostics_after_edit(path, cwd, cancel, conversation)
            .await
        {
            Ok(Some(message)) => {
                result.append_text(&format!("\n\n{message}"));
                return;
            }
            Ok(None) => {}
            Err(error) => {
                result.append_text(&format!("\n\nDiagnostics unavailable: {error:#}"));
                return;
            }
        }
    }
    if let Some(error) = syntax_check(path).await
        && prior_syntax_error != Some(error.as_str())
    {
        result.append_text(&format!("\n\nSyntax error:\n{error}"));
    }
}

/// Fast local syntax check for common config and script formats when no LSP
/// server reports diagnostics. Returns `None` when valid or unsupported.
async fn syntax_check(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "json" => {
            let content = tokio::fs::read_to_string(path).await.ok()?;
            serde_json::from_str::<Value>(&content)
                .err()
                .map(|e| format!("JSON: {e}"))
        }
        "toml" => {
            let content = tokio::fs::read_to_string(path).await.ok()?;
            toml::from_str::<toml::Value>(&content)
                .err()
                .map(|e| format!("TOML: {e}"))
        }
        "py" => {
            run_syntax_cmd(
                "python3",
                &[
                    // Keeps an `ast.py` in the project from being imported.
                    "-I",
                    "-c",
                    "import ast, sys; ast.parse(open(sys.argv[1], encoding='utf-8').read(), filename=sys.argv[1])",
                    path.to_str()?,
                ],
            )
            .await
        }
        "sh" | "bash" => run_syntax_cmd("bash", &["-n", path.to_str()?]).await,
        _ => None,
    }
}

async fn run_syntax_cmd(program: &str, args: &[&str]) -> Option<String> {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let output = tokio::time::timeout(std::time::Duration::from_secs(2), cmd.output())
        .await
        .ok()?
        .ok()?;
    if output.status.success() {
        return None;
    }
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
    (!stderr.is_empty()).then_some(stderr)
}

struct ReadTool {
    protected: Arc<ProtectedPaths>,
    tracker: Arc<FileReadTracker>,
}

const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";

/// Read a file for `read`: supports plain UTF-8 text and Jupyter notebooks
/// (`.ipynb`). SQLite databases get an error that points to the shell.
/// Records the raw bytes in `tracker` so `write`/`edit` know the file was seen.
async fn read_rendered_file(
    protected: &ProtectedPaths,
    tracker: &FileReadTracker,
    path: &str,
    working_dir: Option<&PathBuf>,
) -> Result<String, String> {
    let resolved = absolute_path(path, working_dir);
    if protected.is_read_protected(&resolved) {
        return Err(format!("Cannot read protected file: {path}"));
    }
    let bytes = tokio::fs::read(&resolved)
        .await
        .map_err(|e| format!("Error reading {}: {e}", resolved.display()))?;
    tracker.record(&resolved, &bytes);
    if bytes.len() >= SQLITE_MAGIC.len() && &bytes[..SQLITE_MAGIC.len()] == SQLITE_MAGIC {
        return Err(format!(
            "Error reading {}: SQLite databases are not text. Use a shell command such as sqlite3.",
            resolved.display()
        ));
    }
    let text = String::from_utf8(bytes)
        .map_err(|e| format!("Error reading {}: {e}", resolved.display()))?;
    if resolved
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ipynb"))
        && let Some(rendered) = render_notebook(&text)
    {
        return Ok(rendered);
    }
    Ok(text)
}

fn render_notebook(raw: &str) -> Option<String> {
    let doc: Value = serde_json::from_str(raw).ok()?;
    let cells = doc.get("cells")?.as_array()?;
    let kernel = doc
        .pointer("/metadata/kernelspec/display_name")
        .or_else(|| doc.pointer("/metadata/kernelspec/name"))
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let mut out = format!(
        "[Jupyter notebook: {} cells, kernel: {kernel}]",
        cells.len()
    );
    for (idx, cell) in cells.iter().enumerate() {
        let cell_type = cell
            .get("cell_type")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        out.push_str(&format!("\n\n--- cell {} ({cell_type}) ---\n", idx + 1));
        if let Some(source) = cell.get("source") {
            match source {
                Value::String(s) => out.push_str(s.trim_end()),
                Value::Array(lines) => {
                    for line in lines.iter().filter_map(Value::as_str) {
                        out.push_str(line);
                    }
                    while out.ends_with('\n') {
                        out.pop();
                    }
                }
                _ => {}
            }
        }
        if let Some(outputs) = cell.get("outputs").and_then(Value::as_array)
            && !outputs.is_empty()
        {
            let mut rendered_out = Vec::new();
            for item in outputs.iter().take(5) {
                if let Some(text) = json_text_field(item.get("text")) {
                    rendered_out.push(text);
                } else if let Some(text) = json_text_field(item.pointer("/data/text/plain")) {
                    rendered_out.push(text);
                } else if let Some(ename) = item.get("ename").and_then(Value::as_str) {
                    let evalue = item.get("evalue").and_then(Value::as_str).unwrap_or("");
                    rendered_out.push(format!("{ename}: {evalue}"));
                }
            }
            if !rendered_out.is_empty() {
                let preview = truncate_preview(&rendered_out.join("\n"), 500);
                out.push_str(&format!("\n[output]\n{preview}"));
            }
        }
    }
    Some(out)
}

fn json_text_field(val: Option<&Value>) -> Option<String> {
    match val? {
        Value::String(s) => Some(s.trim_end().to_owned()),
        Value::Array(parts) => {
            let joined: String = parts.iter().filter_map(Value::as_str).collect();
            (!joined.is_empty()).then(|| joined.trim_end().to_owned())
        }
        _ => None,
    }
}

/// Most lines one `read` call returns, across all of its ranges.
const READ_MAX_LINES: usize = 10_000;
/// Most bytes one `read` call returns when nothing sets a lower limit.
const READ_MAX_BYTES: usize = 512 * 1024;
/// Bytes of a `read` result kept free for headers and notes.
const READ_NOTE_BYTES: usize = 4 * 1024;
/// Most entries in one `read` call's `ranges`.
const READ_MAX_RANGES: usize = 20;

/// Arguments for `read`. `file_path`, `offset` and `limit` are accepted
/// because models carry them over from other harnesses.
///
/// The range fields are spelled out rather than flattened so that serde's
/// unknown-field error lists them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadArgs {
    #[serde(alias = "file_path")]
    path: Option<String>,
    from_line: Option<usize>,
    to_line: Option<usize>,
    offset: Option<usize>,
    limit: Option<usize>,
    show_lines: Option<bool>,
    ranges: Option<Vec<RangeArgs>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RangeArgs {
    #[serde(alias = "file_path")]
    path: Option<String>,
    from_line: Option<usize>,
    to_line: Option<usize>,
    offset: Option<usize>,
    limit: Option<usize>,
}

impl RangeArgs {
    fn is_empty(&self) -> bool {
        self.from_line.is_none()
            && self.to_line.is_none()
            && self.offset.is_none()
            && self.limit.is_none()
    }

    /// The 1-indexed inclusive range, `None` for the whole file.
    fn lines(&self) -> Result<Option<(usize, Option<usize>)>, String> {
        if self.is_empty() {
            return Ok(None);
        }
        if (self.from_line.is_some() || self.to_line.is_some())
            && (self.offset.is_some() || self.limit.is_some())
        {
            return Err("Use either from_line/to_line or offset/limit, not both.".into());
        }
        if self.limit == Some(0) {
            return Err("limit must be at least 1.".into());
        }
        let from = match (self.from_line, self.offset) {
            (Some(from), _) => from,
            // offset is a start line; some harnesses count from 0.
            (None, Some(offset)) => offset.max(1),
            (None, None) => 1,
        };
        let to = self
            .to_line
            .or_else(|| self.limit.map(|limit| from.saturating_add(limit - 1)));
        Ok(Some((from, to)))
    }
}

/// One file or range for `read` to return.
struct ReadTarget {
    path: String,
    lines: Option<(usize, Option<usize>)>,
}

impl ReadArgs {
    fn targets(self) -> Result<Vec<ReadTarget>, String> {
        let span = RangeArgs {
            path: None,
            from_line: self.from_line,
            to_line: self.to_line,
            offset: self.offset,
            limit: self.limit,
        };
        let Some(ranges) = self.ranges else {
            let path = self.path.ok_or("read needs a path.")?;
            return Ok(vec![ReadTarget {
                path,
                lines: span.lines()?,
            }]);
        };
        if !span.is_empty() {
            return Err(
                "With ranges, put from_line/to_line (or offset/limit) inside each entry.".into(),
            );
        }
        if ranges.is_empty() {
            return Err("ranges is empty.".into());
        }
        if ranges.len() > READ_MAX_RANGES {
            return Err(format!(
                "read takes at most {READ_MAX_RANGES} ranges per call."
            ));
        }
        ranges
            .into_iter()
            .map(|range| {
                let lines = range.lines();
                let path = range
                    .path
                    .or_else(|| self.path.clone())
                    .ok_or("Each ranges entry needs a path when read has no path.")?;
                Ok(ReadTarget {
                    path,
                    lines: lines?,
                })
            })
            .collect()
    }
}

/// What one `read` call can still return.
#[derive(Clone, Copy)]
struct ReadBudget {
    lines: usize,
    bytes: usize,
}

/// Lines of `content` for `target`, as many as `budget` allows. Gives the
/// text and the number of lines in it. A first line that is over the budget
/// on its own is cut.
fn render_target(
    content: &str,
    target: &ReadTarget,
    show_lines: Option<bool>,
    budget: ReadBudget,
) -> Result<(String, usize), String> {
    let (from, to) = target.lines.unwrap_or((1, None));
    if content.is_empty() && target.lines.is_none() {
        return Ok((String::new(), 0));
    }
    let lines = select_lines(content, from, to)?;
    let numbered = show_lines.unwrap_or(target.lines.is_some());
    // Each line also costs its line break and, when shown, its number.
    let extra = if numbered { 10 } else { 1 };
    let mut bytes = 0;
    let fit = lines
        .iter()
        .take(budget.lines)
        .take_while(|line| {
            bytes += line.len() + extra;
            bytes <= budget.bytes
        })
        .count();
    if fit == 0 {
        let line = lines[0];
        let start = &line[..line.floor_char_boundary(budget.bytes)];
        let more = if lines.len() > 1 {
            format!(" Read from from_line {} to see more.", from + 1)
        } else {
            String::new()
        };
        return Ok((
            format!(
                "[Line {from} has {} bytes. Only the first {} are shown. Use `exec` with `fold` or `cut` to print the rest.{more}]\n\n{start}",
                line.len(),
                start.len()
            ),
            1,
        ));
    }
    let shown = &lines[..fit];
    let mut out = if numbered {
        number_lines(from, shown)
    } else if shown.len() == lines.len() && target.lines.is_none() {
        content.to_owned()
    } else {
        shown.join("\n")
    };
    if shown.len() < lines.len() {
        let next = from + shown.len();
        out = format!(
            "[Output limit reached after line {}. Read from from_line {next} to see more.]\n\n{out}",
            next - 1
        );
    }
    Ok((out, shown.len()))
}

fn target_header(target: &ReadTarget, shown: usize) -> String {
    match target.lines {
        Some((from, _)) if shown > 0 => {
            format!("==> {}:{from}-{} <==", target.path, from + shown - 1)
        }
        _ => format!("==> {} <==", target.path),
    }
}

#[async_trait]
impl Tool for ReadTool {
    fn concurrency(&self, args: &Value, working_dir: Option<&PathBuf>) -> ToolConcurrency {
        let ranges = args.get("ranges").and_then(Value::as_array);
        let keys: Vec<_> = std::iter::once(args)
            .chain(ranges.into_iter().flatten())
            .filter_map(path_arg)
            .map(|path| path_concurrency_key(path, working_dir))
            .collect();
        if keys.is_empty() {
            ToolConcurrency::Parallel
        } else {
            ToolConcurrency::ReadKeys(keys)
        }
    }

    fn name(&self) -> &str {
        "read"
    }

    fn description(&self) -> &str {
        "Read text files, Jupyter notebooks (.ipynb), line ranges, or multiple ranges in one call. Accepts ~ and absolute paths."
    }

    fn parameters(&self) -> Value {
        let range = json!({
            "from_line": {"type": "integer", "minimum": 1, "description": "1-indexed start line."},
            "to_line": {"type": "integer", "minimum": 1, "description": "1-indexed end line, inclusive."},
        });
        let mut entry = range.clone();
        entry["path"] =
            json!({"type": "string", "description": "File path (defaults to top-level path)."});
        let mut properties = range;
        properties["path"] = json!({"type": "string", "description": "File path."});
        properties["show_lines"] = json!({
            "type": "boolean",
            "description": "Prefix line numbers (default true for ranges, false for whole files)."
        });
        properties["ranges"] = json!({
            "type": "array",
            "maxItems": READ_MAX_RANGES,
            "description": "Multiple reads in one call (use instead of top-level from_line/to_line).",
            "items": {"type": "object", "additionalProperties": false, "properties": entry}
        });
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": properties,
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        let args: ReadArgs = ctx.parse_args(self.name())?;
        let show_lines = args.show_lines;
        let targets = match args.targets() {
            Ok(targets) => targets,
            Err(error) => return Ok(ToolResult::failure(ctx.tool_call_id, error)),
        };
        let mut budget = ReadBudget {
            lines: READ_MAX_LINES,
            bytes: ctx
                .max_output_bytes()
                .map_or(READ_MAX_BYTES, |limit| limit.min(READ_MAX_BYTES))
                .saturating_sub(READ_NOTE_BYTES),
        };
        let read = async |target: &ReadTarget, budget| {
            let content = read_rendered_file(
                &self.protected,
                &self.tracker,
                &target.path,
                ctx.working_dir,
            )
            .await?;
            render_target(&content, target, show_lines, budget)
        };
        if let [target] = targets.as_slice() {
            return Ok(match read(target, budget).await {
                Ok((out, _)) => ToolResult::success(ctx.tool_call_id, out),
                Err(error) => ToolResult::failure(ctx.tool_call_id, error),
            });
        }
        let mut sections = Vec::with_capacity(targets.len());
        let mut failures = 0;
        for target in &targets {
            if budget.lines == 0 || budget.bytes == 0 {
                sections.push(format!(
                    "{}\n[Skipped: output limit reached. Read it in another call.]",
                    target_header(target, 0)
                ));
                continue;
            }
            sections.push(match read(target, budget).await {
                Ok((out, shown)) => {
                    budget.lines -= shown;
                    budget.bytes = budget.bytes.saturating_sub(out.len());
                    format!("{}\n{out}", target_header(target, shown))
                }
                Err(error) => {
                    failures += 1;
                    format!("{}\nError: {error}", target_header(target, 0))
                }
            });
        }
        let output = sections.join("\n\n");
        Ok(if failures == targets.len() {
            ToolResult::failure(ctx.tool_call_id, output)
        } else {
            ToolResult::success(ctx.tool_call_id, output)
        })
    }

    fn humanize(&self, args: &Value) -> String {
        if let Some(ranges) = args.get("ranges").and_then(Value::as_array) {
            return format!("Reading {} ranges", ranges.len());
        }
        let path = path_arg(args).unwrap_or("?");
        let from = args.get("from_line").or_else(|| args.get("offset"));
        match (
            from.and_then(Value::as_u64),
            args.get("to_line").and_then(Value::as_u64),
        ) {
            (Some(from), Some(to)) => format!("Reading {path}:{from}-{to}"),
            (Some(from), None) => format!("Reading {path} from line {from}"),
            (None, Some(to)) => format!("Reading {path}:1-{to}"),
            (None, None) => format!("Reading {path}"),
        }
    }

    fn max_output_bytes(&self) -> usize {
        READ_MAX_BYTES
    }

    fn max_output_lines(&self) -> usize {
        // Headers and notes on top of READ_MAX_LINES lines of file content.
        READ_MAX_LINES + 4 * READ_MAX_RANGES
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WriteArgs {
    #[serde(alias = "file_path")]
    path: String,
    content: String,
}

struct WriteTool {
    tool: FileWriteTool,
    lsp: Option<Arc<LspManager>>,
    tracker: Arc<FileReadTracker>,
}

#[async_trait]
impl Tool for WriteTool {
    fn concurrency(&self, args: &Value, working_dir: Option<&PathBuf>) -> ToolConcurrency {
        write_concurrency(args, working_dir)
    }

    fn name(&self) -> &str {
        "write"
    }

    fn description(&self) -> &str {
        "Create or replace a whole file. Creates parent directories, blocks blind overwrite of unread/changed existing files, verifies bytes on disk, and auto-checks JSON/TOML/Python/shell syntax. Use edit for targeted changes."
    }

    fn parameters(&self) -> Value {
        let mut schema = self.tool.parameters();
        if let Some(properties) = schema["properties"].as_object_mut() {
            properties.remove("from_line");
            properties.remove("to_line");
        }
        schema
    }

    async fn execute(&self, mut ctx: ToolContext<'_>) -> Result<ToolResult> {
        if ctx.args.get("from_line").is_some() || ctx.args.get("to_line").is_some() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "write replaces a whole file. Use edit for targeted changes.",
            ));
        }
        let args: WriteArgs = ctx.parse_args(self.name())?;
        let path = absolute_path(&args.path, ctx.working_dir);
        if self.tool.protected.is_write_protected(&path) {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Error: Cannot modify write-protected file: {}", args.path),
            ));
        }
        if let Err(msg) = self
            .tracker
            .check_before_mutate(&path, &args.path, true)
            .await
        {
            return Ok(ToolResult::failure(ctx.tool_call_id, msg));
        }
        let prior_error = if path.is_file() {
            syntax_check(&path).await
        } else {
            None
        };
        let content_lines = args.content.lines().count();
        let content_bytes = args.content.len();
        ctx.args = json!({"path": args.path, "content": args.content});
        let cwd = ctx.working_dir.cloned();
        let cancel = ctx.cancel_token().clone();
        let conversation = ctx.conversation();
        let mut result = self.tool.execute(ctx).await?;
        if result.is_success() {
            if let Ok(written_bytes) = tokio::fs::read(&path).await {
                self.tracker.record(&path, &written_bytes);
                result.append_text(&format!(
                    " (verified: {content_lines} lines, {} bytes)",
                    written_bytes.len()
                ));
            } else {
                result.append_text(&format!(
                    " (verified: {content_lines} lines, {content_bytes} bytes)"
                ));
            }
        }
        append_diagnostics(
            &mut result,
            self.lsp.as_deref(),
            &path,
            cwd.as_deref(),
            &cancel,
            prior_error.as_deref(),
            conversation,
        )
        .await;
        Ok(result)
    }

    fn humanize(&self, args: &Value) -> String {
        self.tool.humanize(args)
    }
}

/// Arguments for `edit`: one replacement, or several in `edits`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EditArgs {
    #[serde(alias = "file_path")]
    path: String,
    old_string: Option<String>,
    new_string: Option<String>,
    replace_all: Option<bool>,
    edits: Option<Vec<TextEdit>>,
}

impl EditArgs {
    fn edits(&self) -> Result<Vec<TextEdit>, String> {
        match (&self.edits, &self.old_string, &self.new_string) {
            (Some(_), Some(_), _) | (Some(_), _, Some(_)) => {
                Err("Use either old_string/new_string or edits, not both.".into())
            }
            (Some(_), None, None) if self.replace_all.is_some() => {
                Err("With edits, set replace_all inside each entry.".into())
            }
            (Some(edits), None, None) if edits.is_empty() => Err("edits is empty.".into()),
            (Some(edits), None, None) => Ok(edits.clone()),
            (None, Some(old), Some(new)) => Ok(vec![TextEdit {
                old_string: old.clone(),
                new_string: new.clone(),
                replace_all: self.replace_all.unwrap_or(false),
            }]),
            (None, None, _) => Err("edit needs old_string and new_string, or edits.".into()),
            (None, Some(_), None) => Err("edit needs new_string.".into()),
        }
    }
}

struct EditTool {
    tool: StrReplaceTool,
    lsp: Option<Arc<LspManager>>,
    tracker: Arc<FileReadTracker>,
}

#[async_trait]
impl Tool for EditTool {
    fn concurrency(&self, args: &Value, working_dir: Option<&PathBuf>) -> ToolConcurrency {
        write_concurrency(args, working_dir)
    }

    fn name(&self) -> &str {
        "edit"
    }

    fn description(&self) -> &str {
        "Replace text in one file (exact match with whitespace/indentation/punctuation fallback; auto-checks JSON/TOML/Python/shell syntax)."
    }

    fn parameters(&self) -> Value {
        let replacement = json!({
            "old_string": {"type": "string", "minLength": 1, "description": "Text to replace (must be unique unless replace_all)."},
            "new_string": {"type": "string", "description": "Replacement text."},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence (default false)."},
        });
        let mut properties = replacement.clone();
        properties["path"] = json!({"type": "string", "description": "File path."});
        properties["edits"] = json!({
            "type": "array",
            "minItems": 1,
            "description": "Multiple atomic replacements in order (use instead of old_string/new_string).",
            "items": {
                "type": "object",
                "additionalProperties": false,
                "properties": replacement,
                "required": ["old_string", "new_string"]
            }
        });
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": properties,
            "required": ["path"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        let args: EditArgs = ctx.parse_args(self.name())?;
        let edits = match args.edits() {
            Ok(edits) => edits,
            Err(error) => return Ok(ToolResult::failure(ctx.tool_call_id, error)),
        };
        let path = expand_tilde(&args.path).into_owned();
        let abs_path = absolute_path(&path, ctx.working_dir);
        if !self.tool.protected.is_write_protected(&abs_path)
            && let Err(msg) = self
                .tracker
                .check_before_mutate(&abs_path, &args.path, false)
                .await
        {
            return Ok(ToolResult::failure(ctx.tool_call_id, msg));
        }
        let prior_error = syntax_check(&abs_path).await;
        let conversation = ctx.conversation();
        let mut result = self
            .tool
            .edit_file(ctx.tool_call_id, &path, ctx.working_dir, &edits)
            .await;
        if result.is_success()
            && let Ok(updated_bytes) = tokio::fs::read(&abs_path).await
        {
            self.tracker.record(&abs_path, &updated_bytes);
        }
        append_diagnostics(
            &mut result,
            self.lsp.as_deref(),
            &abs_path,
            ctx.working_dir.map(PathBuf::as_path),
            ctx.cancel_token(),
            prior_error.as_deref(),
            conversation,
        )
        .await;
        Ok(result)
    }

    fn humanize(&self, args: &Value) -> String {
        let path = path_arg(args).unwrap_or("?");
        format!("Editing {path}")
    }
}

/// Changed lines shown for a rename.
const RENAME_PREVIEW_LINES: usize = 60;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RenameArgs {
    file: String,
    symbol: String,
    line: Option<usize>,
    new_name: String,
    plan: Option<String>,
}

struct RenameTool {
    lsp: Arc<LspManager>,
    protected: Arc<ProtectedPaths>,
    tracker: Arc<FileReadTracker>,
}

/// Names a plan by the files and text it changes, so that only the previewed
/// changes are applied.
fn plan_id(plan: &RenamePlan) -> String {
    let mut bytes = Vec::new();
    for file in &plan.files {
        for part in [
            file.path.as_os_str().as_encoded_bytes(),
            file.before.as_bytes(),
            file.after.as_bytes(),
        ] {
            bytes.extend_from_slice(&part.len().to_le_bytes());
            bytes.extend_from_slice(part);
        }
    }
    format!("{:016x}", FileStamp::from_bytes(&bytes).hash)
}

fn render_plan(plan: &RenamePlan, cwd: Option<&Path>) -> String {
    let total: usize = plan.files.iter().map(|file| file.changes.len()).sum();
    let mut output = format!(
        "Rename preview: {total} changed lines in {} files. Nothing is written.",
        plan.files.len()
    );
    let mut shown = 0;
    for file in &plan.files {
        let path = cwd
            .and_then(|cwd| file.path.strip_prefix(cwd).ok())
            .unwrap_or(&file.path);
        output.push_str(&format!("\n{} ({})", path.display(), file.changes.len()));
        for change in file.changes.iter().take(RENAME_PREVIEW_LINES - shown) {
            output.push_str(&format!(
                "\n  {}: - {}\n  {}: + {}",
                change.line,
                truncate_preview(change.before.trim(), 160),
                change.line,
                truncate_preview(change.after.trim(), 160),
            ));
            shown += 1;
        }
    }
    if total > shown {
        output.push_str(&format!("\n... {} changed lines not shown", total - shown));
    }
    output.push_str(&format!(
        "\nTo apply, call `rename` again with plan \"{}\".",
        plan_id(plan)
    ));
    output
}

impl RenameTool {
    /// Write a plan. Every file is checked before the first one is written.
    async fn apply(&self, plan: &RenamePlan) -> Result<String, String> {
        let mut fresh = Vec::new();
        for file in &plan.files {
            let current = tokio::fs::read(&file.path)
                .await
                .map_err(|error| format!("Cannot read {}: {error}", file.path.display()))?;
            if current != file.before.as_bytes() {
                return Err(format!(
                    "{} changed after planning. Nothing was written.",
                    file.path.display()
                ));
            }
            fresh.push(self.tracker.verify(&file.path, &current) == TrackedState::Fresh);
        }
        for (written, (file, fresh)) in plan.files.iter().zip(fresh).enumerate() {
            tokio::fs::write(&file.path, &file.after)
                .await
                .map_err(|error| {
                    format!(
                        "Rename is incomplete: {written} of {} files written, then {} failed: {error}",
                        plan.files.len(),
                        file.path.display()
                    )
                })?;
            // A file the model had read stays editable. Others stay unread.
            if fresh {
                self.tracker.record(&file.path, file.after.as_bytes());
            }
        }
        if let Err(error) = self.lsp.refresh_documents().await {
            tracing::warn!(%error, "language server not told about renamed files");
        }
        Ok(format!(
            "Renamed in {} files. Run the project's check to verify.",
            plan.files.len()
        ))
    }
}

#[async_trait]
impl Tool for RenameTool {
    /// Its targets are unknown until it runs, so it runs alone.
    fn concurrency(&self, _args: &Value, _working_dir: Option<&PathBuf>) -> ToolConcurrency {
        ToolConcurrency::Serial
    }

    fn name(&self) -> &str {
        "rename"
    }

    fn description(&self) -> &str {
        "Rename a symbol across the workspace through the language server, including imports and \
         other uses text search would miss or wrongly change. The first call previews and writes \
         nothing. Call again with the same arguments and the returned `plan` to apply it."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "file": {"type": "string", "description": "File where the symbol appears."},
                "symbol": {"type": "string", "description": "Current name, as written there."},
                "line": {"type": "integer", "description": "1-based line of the occurrence. Default: the first one."},
                "new_name": {"type": "string", "description": "New name."},
                "plan": {"type": "string", "description": "Plan ID from the preview. Applies it."}
            },
            "required": ["file", "symbol", "new_name"]
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        Some(180)
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        let args: RenameArgs = ctx.parse_args(self.name())?;
        let cwd = ctx.working_dir.map(PathBuf::as_path);
        let path = absolute_path(&args.file, ctx.working_dir);
        let request = RenameRequest {
            file: &path,
            symbol: &args.symbol,
            line: args.line,
            new_name: &args.new_name,
        };
        let plan = match self
            .lsp
            .plan_rename(request, cwd, &self.protected, ctx.cancel_token())
            .await
        {
            Ok(plan) => plan,
            Err(error) => return Ok(ToolResult::failure(ctx.tool_call_id, format!("{error:#}"))),
        };
        let Some(wanted) = args.plan else {
            return Ok(ToolResult::success(
                ctx.tool_call_id,
                render_plan(&plan, cwd),
            ));
        };
        if wanted != plan_id(&plan) {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!(
                    "The preview is out of date. Nothing was written.\n{}",
                    render_plan(&plan, cwd)
                ),
            ));
        }
        Ok(match self.apply(&plan).await {
            Ok(output) => ToolResult::success(ctx.tool_call_id, output),
            Err(error) => ToolResult::failure(ctx.tool_call_id, error),
        })
    }

    fn humanize(&self, args: &Value) -> String {
        let name = |key| args.get(key).and_then(Value::as_str).unwrap_or("?");
        let verb = if args.get("plan").is_some_and(Value::is_string) {
            "Renaming"
        } else {
            "Previewing rename of"
        };
        format!("{verb} {} to {}", name("symbol"), name("new_name"))
    }
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum FindMode {
    #[default]
    Files,
    Content,
    Dir,
}

impl FindMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Files => "files",
            Self::Content => "content",
            Self::Dir => "dir",
        }
    }
}

/// Paths `find` lists by default in files and dir modes.
const FIND_DEFAULT_PATHS: usize = 100;
/// Matching lines `find` returns by default in content mode.
const FIND_DEFAULT_MATCHES: usize = 1000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FindArgs {
    #[serde(default)]
    mode: FindMode,
    pattern: Option<String>,
    path: Option<String>,
    max_results: Option<usize>,
    insensitive: Option<bool>,
    whole_word: Option<bool>,
    context: Option<usize>,
    before: Option<usize>,
    after: Option<usize>,
    include: Option<String>,
    output: Option<FindOutput>,
    include_ignored: Option<bool>,
    max_depth: Option<usize>,
}

/// Content mode output, parsed here so a bad value is reported by `find`.
#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum FindOutput {
    Matches,
    Files,
    Count,
}

impl FindArgs {
    /// Names of the given arguments that `mode` does not use.
    fn unused(&self) -> Vec<&'static str> {
        let content_only = [
            ("insensitive", self.insensitive.is_some()),
            ("whole_word", self.whole_word.is_some()),
            ("context", self.context.is_some()),
            ("before", self.before.is_some()),
            ("after", self.after.is_some()),
            ("include", self.include.is_some()),
            ("output", self.output.is_some()),
        ];
        let mut unused: Vec<&'static str> = Vec::new();
        if self.mode != FindMode::Content {
            unused.extend(content_only.iter().filter(|(_, set)| *set).map(|(n, _)| *n));
        }
        if self.mode != FindMode::Dir && self.max_depth.is_some() {
            unused.push("max_depth");
        }
        if self.mode == FindMode::Files && self.include_ignored.is_some() {
            unused.push("include_ignored");
        }
        if self.mode == FindMode::Dir && self.pattern.is_some() {
            unused.push("pattern");
        }
        unused
    }
}

struct FindTool {
    files: GlobTool,
    contents: GrepTool,
}

#[async_trait]
impl Tool for FindTool {
    fn name(&self) -> &str {
        "find"
    }

    fn description(&self) -> &str {
        "Find files by glob (mode=files), search contents by regex (mode=content), or list a dir (mode=dir)."
    }

    fn parameters(&self) -> Value {
        let mut schema = self.contents.parameters();
        let properties = &mut schema["properties"];
        properties["mode"] = json!({
            "type": "string", "enum": ["files", "content", "dir"], "default": "files",
            "description": "files (glob), content (regex), or dir (ls)."
        });
        properties["pattern"]["description"] = json!("Glob (files) or regex (content).");
        properties["path"]["description"] = json!("Dir, file, or glob. Defaults to cwd.");
        properties["max_results"]["description"] = json!(format!(
            "Result limit (default {FIND_DEFAULT_PATHS} files/dir, {FIND_DEFAULT_MATCHES} content)."
        ));
        properties["include_ignored"]["description"] =
            json!("Include hidden/gitignored files (content/dir, default false).");
        properties["max_depth"] = json!({
            "type": "integer", "minimum": 1,
            "description": "Dir depth (dir mode, default 1)."
        });
        properties["insensitive"]["description"] = json!("Case-insensitive (content).");
        properties["whole_word"]["description"] = json!("Whole words only (content).");
        properties["context"]["description"] = json!("Lines before/after match (content).");
        properties["before"]["description"] = json!("Lines before match (content).");
        properties["after"]["description"] = json!("Lines after match (content).");
        properties["include"]["description"] = json!("Comma-separated file globs (content).");
        properties["output"]["description"] =
            json!("matches (default), files, or count (content).");
        schema["required"] = json!([]);
        schema
    }

    async fn execute(&self, mut ctx: ToolContext<'_>) -> Result<ToolResult> {
        let args: FindArgs = ctx.parse_args(self.name())?;
        let unused = args.unused();
        if !unused.is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!(
                    "find mode={} does not use {}.",
                    args.mode.as_str(),
                    unused.join(", ")
                ),
            ));
        }
        let path = expand_tilde(args.path.as_deref().unwrap_or(".")).into_owned();
        let pattern = match (args.mode, args.pattern) {
            (FindMode::Dir, _) => String::new(),
            (_, Some(pattern)) => pattern,
            (mode, None) => {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("find mode={} needs a pattern.", mode.as_str()),
                ));
            }
        };
        match args.mode {
            FindMode::Files => {
                let pattern = Path::new(&path).join(&pattern);
                ctx.args = json!({
                    "pattern": pattern.to_string_lossy(),
                    "max_results": args.max_results.unwrap_or(FIND_DEFAULT_PATHS),
                });
                self.files.execute(ctx).await
            }
            FindMode::Content => {
                let mut grep = json!({
                    "pattern": pattern,
                    "path": path,
                    "max_results": args.max_results.unwrap_or(FIND_DEFAULT_MATCHES),
                });
                for (name, value) in [
                    ("insensitive", json!(args.insensitive)),
                    ("whole_word", json!(args.whole_word)),
                    ("context", json!(args.context)),
                    ("before", json!(args.before)),
                    ("after", json!(args.after)),
                    ("include", json!(args.include)),
                    ("output", json!(args.output)),
                    ("include_ignored", json!(args.include_ignored)),
                ] {
                    if !value.is_null() {
                        grep[name] = value;
                    }
                }
                ctx.args = grep;
                self.contents.execute(ctx).await
            }
            FindMode::Dir => {
                let dir = absolute_path(&path, ctx.working_dir);
                let depth = args.max_depth.unwrap_or(1);
                let include_ignored = args.include_ignored.unwrap_or(false);
                let limit = args.max_results.unwrap_or(FIND_DEFAULT_PATHS).max(1);
                let listing = tokio::task::spawn_blocking(move || {
                    list_dir(&dir, depth, include_ignored, limit)
                })
                .await?;
                Ok(match listing {
                    Ok(listing) => ToolResult::success(ctx.tool_call_id, format_listing(&listing)),
                    Err(error) => ToolResult::failure(ctx.tool_call_id, error),
                })
            }
        }
    }

    fn humanize(&self, args: &Value) -> String {
        if args.get("mode").and_then(Value::as_str) == Some("dir") {
            let path = args.get("path").and_then(Value::as_str).unwrap_or(".");
            return format!("Listing {path}");
        }
        self.contents.humanize(args)
    }
}

fn format_listing(listing: &DirListing) -> String {
    if listing.entries.is_empty() {
        return "No entries (hidden and gitignored entries are skipped unless include_ignored)."
            .into();
    }
    let mut out = listing.entries.join("\n");
    if listing.incomplete {
        out.push_str(&format!(
            "\n\n[Showing {} of more than {} entries. List a subdirectory or lower max_depth.]",
            listing.entries.len(),
            listing.total
        ));
    } else if listing.total > listing.entries.len() {
        out.push_str(&format!(
            "\n\n[Showing {} of {} entries. Pass a larger max_results to see more.]",
            listing.entries.len(),
            listing.total
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    use flashmind_tools::ToolBuilder;
    use flashmind_types::ToolCall;
    use tempfile::{TempDir, tempdir};
    use tokio_util::sync::CancellationToken;

    struct Fixture {
        dir: TempDir,
        registry: ToolRegistry,
    }

    impl Fixture {
        fn new() -> Self {
            let dir = tempdir().unwrap();
            let protected = Arc::new(ProtectedPaths::new(dir.path()));
            let mut registry = ToolBuilder::new().attach(None, &protected).build();
            register_file_tools(&mut registry, &protected, None);
            Self { dir, registry }
        }

        async fn run(&self, name: &str, args: Value) -> ToolResult {
            let call = ToolCall {
                id: "test".into(),
                name: name.into(),
                arguments: args,
            };
            let cwd: PathBuf = self.dir.path().to_path_buf();
            self.registry
                .execute(&call, Some(&cwd), &CancellationToken::new())
                .await
        }
    }

    #[tokio::test]
    async fn writes_and_edits_return_language_diagnostics() {
        use flashmind_tools::lsp::LanguageServerConfig;
        use std::collections::BTreeMap;
        use std::process::Command;

        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|output| output.status.success())
        {
            return;
        }
        let mut fixture = Fixture::new();
        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("flashmind-tools/tests/fixtures/lsp_server.py");
        let lsp = Arc::new(LspManager::with_servers(BTreeMap::from([(
            "python".into(),
            LanguageServerConfig {
                command: vec![
                    "python3".into(),
                    "-u".into(),
                    script.to_string_lossy().into_owned(),
                ],
                extensions: vec!["py".into()],
                root_markers: vec!["pyproject.toml".into()],
                initialization: Value::Null,
                disabled: false,
            },
        )])));
        fs::write(fixture.dir.path().join("pyproject.toml"), "").unwrap();
        let protected = Arc::new(ProtectedPaths::new(fixture.dir.path()));
        register_file_tools(&mut fixture.registry, &protected, Some(lsp));
        let written = fixture
            .run("write", json!({"path":"app.py", "content":"broken = 1"}))
            .await;
        assert!(written.is_success());
        assert!(
            written
                .output()
                .contains("error: type error in python version 1"),
            "{}",
            written.output()
        );
        let edited = fixture
            .run(
                "edit",
                json!({"path":"app.py", "old_string":"broken", "new_string":"fixed"}),
            )
            .await;
        assert!(edited.is_success());
        assert!(
            edited
                .output()
                .contains("No diagnostics reported. 1 earlier cleared."),
            "{}",
            edited.output()
        );
        assert_eq!(
            fs::read_to_string(fixture.dir.path().join("app.py")).unwrap(),
            "fixed = 1"
        );

        // A diagnostic that stays is counted, not repeated.
        let two_errors = "#error first\n#error second\n";
        let edited = fixture
            .run(
                "write",
                json!({"path":"app.py", "content":"#error first\n"}),
            )
            .await;
        assert!(
            edited.output().contains("error: first"),
            "{}",
            edited.output()
        );
        let edited = fixture
            .run("write", json!({"path":"app.py", "content":two_errors}))
            .await;
        assert!(
            edited.output().contains("error: second"),
            "{}",
            edited.output()
        );
        assert!(
            !edited.output().contains("error: first"),
            "{}",
            edited.output()
        );
        assert!(
            edited.output().contains("1 unchanged"),
            "{}",
            edited.output()
        );
        // A new conversation has not seen them.
        fixture.registry.start_session();
        let edited = fixture
            .run(
                "write",
                json!({"path":"app.py", "content":format!("\n{two_errors}")}),
            )
            .await;
        assert!(
            edited.output().contains("error: first"),
            "{}",
            edited.output()
        );
        let edited = fixture
            .run("write", json!({"path":"app.py", "content":"ok = 1"}))
            .await;
        assert!(
            edited.output().contains("2 earlier cleared"),
            "{}",
            edited.output()
        );
    }

    #[tokio::test]
    async fn rename_previews_then_writes_only_the_previewed_text() {
        use flashmind_tools::lsp::LanguageServerConfig;
        use std::collections::BTreeMap;

        if !std::process::Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|output| output.status.success())
        {
            return;
        }
        let mut fixture = Fixture::new();
        let script = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("flashmind-tools/tests/fixtures/lsp_server.py");
        let lsp = Arc::new(LspManager::with_servers(BTreeMap::from([(
            "python".into(),
            LanguageServerConfig {
                command: vec![
                    "python3".into(),
                    "-u".into(),
                    script.to_string_lossy().into_owned(),
                ],
                extensions: vec!["py".into()],
                root_markers: vec!["pyproject.toml".into()],
                initialization: Value::Null,
                disabled: false,
            },
        )])));
        let root = fixture.dir.path().to_path_buf();
        fs::write(root.join("pyproject.toml"), "").unwrap();
        fs::write(root.join("a.py"), "def total(): pass\n").unwrap();
        fs::write(root.join("b.py"), "from a import total\ntotal()\n").unwrap();
        let protected = Arc::new(ProtectedPaths::new(&root));
        register_file_tools(&mut fixture.registry, &protected, Some(lsp));
        fixture.run("read", json!({"path":"a.py"})).await;

        let args = json!({"file":"a.py", "symbol":"total", "new_name":"sum_all"});
        let preview = fixture.run("rename", args.clone()).await;
        assert!(preview.is_success(), "{}", preview.output());
        assert!(preview.output().contains("3 changed lines in 2 files"));
        assert!(
            fs::read_to_string(root.join("a.py"))
                .unwrap()
                .contains("total")
        );
        let plan = preview.output().split('"').nth(1).unwrap().to_owned();

        fs::write(root.join("b.py"), "from a import total\n\ntotal()\n").unwrap();
        let mut apply = args.clone();
        apply["plan"] = json!(plan);
        let stale = fixture.run("rename", apply).await;
        assert!(!stale.is_success());
        assert!(
            fs::read_to_string(root.join("a.py"))
                .unwrap()
                .contains("total")
        );

        let mut apply = args;
        apply["plan"] = json!(stale.output().split('"').nth(1).unwrap());
        let applied = fixture.run("rename", apply).await;
        assert!(applied.is_success(), "{}", applied.output());
        assert_eq!(
            fs::read_to_string(root.join("b.py")).unwrap(),
            "from a import sum_all\n\nsum_all()\n"
        );
        // The server is told the new text, so the next rename finds it.
        let args = json!({"file":"a.py", "symbol":"sum_all", "new_name":"add_up"});
        let preview = fixture.run("rename", args.clone()).await;
        assert!(
            preview.output().contains("3 changed lines in 2 files"),
            "{}",
            preview.output()
        );
        let mut apply = args;
        apply["plan"] = json!(preview.output().split('"').nth(1).unwrap());
        assert!(fixture.run("rename", apply).await.is_success());
        assert!(
            fs::read_to_string(root.join("b.py"))
                .unwrap()
                .contains("add_up()")
        );

        // The file read before the rename can still be edited.
        let edited = fixture
            .run(
                "edit",
                json!({"path":"a.py", "old_string":"pass", "new_string":"return"}),
            )
            .await;
        assert!(edited.is_success(), "{}", edited.output());
    }

    #[test]
    fn exposes_consolidated_file_tools() {
        let fixture = Fixture::new();
        let names: Vec<_> = fixture
            .registry
            .definitions()
            .into_iter()
            .map(|d| d.name)
            .collect();
        assert_eq!(names, ["attach", "edit", "find", "read", "write"]);
        for alias in [
            "file_read",
            "file_write",
            "read_lines",
            "str_replace",
            "image_read",
        ] {
            assert!(fixture.registry.contains(alias));
            assert!(!names.iter().any(|name| name == alias));
        }
        let write_schema = fixture.registry.get("write").unwrap().parameters();
        assert!(write_schema["properties"].get("from_line").is_none());
        assert!(write_schema["properties"].get("to_line").is_none());
        for name in ["read", "find", "write", "edit"] {
            assert!(fixture.registry.get(name).unwrap().concurrent());
        }
        assert!(matches!(
            fixture
                .registry
                .get("write")
                .unwrap()
                .concurrency(&json!({"path": "a.txt", "content": "x"}), None),
            ToolConcurrency::WriteKeys(_)
        ));
        assert!(matches!(
            fixture
                .registry
                .get("edit")
                .unwrap()
                .concurrency(&json!({"path": "a.txt"}), None),
            ToolConcurrency::WriteKeys(_)
        ));
    }

    #[tokio::test]
    async fn reads_full_files_and_optional_ranges() {
        let fixture = Fixture::new();
        fs::write(fixture.dir.path().join("sample.txt"), "one\ntwo\nthree\n").unwrap();
        fs::write(fixture.dir.path().join("empty.txt"), "").unwrap();
        let full = fixture.run("read", json!({"path": "sample.txt"})).await;
        assert!(full.is_success(), "{}", full.output());
        assert_eq!(full.output(), "one\ntwo\nthree\n");
        let range = fixture
            .run(
                "read",
                json!({"path": "sample.txt", "from_line": 2, "to_line": 2}),
            )
            .await;
        assert!(range.is_success());
        assert!(range.output().contains("2 | two"));
        assert!(!range.output().contains("one"));
        let tail = fixture
            .run("read", json!({"path": "sample.txt", "from_line": 3}))
            .await;
        assert!(tail.is_success());
        assert!(tail.output().contains("three"));
        let head = fixture
            .run("read", json!({"path": "sample.txt", "to_line": 1}))
            .await;
        assert!(head.is_success());
        assert!(head.output().contains("one"));
        let invalid = fixture
            .run("read", json!({"path": "sample.txt", "from_line": 0}))
            .await;
        assert!(!invalid.is_success());
        let empty = fixture.run("read", json!({"path": "empty.txt"})).await;
        assert!(empty.is_success());
        assert!(empty.output().is_empty());
    }

    #[tokio::test]
    async fn ranged_reads_accept_show_lines() {
        let fixture = Fixture::new();
        fs::write(fixture.dir.path().join("sample.txt"), "one\ntwo\nthree\n").unwrap();
        let numbered = fixture
            .run(
                "read",
                json!({"path": "sample.txt", "from_line": 2, "to_line": 3, "show_lines": true}),
            )
            .await;
        assert!(numbered.is_success(), "{}", numbered.output());
        assert_eq!(numbered.output(), "     2 | two\n     3 | three");
        let plain = fixture
            .run(
                "read",
                json!({"path": "sample.txt", "from_line": 2, "to_line": 3, "show_lines": false}),
            )
            .await;
        assert_eq!(plain.output(), "two\nthree");
        let whole = fixture
            .run("read", json!({"path": "sample.txt", "show_lines": true}))
            .await;
        assert_eq!(whole.output(), "     1 | one\n     2 | two\n     3 | three");
    }

    #[tokio::test]
    async fn read_accepts_every_advertised_argument() {
        let fixture = Fixture::new();
        fs::write(fixture.dir.path().join("sample.txt"), "one\ntwo\nthree\n").unwrap();
        let schema = fixture.registry.get("read").unwrap().parameters();
        let mut args = json!({});
        for name in schema["properties"].as_object().unwrap().keys() {
            if name != "ranges" {
                args[name] = match name.as_str() {
                    "path" => json!("sample.txt"),
                    "show_lines" => json!(true),
                    _ => json!(1),
                };
            }
        }
        let result = fixture.run("read", args).await;
        assert!(result.is_success(), "{}", result.output());
        let mut entry = json!({});
        for name in schema["properties"]["ranges"]["items"]["properties"]
            .as_object()
            .unwrap()
            .keys()
        {
            entry[name] = if name == "path" {
                json!("sample.txt")
            } else {
                json!(1)
            };
        }
        let result = fixture
            .run("read", json!({"ranges": [entry], "show_lines": true}))
            .await;
        assert!(result.is_success(), "{}", result.output());
    }

    #[tokio::test]
    async fn read_accepts_other_harness_argument_names() {
        let fixture = Fixture::new();
        fs::write(
            fixture.dir.path().join("sample.txt"),
            "one\ntwo\nthree\nfour\n",
        )
        .unwrap();
        let window = fixture
            .run(
                "read",
                json!({"file_path": "sample.txt", "offset": 2, "limit": 2}),
            )
            .await;
        assert!(window.is_success(), "{}", window.output());
        assert_eq!(window.output(), "     2 | two\n     3 | three");
        let head = fixture
            .run("read", json!({"path": "sample.txt", "limit": 1}))
            .await;
        assert_eq!(head.output(), "     1 | one");
        let tail = fixture
            .run("read", json!({"path": "sample.txt", "offset": 4}))
            .await;
        assert_eq!(tail.output(), "     4 | four");
        let mixed = fixture
            .run(
                "read",
                json!({"path": "sample.txt", "from_line": 1, "limit": 2}),
            )
            .await;
        assert!(!mixed.is_success());
    }

    #[tokio::test]
    async fn read_errors_name_the_read_tool() {
        let fixture = Fixture::new();
        fs::write(fixture.dir.path().join("sample.txt"), "one\n").unwrap();
        for args in [
            json!({"path": "sample.txt", "head": 3}),
            json!({"path": "sample.txt", "from_line": 1, "to_line": 2, "head": 3}),
        ] {
            let result = fixture.run("read", args).await;
            assert!(!result.is_success());
            assert!(result.output().contains("'read'"), "{}", result.output());
            assert!(result.output().contains("from_line"), "{}", result.output());
            assert!(
                !result.output().contains("read_lines"),
                "{}",
                result.output()
            );
            assert!(
                !result.output().contains("file_read"),
                "{}",
                result.output()
            );
        }
        let missing = fixture.run("read", json!({"path": "missing.txt"})).await;
        assert!(!missing.is_success());
        assert!(
            missing.output().contains("missing.txt"),
            "{}",
            missing.output()
        );
    }

    #[tokio::test]
    async fn reads_several_ranges_and_files_in_one_call() {
        let fixture = Fixture::new();
        let numbers: String = (1..=30).map(|i| format!("line {i}\n")).collect();
        fs::write(fixture.dir.path().join("a.txt"), &numbers).unwrap();
        fs::write(fixture.dir.path().join("b.txt"), "beta\n").unwrap();
        let result = fixture
            .run(
                "read",
                json!({"path": "a.txt", "ranges": [
                    {"from_line": 2, "to_line": 3},
                    {"from_line": 29, "to_line": 99},
                    {"path": "b.txt"},
                    {"path": "missing.txt"},
                ]}),
            )
            .await;
        assert!(result.is_success(), "{}", result.output());
        let output = result.output();
        assert!(output.contains("==> a.txt:2-3 <==\n     2 | line 2\n     3 | line 3"));
        assert!(output.contains("==> a.txt:29-30 <==\n    29 | line 29\n    30 | line 30"));
        assert!(output.contains("==> b.txt <==\nbeta\n"));
        assert!(output.contains("==> missing.txt <==\nError: "));
        assert!(!output.contains("line 4\n"));

        let all_missing = fixture
            .run(
                "read",
                json!({"ranges": [{"path": "x.txt"}, {"path": "y.txt"}]}),
            )
            .await;
        assert!(!all_missing.is_success());
        let no_path = fixture
            .run("read", json!({"ranges": [{"from_line": 1}]}))
            .await;
        assert!(!no_path.is_success());
        let both = fixture
            .run(
                "read",
                json!({"path": "a.txt", "from_line": 1, "ranges": [{"to_line": 2}]}),
            )
            .await;
        assert!(!both.is_success());
    }

    #[tokio::test]
    async fn a_large_read_stops_at_a_line_and_says_where_to_continue() {
        let mut fixture = Fixture::new();
        fixture.registry.set_max_output_bytes(Some(64 * 1024));
        let line = "x".repeat(99);
        let long = "y".repeat(200 * 1024);
        let content = format!("{}{long}\nlast\n", format!("{line}\n").repeat(1000));
        fs::write(fixture.dir.path().join("big.txt"), content).unwrap();

        let output = fixture
            .run("read", json!({"path": "big.txt"}))
            .await
            .output();
        assert!(output.len() < 64 * 1024, "{}", output.len());
        assert!(!output.contains("saved to"));
        let next = output
            .split("Read from from_line ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .and_then(|line| line.parse::<usize>().ok())
            .expect("the note names the next line");
        assert_eq!(output.matches(&line).count(), next - 1);

        // Line 1001 alone is over the limit.
        let output = fixture
            .run("read", json!({"path": "big.txt", "from_line": 1001}))
            .await
            .output();
        assert!(output.len() < 64 * 1024, "{}", output.len());
        assert!(output.contains("Line 1001 has 204800 bytes"));
        assert!(output.contains("from_line 1002"));

        let output = fixture
            .run(
                "read",
                json!({"path": "big.txt", "ranges": [{"to_line": 900}, {"to_line": 1}]}),
            )
            .await
            .output();
        assert!(output.len() < 64 * 1024, "{}", output.len());
        assert!(!output.contains("saved to"));
    }

    #[tokio::test]
    async fn multi_range_reads_share_one_line_budget() {
        let fixture = Fixture::new();
        fs::write(fixture.dir.path().join("big.txt"), "x\n".repeat(6_000)).unwrap();
        let result = fixture
            .run(
                "read",
                json!({"ranges": [{"path": "big.txt"}, {"path": "big.txt"}, {"path": "big.txt"}]}),
            )
            .await;
        assert!(result.is_success());
        let output = result.output();
        assert!(output.contains("Output limit reached after line 4000"));
        assert!(output.contains("[Skipped: output limit reached"));
        assert!(output.lines().filter(|line| *line == "x").count() <= READ_MAX_LINES);
    }

    #[tokio::test]
    async fn writes_and_edits_share_file_diffs() {
        let fixture = Fixture::new();
        let written = fixture
            .run(
                "write",
                json!({"path": "sub/sample.txt", "content": "hello world\n"}),
            )
            .await;
        assert!(written.is_success(), "{}", written.output());
        let read = fixture.run("read", json!({"path": "sub/sample.txt"})).await;
        assert!(read.is_success());
        let edit = fixture
            .run(
                "edit",
                json!({"path": "sub/sample.txt", "old_string": "world", "new_string": "rust"}),
            )
            .await;
        assert!(edit.is_success(), "{}", edit.output());
        assert!(!edit.diffs().is_empty());
        assert_eq!(
            fs::read_to_string(fixture.dir.path().join("sub/sample.txt")).unwrap(),
            "hello rust\n"
        );
        let replaced = fixture
            .run(
                "write",
                json!({"path": "sub/sample.txt", "content": "replacement\n"}),
            )
            .await;
        assert!(replaced.is_success());
        assert!(!replaced.diffs().is_empty());
        assert_eq!(
            fs::read_to_string(fixture.dir.path().join("sub/sample.txt")).unwrap(),
            "replacement\n"
        );
    }

    #[tokio::test]
    async fn edit_rejects_missing_empty_and_ambiguous_matches_without_writing() {
        let fixture = Fixture::new();
        let path = fixture.dir.path().join("sample.txt");
        fs::write(&path, "aaa hello hello").unwrap();
        for old in ["missing", "", "hello", "aa"] {
            let result = fixture
                .run(
                    "edit",
                    json!({"path": "sample.txt", "old_string": old, "new_string": "changed"}),
                )
                .await;
            assert!(!result.is_success(), "old_string={old:?}");
            assert_eq!(fs::read_to_string(&path).unwrap(), "aaa hello hello");
        }
        let unchanged = fixture
            .run(
                "edit",
                json!({"path": "sample.txt", "old_string": "aaa", "new_string": "aaa"}),
            )
            .await;
        assert!(unchanged.is_success());
    }

    #[tokio::test]
    async fn edit_applies_several_edits_atomically() {
        let fixture = Fixture::new();
        let path = fixture.dir.path().join("sample.rs");
        fs::write(&path, "fn alpha() {}\nfn beta() {\n    alpha();\n}\n").unwrap();
        let applied = fixture
            .run(
                "edit",
                json!({"file_path": "sample.rs", "edits": [
                    {"old_string": "alpha", "new_string": "first", "replace_all": true},
                    {"old_string": "fn beta()", "new_string": "fn second()"},
                ]}),
            )
            .await;
        assert!(applied.is_success(), "{}", applied.output());
        assert!(applied.output().contains("3 replacements from 2 edits"));
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "fn first() {}\nfn second() {\n    first();\n}\n"
        );
        let failed = fixture
            .run(
                "edit",
                json!({"path": "sample.rs", "edits": [
                    {"old_string": "first", "new_string": "x", "replace_all": true},
                    {"old_string": "fn secnd() {", "new_string": "y"},
                ]}),
            )
            .await;
        assert!(!failed.is_success());
        let message = failed.output();
        assert!(message.contains("Edit 2 of 2"), "{message}");
        assert!(message.contains("     2 | fn second() {"), "{message}");
        assert!(message.contains("Nothing was written"), "{message}");
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "fn first() {}\nfn second() {\n    first();\n}\n"
        );
    }

    #[tokio::test]
    async fn edit_replace_all_and_argument_errors() {
        let fixture = Fixture::new();
        let path = fixture.dir.path().join("sample.txt");
        fs::write(&path, "a b a b a").unwrap();
        let ambiguous = fixture
            .run(
                "edit",
                json!({"path": "sample.txt", "old_string": "a", "new_string": "c"}),
            )
            .await;
        assert!(!ambiguous.is_success());
        assert!(ambiguous.output().contains("replace_all"));
        let all = fixture
            .run(
                "edit",
                json!({"path": "sample.txt", "old_string": "a", "new_string": "c", "replace_all": true}),
            )
            .await;
        assert!(all.is_success(), "{}", all.output());
        assert_eq!(fs::read_to_string(&path).unwrap(), "c b c b c");
        for args in [
            json!({"path": "sample.txt", "old_string": "b", "edits": [{"old_string": "b", "new_string": "d"}]}),
            json!({"path": "sample.txt", "edits": []}),
            json!({"path": "sample.txt", "old_string": "b"}),
            json!({"path": "sample.txt", "replace_all": true, "edits": [{"old_string": "b", "new_string": "d"}]}),
        ] {
            let result = fixture.run("edit", args.clone()).await;
            assert!(!result.is_success(), "{args}");
        }
        let unknown = fixture
            .run(
                "edit",
                json!({"path": "sample.txt", "old_str": "b", "new_string": "d"}),
            )
            .await;
        assert!(unknown.output().contains("'edit'"), "{}", unknown.output());
        assert!(
            !unknown.output().contains("str_replace"),
            "{}",
            unknown.output()
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), "c b c b c");
    }

    #[tokio::test]
    async fn write_accepts_file_path() {
        let fixture = Fixture::new();
        let written = fixture
            .run("write", json!({"file_path": "new.txt", "content": "hi\n"}))
            .await;
        assert!(written.is_success(), "{}", written.output());
        assert_eq!(
            fs::read_to_string(fixture.dir.path().join("new.txt")).unwrap(),
            "hi\n"
        );
    }

    #[tokio::test]
    async fn finds_files_and_contents_under_the_requested_path() {
        let fixture = Fixture::new();
        fs::create_dir(fixture.dir.path().join("src")).unwrap();
        fs::write(
            fixture.dir.path().join("src/sample.rs"),
            "fn example() {}\n",
        )
        .unwrap();
        fs::write(fixture.dir.path().join("other.rs"), "fn other() {}\n").unwrap();
        let files = fixture
            .run("find", json!({"pattern": "**/*.rs", "path": "src"}))
            .await;
        assert!(files.is_success(), "{}", files.output());
        assert!(files.output().contains("sample.rs"));
        assert!(!files.output().contains("other.rs"));
        let content = fixture
            .run(
                "find",
                json!({"mode": "content", "pattern": "example", "path": "src"}),
            )
            .await;
        assert!(content.is_success(), "{}", content.output());
        assert!(content.output().contains("sample.rs:1:"));
        let default_path = fixture
            .run("find", json!({"mode": "content", "pattern": "other"}))
            .await;
        assert!(default_path.is_success());
        assert!(default_path.output().contains("other.rs:1:"));
        let invalid = fixture
            .run("find", json!({"mode": "invalid", "pattern": "*"}))
            .await;
        assert!(!invalid.is_success());
    }

    #[tokio::test]
    async fn find_files_honors_max_results() {
        let fixture = Fixture::new();
        for i in 0..130 {
            fs::write(fixture.dir.path().join(format!("f{i:03}.rs")), "").unwrap();
        }
        let default = fixture.run("find", json!({"pattern": "*.rs"})).await;
        assert!(default.output().contains("f099.rs"));
        assert!(!default.output().contains("f100.rs"));
        assert!(
            default
                .output()
                .contains("...and 30 more. Pass a larger max_results"),
            "{}",
            default.output()
        );
        let all = fixture
            .run("find", json!({"pattern": "*.rs", "max_results": 200}))
            .await;
        assert!(all.output().contains("f129.rs"));
        assert!(!all.output().contains("more"));
    }

    #[tokio::test]
    async fn find_lists_directories() {
        let fixture = Fixture::new();
        fs::create_dir_all(fixture.dir.path().join("src/nested")).unwrap();
        fs::write(fixture.dir.path().join("src/nested/deep.rs"), "").unwrap();
        fs::write(fixture.dir.path().join("src/main.rs"), "").unwrap();
        fs::write(fixture.dir.path().join("README.md"), "").unwrap();
        let top = fixture.run("find", json!({"mode": "dir"})).await;
        assert!(top.is_success(), "{}", top.output());
        assert_eq!(top.output(), "README.md\nsrc/");
        let deep = fixture
            .run(
                "find",
                json!({"mode": "dir", "path": "src", "max_depth": 2}),
            )
            .await;
        assert_eq!(deep.output(), "main.rs\nnested/\nnested/deep.rs");
        let capped = fixture
            .run(
                "find",
                json!({"mode": "dir", "max_depth": 3, "max_results": 2}),
            )
            .await;
        assert!(
            capped
                .output()
                .ends_with("[Showing 2 of 5 entries. Pass a larger max_results to see more.]"),
            "{}",
            capped.output()
        );
        let file = fixture
            .run("find", json!({"mode": "dir", "path": "README.md"}))
            .await;
        assert!(!file.is_success());
    }

    #[tokio::test]
    async fn find_content_supports_grep_options() {
        let fixture = Fixture::new();
        fs::create_dir(fixture.dir.path().join("src")).unwrap();
        fs::write(
            fixture.dir.path().join("src/lib.rs"),
            "struct Params {\n    a: u8,\n    b: u8,\n}\n",
        )
        .unwrap();
        fs::write(fixture.dir.path().join("notes.md"), "Params\n").unwrap();
        let context = fixture
            .run(
                "find",
                json!({"mode": "content", "pattern": "struct Params", "after": 2, "include": "*.rs"}),
            )
            .await;
        assert!(context.is_success(), "{}", context.output());
        assert!(context.output().starts_with(
            "src/lib.rs:1: struct Params {\nsrc/lib.rs-2-     a: u8,\nsrc/lib.rs-3-     b: u8,"
        ));
        let files = fixture
            .run(
                "find",
                json!({"mode": "content", "pattern": "Params", "output": "files"}),
            )
            .await;
        assert!(
            files.output().starts_with("notes.md\nsrc/lib.rs\n"),
            "{}",
            files.output()
        );
        let count = fixture
            .run(
                "find",
                json!({"mode": "content", "pattern": "u8", "output": "count"}),
            )
            .await;
        assert!(
            count.output().starts_with("src/lib.rs: 2"),
            "{}",
            count.output()
        );
    }

    #[tokio::test]
    async fn find_rejects_arguments_its_mode_does_not_use() {
        let fixture = Fixture::new();
        for (args, expected) in [
            (
                json!({"pattern": "*.rs", "context": 2}),
                "mode=files does not use context",
            ),
            (
                json!({"mode": "dir", "pattern": "*.rs"}),
                "mode=dir does not use pattern",
            ),
            (
                json!({"mode": "content", "pattern": "x", "max_depth": 2}),
                "does not use max_depth",
            ),
            (json!({"mode": "content"}), "needs a pattern"),
            (
                json!({"mode": "content", "pattern": "x", "output": "lines"}),
                "'find'",
            ),
        ] {
            let result = fixture.run("find", args.clone()).await;
            assert!(!result.is_success(), "{args}");
            assert!(
                result.output().contains(expected),
                "{args}: {}",
                result.output()
            );
        }
        let schema = fixture.registry.get("find").unwrap().parameters();
        assert_eq!(schema["required"], json!([]));
        assert!(schema["properties"]["max_depth"].is_object());
    }

    #[tokio::test]
    async fn preserves_protection_and_rejects_partial_writes() {
        let fixture = Fixture::new();
        fs::write(fixture.dir.path().join("config.toml"), "example").unwrap();
        fs::write(fixture.dir.path().join("sample.txt"), "unchanged").unwrap();
        let protected_write = fixture
            .run(
                "write",
                json!({"path": "config.toml", "content": "changed"}),
            )
            .await;
        assert!(!protected_write.is_success());
        let protected_edit = fixture
            .run(
                "edit",
                json!({"path": "config.toml", "old_string": "example", "new_string": "changed"}),
            )
            .await;
        assert!(!protected_edit.is_success());
        let partial = fixture
            .run(
                "write",
                json!({"path": "sample.txt", "content": "changed", "from_line": 1, "to_line": 1}),
            )
            .await;
        assert!(!partial.is_success());
        assert_eq!(
            fs::read_to_string(fixture.dir.path().join("sample.txt")).unwrap(),
            "unchanged"
        );
    }

    #[tokio::test]
    async fn write_and_edit_report_new_syntax_errors() {
        let fixture = Fixture::new();
        let bad = fixture
            .run("write", json!({"path": "bad.json", "content": "{oops"}))
            .await;
        assert!(bad.is_success());
        assert!(bad.output().contains("Syntax error:"), "{}", bad.output());

        let fixed = fixture
            .run(
                "edit",
                json!({"path": "bad.json", "old_string": "{oops", "new_string": "{\"ok\": true}"}),
            )
            .await;
        assert!(fixed.is_success());
        assert!(
            !fixed.output().contains("Syntax error:"),
            "{}",
            fixed.output()
        );
    }

    #[tokio::test]
    async fn write_blocks_unread_and_stale_existing_files_and_verifies_bytes() {
        let fixture = Fixture::new();
        let path = fixture.dir.path().join("existing.txt");
        fs::write(&path, "original\n").unwrap();

        // Blind overwrite of unread existing file is blocked.
        let blocked = fixture
            .run(
                "write",
                json!({"path": "existing.txt", "content": "clobbered\n"}),
            )
            .await;
        assert!(!blocked.is_success());
        assert!(
            blocked.output().contains("without reading it first"),
            "{}",
            blocked.output()
        );
        assert_eq!(fs::read_to_string(&path).unwrap(), "original\n");

        // Reading unlocks overwrite and returns verified metadata.
        let read = fixture.run("read", json!({"path": "existing.txt"})).await;
        assert!(read.is_success());
        let ok = fixture
            .run(
                "write",
                json!({"path": "existing.txt", "content": "updated\nline2\n"}),
            )
            .await;
        assert!(ok.is_success(), "{}", ok.output());
        assert!(
            ok.output().contains("verified: 2 lines, 14 bytes"),
            "{}",
            ok.output()
        );

        // External disk modification makes both write and edit fail as stale.
        fs::write(&path, "changed externally\n").unwrap();
        let stale_write = fixture
            .run(
                "write",
                json!({"path": "existing.txt", "content": "overwrite\n"}),
            )
            .await;
        assert!(!stale_write.is_success());
        assert!(
            stale_write.output().contains("changed on disk"),
            "{}",
            stale_write.output()
        );
        let stale_edit = fixture
            .run(
                "edit",
                json!({"path": "existing.txt", "old_string": "changed", "new_string": "x"}),
            )
            .await;
        assert!(!stale_edit.is_success());
        assert!(
            stale_edit.output().contains("changed on disk"),
            "{}",
            stale_edit.output()
        );
    }

    #[tokio::test]
    async fn read_rejects_sqlite_and_renders_jupyter_notebooks() {
        let fixture = Fixture::new();
        fs::write(fixture.dir.path().join("sample.db"), SQLITE_MAGIC).unwrap();
        let db_out = fixture.run("read", json!({"path": "sample.db"})).await;
        assert!(!db_out.is_success());
        assert!(
            db_out.output().contains("SQLite databases are not text"),
            "{}",
            db_out.output()
        );

        let nb_path = fixture.dir.path().join("demo.ipynb");
        fs::write(
            &nb_path,
            serde_json::to_string(&json!({
                "metadata": {"kernelspec": {"display_name": "Python 3"}},
                "cells": [
                    {"cell_type": "markdown", "source": ["# Title\n"]},
                    {
                        "cell_type": "code",
                        "source": ["print(1 + 1)\n"],
                        "outputs": [{"output_type": "stream", "text": ["2\n"]}]
                    }
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        let nb_out = fixture.run("read", json!({"path": "demo.ipynb"})).await;
        assert!(nb_out.is_success(), "{}", nb_out.output());
        assert!(
            nb_out
                .output()
                .contains("Jupyter notebook: 2 cells, kernel: Python 3"),
            "{}",
            nb_out.output()
        );
        assert!(
            nb_out.output().contains("print(1 + 1)"),
            "{}",
            nb_out.output()
        );
        assert!(
            nb_out.output().contains("[output]\n2"),
            "{}",
            nb_out.output()
        );
    }
}
