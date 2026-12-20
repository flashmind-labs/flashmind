//! Sandboxed JavaScript execution tool powered by Boa.
//!
//! Lets the model chain multiple dependent tool calls, filter large outputs,
//! and run small data transformations in a single turn. Scripts execute inside
//! an isolated Boa runtime with no filesystem, network, process, or timer
//! globals: every side effect passes through the live [`ToolRegistry`] (and its
//! [`ToolGate`](flashmind_types::tool::ToolGate), timeouts, and cancellation).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use boa_engine::{
    Context, JsNativeError, JsResult, JsString, JsValue, NativeFunction, Script,
    Source as JsSource,
    builtins::promise::PromiseState,
    context::HostHooks,
    job::{JobExecutor, SimpleJobExecutor},
    object::builtins::JsPromise,
};
use flashmind_types::event::Source;
use flashmind_types::tool::{FileDiff, Tool, ToolContext, ToolRegistry, ToolResult};
use flashmind_types::{AgentLlmConfig, ContentPart, LlmProvider, ToolCall};
use serde::Deserialize;
use serde_json::{Value as JsonValue, json};
use std::{cell::RefCell, rc::Rc};
use tokio::sync::{RwLock, mpsc};
use tokio_util::sync::CancellationToken;

/// Default JavaScript CPU budget per call, excluding time spent awaiting tools.
pub const DEFAULT_JS_BUDGET: Duration = Duration::from_secs(30);
/// Boa limits individual buffers, not total heap usage.
const MAX_BUFFER_BYTES: u64 = 64 * 1024 * 1024;
/// Bound synchronous promise callbacks that cannot yield to Tokio.
/// Boa exposes the instruction counter through its fuzz feature.
const MAX_INSTRUCTIONS: usize = 5_000_000;
/// Maximum nested tool calls permitted in a single script.
const MAX_TOOL_CALLS: usize = 64;
/// Maximum accumulated text output characters from `text()`, `console.*`, and `return`.
const MAX_OUTPUT_CHARS: usize = 256 * 1024;
/// Maximum serialized bytes for one `store(key, value)` entry.
const MAX_STORE_VALUE_BYTES: usize = 256 * 1024;
/// Maximum serialized bytes across all `store` entries in a session.
const MAX_STORE_TOTAL_BYTES: usize = 1024 * 1024;
/// Maximum nested tool calls listed in the returned summary.
const MAX_CALLS_LISTED: usize = 30;

/// Tool names always excluded from nested JS calls to prevent recursion.
const BLOCKED_TOOLS: &[&str] = &["js", "codemode"];

/// Built-in read-only tools permitted when [`JsTool`] runs in read-only mode.
const READONLY_TOOLS: &[&str] = &[
    "read",
    "file_read",
    "read_lines",
    "file_list",
    "find",
    "glob",
    "grep",
    "str_diff",
    "json_query",
    "get_time",
    "list_models",
    "lsp",
    "attach",
    "image_read",
    "web_search_read",
    "brave_search",
    "firecrawl_search",
    "firecrawl_developer_search",
    "firecrawl_gov_search",
    "firecrawl_research",
    "web_scrape",
    "web_map",
    "sqlite_query",
    "redis_info",
    "skill_load",
];

/// Bootstrap evaluated once per fresh Boa context.
///
/// Wires `tools` (as a `Proxy` over callable tool names), `text`, `console`,
/// `store`, `load`, `listTools`, and `exit`, and returns the async runner
/// function invoked with the script source.
const BOOTSTRAP_JS: &str = r#"
(function () {
  const __EXIT__ = Symbol("flashmind.js.exit");
  const __toolNames = JSON.parse(__tool_names_json());

  function __format(v) {
    if (typeof v === "string") return v;
    if (v === undefined) return "undefined";
    try {
      const s = JSON.stringify(v, null, 2);
      return s === undefined ? String(v) : s;
    } catch (_) {
      return String(v);
    }
  }

  function __emitArgs(args) {
    __emit(args.map(__format).join(" "));
  }

  globalThis.text = function (...args) {
    __emitArgs(args);
  };

  globalThis.console = {
    log: (...args) => __emitArgs(args),
    info: (...args) => __emitArgs(args),
    warn: (...args) => __emitArgs(args),
    error: (...args) => __emitArgs(args),
    debug: (...args) => __emitArgs(args),
  };

  globalThis.store = function (key, value) {
    if (typeof key !== "string" || key.length === 0) {
      throw new TypeError("store(key, value): key must be a non-empty string");
    }
    if (value === undefined) {
      __store_set(key, null);
      return;
    }
    const serialized = JSON.stringify(value);
    if (serialized === undefined) {
      throw new TypeError("store(key, value): value is not JSON-serializable");
    }
    __store_set(key, serialized);
  };

  globalThis.load = function (key) {
    if (typeof key !== "string" || key.length === 0) {
      throw new TypeError("load(key): key must be a non-empty string");
    }
    const raw = __store_get(key);
    return raw === null || raw === undefined ? undefined : JSON.parse(raw);
  };

  globalThis.listTools = function () {
    return JSON.parse(__list_tools_json());
  };

  globalThis.exit = function () {
    throw __EXIT__;
  };

  function __makeToolFn(name) {
    return async function (arg) {
      let kind = "object";
      let payload = "{}";
      if (arg === undefined || arg === null) {
        kind = "empty";
        payload = "{}";
      } else if (typeof arg === "string") {
        kind = "string";
        payload = arg;
      } else if (typeof arg === "object" && !Array.isArray(arg)) {
        const s = JSON.stringify(arg);
        if (s === undefined) {
          return { ok: false, output: "Tool arguments must be JSON-serializable" };
        }
        payload = s;
      } else {
        return {
          ok: false,
          output: "Tool '" + name + "' expects an object (or shorthand string where supported)",
        };
      }
      const raw = await __call_tool(name, kind, payload);
      return JSON.parse(raw);
    };
  }

  const __target = {};
  for (const name of __toolNames) {
    __target[name] = __makeToolFn(name);
  }

  globalThis.tools = new Proxy(__target, {
    get(target, prop, receiver) {
      if (typeof prop !== "string") return Reflect.get(target, prop, receiver);
      if (Object.prototype.hasOwnProperty.call(target, prop)) return target[prop];
      if (prop === "then" || prop === "toJSON") return undefined;
      return __makeToolFn(prop);
    },
  });

  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;

  return async function __run(code) {
    const fn = new AsyncFunction(code);
    try {
      const value = await fn();
      if (value !== undefined) {
        __emit(__format(value));
      }
    } catch (err) {
      if (err === __EXIT__) return;
      throw String(err instanceof Error ? err.message : err);
    }
  };
})()
"#;

/// Access policy for nested tool calls made from a [`JsTool`] script.
#[derive(Debug, Clone)]
enum JsAccess {
    /// Any tool in the registry except recursive JS tools.
    Full,
    /// Only tools whose canonical name is in the allowlist.
    Allowlist(HashSet<String>),
}

/// Shared key-value JSON store persisted across `js` calls in one session.
#[derive(Debug, Default)]
struct JsStore {
    entries: HashMap<String, String>,
    total_bytes: usize,
}

impl JsStore {
    fn set(&mut self, key: String, value: Option<String>) -> std::result::Result<(), String> {
        let Some(json_str) = value else {
            if let Some(old) = self.entries.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(key.len() + old.len());
            }
            return Ok(());
        };
        if json_str.len() > MAX_STORE_VALUE_BYTES {
            return Err(format!(
                "store value for '{key}' exceeds limit ({MAX_STORE_VALUE_BYTES} bytes)"
            ));
        }
        let existing_bytes = self
            .entries
            .get(&key)
            .map_or(0, |old| key.len() + old.len());
        let added_bytes = key.len() + json_str.len();
        let next_total = self.total_bytes.saturating_sub(existing_bytes) + added_bytes;
        if next_total > MAX_STORE_TOTAL_BYTES {
            return Err(format!(
                "store total size exceeds limit ({MAX_STORE_TOTAL_BYTES} bytes)"
            ));
        }
        self.total_bytes = next_total;
        self.entries.insert(key, json_str);
        Ok(())
    }

    fn get(&self, key: &str) -> Option<String> {
        self.entries.get(key).cloned()
    }
}

/// Sandboxed Boa tool that chains calls to registered agent tools.
pub struct JsTool {
    tools: Arc<RwLock<ToolRegistry>>,
    access: JsAccess,
    budget: Duration,
    store: Arc<Mutex<JsStore>>,
}

impl JsTool {
    /// Create a full-access JS execution tool backed by a shared registry snapshot.
    pub fn new(tools: Arc<RwLock<ToolRegistry>>) -> Self {
        Self {
            tools,
            access: JsAccess::Full,
            budget: DEFAULT_JS_BUDGET,
            store: Arc::new(Mutex::new(JsStore::default())),
        }
    }

    /// Create a read-only JS execution tool restricted to read-only built-in tools.
    pub fn readonly(tools: Arc<RwLock<ToolRegistry>>) -> Self {
        let allowed = READONLY_TOOLS.iter().map(|s| (*s).to_owned()).collect();
        Self {
            tools,
            access: JsAccess::Allowlist(allowed),
            budget: DEFAULT_JS_BUDGET,
            store: Arc::new(Mutex::new(JsStore::default())),
        }
    }

    /// Create a JS execution tool restricted to an explicit set of canonical tool names.
    pub fn with_allowed_tools(
        tools: Arc<RwLock<ToolRegistry>>,
        allowed: impl IntoIterator<Item = String>,
    ) -> Self {
        let allowed = allowed
            .into_iter()
            .filter(|name| !BLOCKED_TOOLS.contains(&name.as_str()))
            .collect();
        Self {
            tools,
            access: JsAccess::Allowlist(allowed),
            budget: DEFAULT_JS_BUDGET,
            store: Arc::new(Mutex::new(JsStore::default())),
        }
    }

    /// Override the per-call JavaScript CPU time budget (excluding awaited tools).
    pub fn with_budget(mut self, budget: Duration) -> Self {
        self.budget = budget;
        self
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JsArgs {
    code: String,
}

#[async_trait]
impl Tool for JsTool {
    fn name(&self) -> &str {
        "js"
    }

    fn description(&self) -> &str {
        match &self.access {
            JsAccess::Full => {
                "Run a sandboxed JavaScript async script (Boa, top-level await works) that \
                 calls your other registered tools in order or with Promise.all, so multi-step \
                 workflows (edit files, build, test, filter output) take one model turn instead \
                 of many.\n\
                 - `await tools.<name>(args)` returns `{ ok, output }`. Shorthand string input \
                 works for `exec`/`bash` (command), `read`/`file_read`/`read_lines` (path), \
                 `find`/`glob`/`grep` (pattern), and `skill_load` (name).\n\
                 - `text(...values)`, `console.log(...)`, or a top-level `return value` send \
                 output back to you. Print only what you need for the next step.\n\
                 - `store(key, value)` / `load(key)` persist JSON values across `js` calls in \
                 this session. `listTools()` lists callable tools. `exit()` stops early.\n\
                 - Sandboxed: no fs, network, process, timers, or require; all host access goes \
                 through `tools`."
            }
            JsAccess::Allowlist(_) => {
                "Run a sandboxed read-only JavaScript async script (Boa, top-level await \
                 works) that chains read-only tools and filters their results in one turn.\n\
                 - `await tools.<name>(args)` returns `{ ok, output }` for permitted read-only \
                 tools.\n\
                 - `text(...values)`, `console.log(...)`, or a top-level `return value` send \
                 output back to you.\n\
                 - `store(key, value)` / `load(key)` persist JSON values across `js` calls. \
                 `listTools()` lists permitted tools. `exit()` stops early."
            }
        }
    }

    fn parameters(&self) -> JsonValue {
        json!({
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "JavaScript async function body (top-level await and return are supported)."
                }
            },
            "required": ["code"]
        })
    }

    fn concurrent(&self) -> bool {
        matches!(self.access, JsAccess::Allowlist(_))
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        let args: JsArgs = ctx.parse_args(self.name())?;
        if args.code.trim().is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "`code` must be a non-empty JavaScript script",
            ));
        }

        let registry = self.tools.read().await.clone();
        let access = self.access.clone();
        let store = Arc::clone(&self.store);
        let budget = self.budget;
        let script_cancel = ctx.child_token();

        let env = ScriptEnv {
            parent_call_id: ctx.tool_call_id.to_owned(),
            registry,
            access,
            working_dir: Arc::new(Mutex::new(ctx.working_dir.cloned())),
            llm: ctx.llm.cloned(),
            provider: ctx.provider.clone(),
            progress_tx: ctx.progress_sender(),
            cancel: script_cancel.clone(),
            store,
            budget,
        };

        // Dropping the outer tool future must also stop the blocking worker.
        let _cancel_on_drop = script_cancel.drop_guard();
        let handle = tokio::runtime::Handle::current();
        let code = args.code;
        let run = tokio::task::spawn_blocking(move || handle.block_on(run_script(env, code))).await;

        let outcome = match run {
            Ok(outcome) => outcome,
            Err(join_err) => {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("JS execution task failed: {join_err}"),
                ));
            }
        };

        Ok(outcome.into_tool_result(ctx.tool_call_id))
    }

    fn humanize(&self, args: &JsonValue) -> String {
        let Some(code) = args.get("code").and_then(|v| v.as_str()) else {
            return "Running JS script".to_owned();
        };
        let first_line = code
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty() && !line.starts_with("//"))
            .unwrap_or("script");
        let lines = code.lines().count();
        let preview = truncate_chars(first_line, 60);
        if lines > 1 {
            format!("JS ({lines} lines): {preview}")
        } else {
            format!("JS: {preview}")
        }
    }
}

/// Tracks active JS CPU time while pausing the clock during awaited Rust tool calls.
struct CpuBudget {
    limit: Duration,
    state: Mutex<CpuBudgetState>,
    expired: AtomicBool,
}

struct CpuBudgetState {
    accumulated: Duration,
    running_since: Option<Instant>,
    active_tools: usize,
}

impl CpuBudget {
    fn new(limit: Duration) -> Self {
        Self {
            limit,
            state: Mutex::new(CpuBudgetState {
                accumulated: Duration::ZERO,
                running_since: Some(Instant::now()),
                active_tools: 0,
            }),
            expired: AtomicBool::new(false),
        }
    }

    fn enter_tool(&self) {
        if let Ok(mut s) = self.state.lock() {
            if s.active_tools == 0
                && let Some(since) = s.running_since.take()
            {
                s.accumulated += since.elapsed();
            }
            s.active_tools += 1;
        }
    }

    fn leave_tool(&self) {
        if let Ok(mut s) = self.state.lock() {
            s.active_tools = s.active_tools.saturating_sub(1);
            if s.active_tools == 0 && s.running_since.is_none() {
                s.running_since = Some(Instant::now());
            }
        }
    }

    fn is_expired(&self) -> bool {
        if self.expired.load(Ordering::Relaxed) {
            return true;
        }
        let elapsed = match self.state.lock() {
            Ok(s) => s.accumulated + s.running_since.map_or(Duration::ZERO, |t| t.elapsed()),
            Err(_) => return true,
        };
        if elapsed >= self.limit {
            self.expired.store(true, Ordering::Relaxed);
            return true;
        }
        false
    }
}

struct ToolClockGuard<'a>(&'a CpuBudget);

impl<'a> ToolClockGuard<'a> {
    fn new(budget: &'a CpuBudget) -> Self {
        budget.enter_tool();
        Self(budget)
    }
}

impl Drop for ToolClockGuard<'_> {
    fn drop(&mut self) {
        self.0.leave_tool();
    }
}

struct ScriptEnv {
    parent_call_id: String,
    registry: ToolRegistry,
    access: JsAccess,
    working_dir: Arc<Mutex<Option<PathBuf>>>,
    llm: Option<AgentLlmConfig>,
    provider: Option<Arc<dyn LlmProvider>>,
    progress_tx: Option<mpsc::UnboundedSender<String>>,
    cancel: CancellationToken,
    store: Arc<Mutex<JsStore>>,
    budget: Duration,
}

impl ScriptEnv {
    fn allows(&self, canonical_name: &str) -> bool {
        if BLOCKED_TOOLS.contains(&canonical_name) {
            return false;
        }
        match &self.access {
            JsAccess::Full => true,
            JsAccess::Allowlist(allowed) => allowed.contains(canonical_name),
        }
    }

    fn callable_tools(&self) -> Vec<(String, String)> {
        self.registry
            .list_with_descriptions()
            .into_iter()
            .filter(|(name, _)| self.allows(name))
            .map(|(name, desc)| {
                (
                    name.to_owned(),
                    truncate_chars(desc.lines().next().unwrap_or(desc), 160),
                )
            })
            .collect()
    }

    fn resolve_tool_name(&self, requested: &str) -> Option<String> {
        if let Some(tool) = self.registry.get(requested) {
            return Some(tool.name().to_owned());
        }
        let normalized = sanitize_identifier(requested);
        self.registry
            .list()
            .into_iter()
            .find(|name| sanitize_identifier(name) == normalized)
            .map(str::to_owned)
    }
}

struct CallRecord {
    name: String,
    summary: String,
    ok: bool,
}

#[derive(Default)]
struct ScriptOutput {
    lines: Vec<String>,
    chars: usize,
    truncated: bool,
    calls: Vec<CallRecord>,
    diffs: Vec<FileDiff>,
    sources: Vec<Source>,
    files: Vec<PathBuf>,
    working_dir: Option<PathBuf>,
}

impl ScriptOutput {
    fn push_line(&mut self, line: String) {
        if self.truncated {
            return;
        }
        let remaining = MAX_OUTPUT_CHARS.saturating_sub(self.chars);
        if remaining == 0 {
            self.truncated = true;
            return;
        }
        let separator = usize::from(!self.lines.is_empty());
        self.chars += separator;
        let remaining = remaining - separator;
        if line.len() > remaining {
            let cut = truncate_bytes(&line, remaining);
            self.chars += cut.len();
            self.lines.push(cut.to_owned());
            self.truncated = true;
        } else {
            self.chars += line.len();
            self.lines.push(line);
        }
    }
}

struct ScriptOutcome {
    output: ScriptOutput,
    error: Option<String>,
}

impl ScriptOutcome {
    fn into_tool_result(self, tool_call_id: &str) -> ToolResult {
        let mut text = self.output.lines.join("\n");
        if self.output.truncated {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str("[js output truncated at limit]");
        }
        if !self.output.calls.is_empty() {
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            text.push_str(&format!("Calls made ({}):", self.output.calls.len()));
            for call in self.output.calls.iter().take(MAX_CALLS_LISTED) {
                let status = if call.ok { "ok" } else { "error" };
                text.push_str(&format!("\n- {} ({status}): {}", call.name, call.summary));
            }
            if self.output.calls.len() > MAX_CALLS_LISTED {
                let extra = self.output.calls.len() - MAX_CALLS_LISTED;
                text.push_str(&format!("\n- ... and {extra} more"));
            }
        }
        if let Some(error) = self.error {
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            text.push_str(&format!("JS error: {error}"));
            return ToolResult::failure(tool_call_id, text);
        }
        if text.is_empty() {
            text.push_str("(no output)");
        }
        let mut res = if self.output.diffs.is_empty() {
            ToolResult::success(tool_call_id, text)
        } else {
            ToolResult::success_with_diffs(tool_call_id, text, self.output.diffs)
        };
        if !self.output.sources.is_empty() {
            res = res.with_sources(self.output.sources);
        }
        if !self.output.files.is_empty() {
            res = res.with_files(self.output.files);
        }
        if let Some(dir) = self.output.working_dir {
            res = res.with_working_dir(dir);
        }
        res
    }
}

struct Hooks;
impl HostHooks for Hooks {
    fn max_buffer_size(&self, _: &mut Context) -> u64 {
        MAX_BUFFER_BYTES
    }
}

struct Host {
    env: ScriptEnv,
    output: Mutex<ScriptOutput>,
    budget: CpuBudget,
    counter: AtomicUsize,
}

fn host(ctx: &Context) -> JsResult<Rc<Host>> {
    ctx.get_data::<Rc<Host>>().cloned().ok_or_else(|| {
        JsNativeError::error()
            .with_message("Missing script host")
            .into()
    })
}

fn arg(args: &[JsValue], index: usize) -> JsResult<String> {
    args.get(index)
        .and_then(JsValue::as_string)
        .map(|s| s.to_std_string_escaped())
        .ok_or_else(|| {
            JsNativeError::typ()
                .with_message("Expected a string")
                .into()
        })
}

fn install_host_functions(ctx: &mut Context) -> JsResult<()> {
    for (name, arity, function) in [
        (
            "__emit",
            1,
            NativeFunction::from_fn_ptr(|_, args, ctx| {
                let line = arg(args, 0)?;
                if let Ok(mut out) = host(ctx)?.output.lock() {
                    out.push_line(line);
                }
                Ok(JsValue::undefined())
            }),
        ),
        (
            "__store_set",
            2,
            NativeFunction::from_fn_ptr(|_, args, ctx| {
                let value = if args.get(1).is_some_and(JsValue::is_null) {
                    None
                } else {
                    Some(arg(args, 1)?)
                };
                host(ctx)?
                    .env
                    .store
                    .lock()
                    .map_err(|_| JsNativeError::error().with_message("Store lock poisoned"))?
                    .set(arg(args, 0)?, value)
                    .map_err(|msg| JsNativeError::typ().with_message(msg))?;
                Ok(JsValue::undefined())
            }),
        ),
        (
            "__store_get",
            1,
            NativeFunction::from_fn_ptr(|_, args, ctx| {
                let key = arg(args, 0)?;
                Ok(host(ctx)?
                    .env
                    .store
                    .lock()
                    .ok()
                    .and_then(|store| store.get(&key))
                    .map_or_else(JsValue::null, |v| JsString::from(v).into()))
            }),
        ),
        (
            "__tool_names_json",
            0,
            NativeFunction::from_fn_ptr(|_, _, ctx| {
                let mut names = BTreeMap::new();
                for (name, _) in host(ctx)?.env.callable_tools() {
                    names.insert(sanitize_identifier(&name), ());
                    names.insert(name, ());
                }
                Ok(JsString::from(json!(names.into_keys().collect::<Vec<_>>()).to_string()).into())
            }),
        ),
        (
            "__list_tools_json",
            0,
            NativeFunction::from_fn_ptr(|_, _, ctx| {
                let items: Vec<_> = host(ctx)?
                    .env
                    .callable_tools()
                    .into_iter()
                    .map(|(name, description)| json!({"name":name,"description":description}))
                    .collect();
                Ok(JsString::from(JsonValue::Array(items).to_string()).into())
            }),
        ),
        (
            "__call_tool",
            3,
            NativeFunction::from_async_fn(async |_, args, ctx| {
                let h = host(&ctx.borrow())?;
                let result = execute_nested_tool(
                    &h.env,
                    &h.output,
                    &h.budget,
                    &h.counter,
                    &arg(args, 0)?,
                    &arg(args, 1)?,
                    &arg(args, 2)?,
                )
                .await;
                Ok(JsString::from(result).into())
            }),
        ),
    ] {
        ctx.register_global_builtin_callable(JsString::from(name), arity, function)?;
    }
    Ok(())
}

async fn evaluate(h: Rc<Host>, code: String) -> Result<(), String> {
    let jobs = Rc::new(SimpleJobExecutor::new());
    let mut ctx = Context::builder()
        .host_hooks(Rc::new(Hooks))
        .module_loader(Rc::new(boa_engine::module::IdleModuleLoader))
        .can_block(false)
        .job_executor(jobs.clone())
        .instructions_remaining(MAX_INSTRUCTIONS)
        .build()
        .map_err(|e| e.to_string())?;
    ctx.insert_data(h.clone());
    install_host_functions(&mut ctx).map_err(|e| e.to_string())?;
    let source = format!("{BOOTSTRAP_JS}({})", JsonValue::String(code));
    let script =
        Script::parse(JsSource::from_bytes(&source), None, &mut ctx).map_err(|e| e.to_string())?;
    let value = script
        .evaluate_async_with_budget(&mut ctx, 4096)
        .await
        .map_err(|e| e.to_string())?;
    let promise = JsPromise::from_object(value.as_object().ok_or("Expected script promise")?)
        .map_err(|e| e.to_string())?;
    jobs.run_jobs_async(&RefCell::new(&mut ctx))
        .await
        .map_err(|e| e.to_string())?;
    match promise.state() {
        PromiseState::Fulfilled(_) => Ok(()),
        PromiseState::Rejected(reason) => Err(reason.as_string().map_or_else(
            || reason.display().to_string(),
            |s| s.to_std_string_escaped(),
        )),
        PromiseState::Pending => Err("Unresolved promise with no remaining jobs".into()),
    }
}

async fn run_script(env: ScriptEnv, code: String) -> ScriptOutcome {
    let h = Rc::new(Host {
        budget: CpuBudget::new(env.budget),
        env,
        output: Mutex::default(),
        counter: AtomicUsize::new(0),
    });
    let error = {
        let eval = evaluate(h.clone(), code);
        tokio::pin!(eval);
        loop {
            tokio::select! {
                biased;
                _ = h.env.cancel.cancelled() => break Some("Script cancelled".into()),
                _ = tokio::time::sleep(Duration::from_millis(10)) => {},
                result = &mut eval => {
                    // A synchronous promise callback can finish after the deadline.
                    if h.env.cancel.is_cancelled() {
                        break Some("Script cancelled".into());
                    }
                    if !h.budget.is_expired() {
                        break result.err();
                    }
                },
            }
            if h.budget.is_expired() {
                break Some("Script timed out".into());
            }
        }
    };
    let output = std::mem::take(&mut *h.output.lock().unwrap_or_else(|e| e.into_inner()));
    ScriptOutcome { output, error }
}

async fn execute_nested_tool(
    env: &ScriptEnv,
    output: &Mutex<ScriptOutput>,
    budget: &CpuBudget,
    counter: &AtomicUsize,
    requested: &str,
    kind: &str,
    payload: &str,
) -> String {
    if env.cancel.is_cancelled() {
        return json!({ "ok": false, "output": "Script cancelled" }).to_string();
    }

    let Some(canonical) = env.resolve_tool_name(requested) else {
        return json!({
            "ok": false,
            "output": format!("Unknown tool: '{requested}'")
        })
        .to_string();
    };

    if BLOCKED_TOOLS.contains(&canonical.as_str()) {
        return json!({
            "ok": false,
            "output": format!("Recursive call to '{canonical}' is not allowed inside js")
        })
        .to_string();
    }

    if !env.allows(&canonical) {
        return json!({
            "ok": false,
            "output": format!("Tool '{canonical}' is not permitted in read-only js mode")
        })
        .to_string();
    }

    let index = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if index > MAX_TOOL_CALLS {
        return json!({
            "ok": false,
            "output": format!("Exceeded maximum nested tool calls per js script ({MAX_TOOL_CALLS})")
        })
        .to_string();
    }

    let arguments = match parse_nested_args(&canonical, requested, kind, payload) {
        Ok(args) => args,
        Err(msg) => return json!({ "ok": false, "output": msg }).to_string(),
    };

    let sub_call = ToolCall {
        id: format!("{}:js:{index}", env.parent_call_id),
        name: canonical.clone(),
        arguments,
    };
    let summary = truncate_chars(&env.registry.humanize(&sub_call), 100);

    if let Some(tx) = &env.progress_tx {
        let _ = tx.send(format!("[js #{index}] {canonical}: {summary}"));
    }

    let current_dir = env.working_dir.lock().ok().and_then(|g| g.clone());
    let mut nested_ctx = ToolContext::new(
        &sub_call.id,
        sub_call.arguments.clone(),
        current_dir.as_ref(),
        &env.cancel,
    );
    if let Some(llm) = &env.llm {
        nested_ctx = nested_ctx.with_llm(llm);
    }
    if let Some(provider) = &env.provider {
        nested_ctx = nested_ctx.with_provider(Arc::clone(provider));
    }
    if let Some(tx) = &env.progress_tx {
        nested_ctx = nested_ctx.with_progress(tx.clone());
    }

    // Pause JS CPU time accounting while awaiting the nested Rust tool.
    let _clock = ToolClockGuard::new(budget);
    let result = env.registry.execute_in_context(&sub_call, nested_ctx).await;

    let (ok, mut text) = if result.is_interrupt() {
        (
            false,
            format!(
                "Tool '{canonical}' requires user interaction and cannot run inside js: {}",
                result.output()
            ),
        )
    } else {
        (result.is_success(), result.output())
    };

    let has_media = result
        .content()
        .iter()
        .any(|part| !matches!(part, ContentPart::Text { .. }));
    if has_media {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str("[js] non-text media omitted; call the tool directly to view media");
    }

    if let Some(new_dir) = result.working_dir()
        && let Ok(mut guard) = env.working_dir.lock()
    {
        *guard = Some(new_dir.to_path_buf());
    }

    if let Ok(mut out) = output.lock() {
        out.calls.push(CallRecord {
            name: canonical,
            summary,
            ok,
        });
        out.diffs.extend(result.diffs().iter().cloned());
        out.sources.extend(result.sources().iter().cloned());
        out.files.extend(result.files().iter().cloned());
        if let Some(new_dir) = result.working_dir() {
            out.working_dir = Some(new_dir.to_path_buf());
        }
    }

    json!({ "ok": ok, "output": text }).to_string()
}

fn parse_nested_args(
    canonical: &str,
    requested: &str,
    kind: &str,
    payload: &str,
) -> std::result::Result<JsonValue, String> {
    match kind {
        "empty" => Ok(json!({})),
        "string" => {
            let Some(param) = primary_parameter(canonical).or_else(|| primary_parameter(requested))
            else {
                return Err(format!(
                    "Tool '{canonical}' does not support a plain string argument; pass an object"
                ));
            };
            Ok(json!({ param: payload }))
        }
        "object" => serde_json::from_str(payload)
            .map_err(|err| format!("Invalid JSON arguments for '{canonical}': {err}")),
        _ => Err(format!(
            "Unsupported argument kind '{kind}' for '{canonical}'"
        )),
    }
}

fn primary_parameter(tool: &str) -> Option<&'static str> {
    match tool {
        "exec" | "bash" | "bash_exec" | "command" => Some("command"),
        "read" | "file_read" | "read_lines" => Some("path"),
        "find" | "glob" | "grep" => Some("pattern"),
        "skill_load" => Some("name"),
        _ => None,
    }
}

fn sanitize_identifier(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '$' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_owned();
    }
    let truncated: String = s.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{truncated}…")
}

fn truncate_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use flashmind_types::tool::{GateDecision, ToolGate};
    use std::sync::atomic::AtomicUsize;

    struct EchoTool;

    #[async_trait]
    impl Tool for EchoTool {
        fn name(&self) -> &str {
            "echo"
        }
        fn description(&self) -> &str {
            "Echo back a message"
        }
        fn parameters(&self) -> JsonValue {
            json!({
                "type": "object",
                "properties": { "msg": { "type": "string" } },
                "required": ["msg"]
            })
        }
        async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
            let msg = ctx.args["msg"].as_str().unwrap_or("");
            Ok(ToolResult::success(ctx.tool_call_id, format!("echo:{msg}")))
        }
    }

    struct SlowTool {
        delay: Duration,
    }

    #[async_trait]
    impl Tool for SlowTool {
        fn name(&self) -> &str {
            "slow"
        }
        fn description(&self) -> &str {
            "Sleeps briefly then returns"
        }
        fn parameters(&self) -> JsonValue {
            json!({ "type": "object", "properties": {} })
        }
        async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
            tokio::time::sleep(self.delay).await;
            Ok(ToolResult::success(ctx.tool_call_id, "slept"))
        }
    }

    struct ShorthandReadTool;

    #[async_trait]
    impl Tool for ShorthandReadTool {
        fn name(&self) -> &str {
            "read"
        }
        fn description(&self) -> &str {
            "Mock read"
        }
        fn parameters(&self) -> JsonValue {
            json!({ "type": "object", "properties": { "path": { "type": "string" } } })
        }
        async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
            let path = ctx.args["path"].as_str().unwrap_or("");
            Ok(ToolResult::success(
                ctx.tool_call_id,
                format!("contents:{path}"),
            ))
        }
    }

    struct DiffTool;

    #[async_trait]
    impl Tool for DiffTool {
        fn name(&self) -> &str {
            "edit"
        }
        fn description(&self) -> &str {
            "Mock edit producing a diff"
        }
        fn parameters(&self) -> JsonValue {
            json!({ "type": "object", "properties": {} })
        }
        async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
            let diff = FileDiff {
                path: "a.txt".to_owned(),
                diff: vec![],
            };
            Ok(ToolResult::success_with_diffs(
                ctx.tool_call_id,
                "edited",
                vec![diff],
            ))
        }
    }

    struct DenyGate {
        denied: String,
        seen: AtomicUsize,
    }

    #[async_trait]
    impl ToolGate for DenyGate {
        async fn check(&self, call: &ToolCall) -> GateDecision {
            self.seen.fetch_add(1, Ordering::Relaxed);
            if call.name == self.denied {
                GateDecision::Deny("blocked by policy".to_owned())
            } else {
                GateDecision::Allow
            }
        }
    }

    fn make_registry() -> Arc<RwLock<ToolRegistry>> {
        let mut reg = ToolRegistry::new();
        reg.register(Arc::new(EchoTool));
        reg.register(Arc::new(ShorthandReadTool));
        reg.register(Arc::new(DiffTool));
        reg.alias("file_read", "read");
        Arc::new(RwLock::new(reg))
    }

    async fn run_js(tool: &JsTool, code: &str) -> ToolResult {
        let cancel = CancellationToken::new();
        let ctx = ToolContext::new("call-1", json!({ "code": code }), None, &cancel);
        tool.execute(ctx).await.expect("execute should not error")
    }

    #[tokio::test]
    async fn chains_tools_and_returns_filtered_text() {
        let tool = JsTool::new(make_registry());
        let res = run_js(
            &tool,
            r#"
            const a = await tools.echo({ msg: "hi" });
            const b = await tools.read("foo.rs");
            text(a.output, b.output);
            "#,
        )
        .await;
        assert!(res.is_success(), "output: {}", res.output());
        assert!(res.output().contains("echo:hi contents:foo.rs"));
        assert!(res.output().contains("Calls made (2):"));
    }

    #[tokio::test]
    async fn supports_return_console_exit_and_store_across_calls() {
        let tool = JsTool::new(make_registry());
        let res1 = run_js(
            &tool,
            r#"
            store("count", { n: 41 });
            console.log("stored");
            exit();
            text("unreachable");
            "#,
        )
        .await;
        assert!(res1.is_success());
        assert!(res1.output().contains("stored"));
        assert!(!res1.output().contains("unreachable"));

        let res2 = run_js(
            &tool,
            r#"
            const prev = load("count");
            return prev.n + 1;
            "#,
        )
        .await;
        assert!(res2.is_success());
        assert!(res2.output().contains("42"));
    }

    #[tokio::test]
    async fn propagates_diffs_and_enforces_tool_gate() {
        let gate = Arc::new(DenyGate {
            denied: "echo".to_owned(),
            seen: AtomicUsize::new(0),
        });
        let reg = make_registry();
        reg.write()
            .await
            .set_gate(Arc::clone(&gate) as Arc<dyn ToolGate>);
        let tool = JsTool::new(reg);

        let res = run_js(
            &tool,
            r#"
            const denied = await tools.echo({ msg: "nope" });
            const edited = await tools.edit({});
            text(JSON.stringify({ deniedOk: denied.ok, deniedOut: denied.output, editedOk: edited.ok }));
            "#,
        )
        .await;
        assert!(res.is_success());
        assert!(res.output().contains("\"deniedOk\":false"));
        assert!(res.output().contains("blocked by policy"));
        assert!(res.output().contains("\"editedOk\":true"));
        assert_eq!(res.diffs().len(), 1);
        assert_eq!(res.diffs()[0].path, "a.txt");
        assert_eq!(gate.seen.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn blocks_recursion_and_enforces_readonly_mode() {
        let reg = make_registry();
        let js_full = Arc::new(JsTool::new(Arc::clone(&reg)));
        reg.write()
            .await
            .register(Arc::clone(&js_full) as Arc<dyn Tool>);

        let res = run_js(
            &js_full,
            r#"const r = await tools.js({ code: "1" }); return r;"#,
        )
        .await;
        assert!(res.is_success());
        assert!(res.output().contains("\"ok\": false"));
        assert!(res.output().contains("Recursive"));

        let js_ro = JsTool::readonly(reg);
        let res_ro = run_js(
            &js_ro,
            r#"
            const okRead = await tools.read("ok.rs");
            const badEdit = await tools.edit({});
            return { readOk: okRead.ok, editOk: badEdit.ok, editOut: badEdit.output };
            "#,
        )
        .await;
        assert!(res_ro.is_success());
        assert!(res_ro.output().contains("\"readOk\": true"));
        assert!(res_ro.output().contains("\"editOk\": false"));
        assert!(res_ro.output().contains("read-only"));
    }

    #[tokio::test]
    async fn aborts_infinite_loop_on_cpu_budget_and_pauses_clock_during_tools() {
        let reg = make_registry();
        reg.write().await.register(Arc::new(SlowTool {
            delay: Duration::from_millis(120),
        }));
        let tool = JsTool::new(reg).with_budget(Duration::from_millis(80));

        // Tool sleep (120ms) exceeds JS CPU budget (80ms) but must succeed because
        // the JS budget clock pauses while awaiting nested tools.
        let ok = run_js(&tool, r#"const r = await tools.slow({}); return r.output;"#).await;
        assert!(ok.is_success(), "unexpected failure: {}", ok.output());
        assert!(ok.output().contains("slept"));

        // Pure JS infinite loop must be interrupted once the CPU budget expires.
        let timed_out = run_js(&tool, "while (true) {}").await;
        assert!(!timed_out.is_success());
        assert!(timed_out.output().contains("timed out"));
        let after_await = run_js(&tool, "await Promise.resolve(); while (true) {}").await;
        assert!(!after_await.is_success(), "{}", after_await.output());
    }

    #[test]
    fn blank_lines_count_toward_output_limit() {
        let mut output = ScriptOutput::default();
        output.push_line("x".repeat(MAX_OUTPUT_CHARS - 1));
        output.push_line(String::new());
        output.push_line(String::new());
        assert!(output.truncated);
        assert_eq!(output.lines.join("\n").len(), MAX_OUTPUT_CHARS);
    }

    #[tokio::test]
    async fn rejects_unresolved_promise() {
        let tool = JsTool::new(make_registry()).with_budget(Duration::from_millis(80));
        let result = run_js(&tool, "await new Promise(() => {});").await;
        assert!(
            result.output().contains("Unresolved promise"),
            "{}",
            result.output()
        );
    }

    #[tokio::test]
    async fn aborts_infinite_loop_on_cancellation() {
        let tool = JsTool::new(make_registry());
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            cancel_trigger.cancel();
        });
        let ctx = ToolContext::new(
            "call-cancel",
            json!({ "code": "while (true) {}" }),
            None,
            &cancel,
        );
        let res = tool.execute(ctx).await.expect("execute returns result");
        assert!(!res.is_success());
        assert!(res.output().contains("cancelled"));
    }

    #[tokio::test]
    async fn computes_dates_without_temporal() {
        let tool = JsTool::new(make_registry());
        let res = run_js(
            &tool,
            "const d = new Date(Date.UTC(2024, 1, 29)); \
             d.setUTCDate(d.getUTCDate() + 1); \
             return [d.toISOString(), typeof Temporal, JSON.stringify([3, 1, 2].sort())].join(' ');",
        )
        .await;
        assert!(res.is_success(), "{}", res.output());
        assert!(
            res.output()
                .contains("2024-03-01T00:00:00.000Z undefined [1,2,3]"),
            "{}",
            res.output()
        );
    }

    #[tokio::test]
    async fn disables_imports_and_limits_buffers() {
        let tool = JsTool::new(make_registry());
        let import = run_js(&tool, "await import('./example.js');").await;
        assert!(
            import.output().contains("module resolution is disabled"),
            "{}",
            import.output()
        );
        let buffer = run_js(
            &tool,
            "return new ArrayBuffer(64 * 1024 * 1024 + 1).byteLength;",
        )
        .await;
        assert!(!buffer.is_success());
    }

    #[tokio::test]
    async fn sandbox_exposes_no_node_globals() {
        let tool = JsTool::new(make_registry());
        let res = run_js(
            &tool,
            r#"
            return {
              hasRequire: typeof require !== "undefined",
              hasProcess: typeof process !== "undefined",
              hasFetch: typeof fetch !== "undefined",
              hasSetTimeout: typeof setTimeout !== "undefined",
            };
            "#,
        )
        .await;
        assert!(res.is_success());
        assert!(res.output().contains("\"hasRequire\": false"));
        assert!(res.output().contains("\"hasProcess\": false"));
        assert!(res.output().contains("\"hasFetch\": false"));
        assert!(res.output().contains("\"hasSetTimeout\": false"));
    }

    #[tokio::test]
    async fn supports_promise_all_and_preserves_partial_output_on_error() {
        let tool = JsTool::new(make_registry());
        let parallel = run_js(
            &tool,
            r#"
            const [a, b] = await Promise.all([
              tools.echo({ msg: "one" }),
              tools.echo({ msg: "two" }),
            ]);
            return [a.output, b.output].join(",");
            "#,
        )
        .await;
        assert!(parallel.is_success());
        assert!(parallel.output().contains("echo:one,echo:two"));
        assert!(parallel.output().contains("Calls made (2):"));

        let failed = run_js(
            &tool,
            r#"
            const a = await tools.echo({ msg: "before" });
            text(a.output);
            throw new Error("boom");
            "#,
        )
        .await;
        assert!(!failed.is_success());
        assert!(failed.output().contains("echo:before"));
        assert!(failed.output().contains("Calls made (1):"));
        assert!(failed.output().contains("JS error: boom"));
    }
}
