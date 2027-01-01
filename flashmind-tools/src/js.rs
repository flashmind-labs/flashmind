//! Sandboxed JavaScript execution tool powered by QuickJS.
//!
//! Lets the model chain multiple dependent tool calls, filter large outputs,
//! and run small data transformations in a single turn. Scripts execute inside
//! an isolated QuickJS runtime with no filesystem, network, process, or timer
//! globals: every side effect passes through the live [`ToolRegistry`] (and its
//! [`ToolGate`](flashmind_types::tool::ToolGate), timeouts, and cancellation).

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use boa_ast::operations::{lexically_declared_names, var_declared_names};
use boa_interner::Interner;
use boa_parser::{Parser, Source as JsSource};
use flashmind_types::event::Source;
use flashmind_types::tool::{FileDiff, Tool, ToolContext, ToolRegistry, ToolResult};
use flashmind_types::{AgentLlmConfig, ContentPart, LlmProvider, ToolCall};
use rquickjs::{
    AsyncContext, AsyncRuntime, CatchResultExt, Ctx, Exception, Function, Persistent, Promise,
    function::Async,
};
use serde::Deserialize;
use serde_json::{Value as JsonValue, json};
use std::sync::mpsc::{SyncSender, TrySendError};
use tokio::sync::oneshot;
use tokio::sync::{RwLock, mpsc};
use tokio_util::sync::CancellationToken;

use crate::utils::truncate_utf8;

/// Default JavaScript CPU budget per call, excluding time spent awaiting tools.
pub const DEFAULT_JS_BUDGET: Duration = Duration::from_secs(30);
const MAX_HEAP_BYTES: usize = 64 * 1024 * 1024;
const IDLE_TIMEOUT: Duration = Duration::from_secs(30 * 60);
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

/// Refresh helpers and tool names before each call.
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
    const bindings = Object.create(null);
    const fn = new AsyncFunction("__capture", code);
    try {
      const value = await fn((name, get, set) => {
        bindings[name] = { get, set, configurable: true };
      });
      if (value !== undefined) {
        __emit(__format(value));
      }
    } catch (err) {
      if (err !== __EXIT__) {
        const message = String(err instanceof Error ? err.message : err);
        if (message.startsWith("could not load module")) return "module resolution is disabled";
        return message;
      }
    }
    for (const [name, descriptor] of Object.entries(bindings)) {
      try { descriptor.get(); } catch { continue; }
      Object.defineProperty(globalThis, name, descriptor);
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
    fn set(&mut self, key: String, value: Option<String>) -> Result<(), String> {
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

/// Sandboxed QuickJS tool that chains calls to registered agent tools.
pub struct JsTool {
    tools: Arc<RwLock<ToolRegistry>>,
    access: JsAccess,
    budget: Duration,
    idle_timeout: Duration,
    worker: Arc<Mutex<Option<SyncSender<Request>>>>,
    store: Arc<Mutex<JsStore>>,
}

impl JsTool {
    /// Create a full-access JS execution tool backed by a shared registry snapshot.
    pub fn new(tools: Arc<RwLock<ToolRegistry>>) -> Self {
        Self::with_access(tools, JsAccess::Full)
    }

    fn with_access(tools: Arc<RwLock<ToolRegistry>>, access: JsAccess) -> Self {
        Self {
            tools,
            access,
            budget: DEFAULT_JS_BUDGET,
            idle_timeout: IDLE_TIMEOUT,
            worker: Arc::default(),
            store: Arc::new(Mutex::new(JsStore::default())),
        }
    }

    /// Create a read-only JS execution tool restricted to read-only built-in tools.
    pub fn readonly(tools: Arc<RwLock<ToolRegistry>>) -> Self {
        let allowed = READONLY_TOOLS.iter().map(|s| (*s).to_owned()).collect();
        Self::with_access(tools, JsAccess::Allowlist(allowed))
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
        Self::with_access(tools, JsAccess::Allowlist(allowed))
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
    fn for_new_session(&self, child_tools: Option<&ToolRegistry>) -> Option<Arc<dyn Tool>> {
        let tools = match child_tools {
            Some(registry) => Arc::new(RwLock::new(registry.clone())),
            None => self.tools.clone(),
        };
        Some(Arc::new(
            Self::with_access(tools, self.access.clone()).with_budget(self.budget),
        ))
    }

    fn name(&self) -> &str {
        "js"
    }

    fn description(&self) -> &str {
        match &self.access {
            JsAccess::Full => {
                "Run a sandboxed JavaScript async script (QuickJS, top-level await works) that \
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
                 - Top-level bindings persist within a chat. reset() clears them after the call. \
                 They also expire after 30 min idle, heap exhaustion (64 MiB), cancellation or timeout. store() survives.\n\
                 - Sandboxed: no fs, network, process, timers, or require; all host access goes \
                 through `tools`."
            }
            JsAccess::Allowlist(_) => {
                "Run a sandboxed read-only JavaScript async script (QuickJS, top-level await \
                 works) that chains read-only tools and filters their results in one turn.\n\
                 - `await tools.<name>(args)` returns `{ ok, output }` for permitted read-only \
                 tools.\n\
                 - `text(...values)`, `console.log(...)`, or a top-level `return value` send \
                 output back to you.\n\
                 - `store(key, value)` / `load(key)` persist JSON values across `js` calls. \
                 `listTools()` lists permitted tools. Top-level bindings persist within a chat. reset() clears them after the call. \
                 They also expire after 30 min idle, heap exhaustion (64 MiB), cancellation or timeout. store() survives. `exit()` stops early."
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

    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        let args: JsArgs = ctx.parse_args(self.name())?;
        if args.code.trim().is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "`code` must be a non-empty JavaScript script",
            ));
        }

        let mut registry = self.tools.read().await.clone();
        // A script filters whole results. The limit applies to its own answer.
        registry.set_max_output_bytes(None);
        let access = self.access.clone();
        let store = Arc::clone(&self.store);
        let budget = self.budget;
        let script_cancel = ctx.child_token();

        let env = ScriptEnv {
            parent_call_id: ctx.tool_call_id.to_owned(),
            conversation: ctx.conversation(),
            registry,
            access,
            working_dir: RefCell::new(ctx.working_dir.cloned()),
            llm: ctx.llm.cloned(),
            provider: ctx.provider.clone(),
            progress_tx: ctx.progress_sender(),
            cancel: script_cancel.clone(),
            store,
            budget,
        };

        // Dropping the outer tool future must also stop the blocking worker.
        let _cancel_on_drop = script_cancel.drop_guard();
        let (reply, result) = oneshot::channel();
        let request = Request {
            env,
            code: args.code,
            handle: tokio::runtime::Handle::current(),
            reply,
        };
        if let Err(error) = self.submit(request) {
            return Ok(ToolResult::failure(ctx.tool_call_id, error));
        }
        let Ok(outcome) = result.await else {
            return Ok(ToolResult::failure(ctx.tool_call_id, "JS worker stopped"));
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

// Charge time spent polling the runtime. Pending tool I/O does not count,
// but JS running alongside another pending tool still has a deadline.
struct CpuBudget {
    remaining: Cell<Duration>,
    started: Cell<Instant>,
}

impl CpuBudget {
    fn is_expired(&self) -> bool {
        self.started.get().elapsed() >= self.remaining.get()
    }
}

struct ScriptEnv {
    parent_call_id: String,
    conversation: u64,
    registry: ToolRegistry,
    access: JsAccess,
    working_dir: RefCell<Option<PathBuf>>,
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
            let cut = truncate_utf8(&line, remaining);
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
        let result = ToolResult::success_with_diffs(tool_call_id, text, self.output.diffs)
            .with_sources(self.output.sources)
            .with_files(self.output.files);
        match self.output.working_dir {
            Some(dir) => result.with_working_dir(dir),
            None => result,
        }
    }
}

struct Request {
    env: ScriptEnv,
    code: String,
    handle: tokio::runtime::Handle,
    reply: oneshot::Sender<ScriptOutcome>,
}

impl JsTool {
    fn submit(&self, mut request: Request) -> Result<(), String> {
        let mut worker = self.worker.lock().map_err(|e| e.to_string())?;
        if let Some(sender) = worker.as_ref() {
            match sender.try_send(request) {
                Ok(()) => return Ok(()),
                Err(TrySendError::Full(_)) => return Err("JS session queue full".into()),
                Err(TrySendError::Disconnected(pending)) => request = pending,
            }
        }
        let (sender, receiver) = std::sync::mpsc::sync_channel(8);
        let idle_timeout = self.idle_timeout;
        let owner = Arc::downgrade(&self.worker);
        std::thread::Builder::new()
            .name("js-session".into())
            .spawn(move || {
                let mut session = None;
                loop {
                    let Request {
                        env,
                        code,
                        handle,
                        reply,
                    } = request;
                    if !reply.is_closed() {
                        let outcome = handle.block_on(run_script(env, code, &mut session));
                        let _ = reply.send(outcome);
                    }
                    request = match receiver.recv_timeout(idle_timeout) {
                        Ok(next) => next,
                        Err(_) => {
                            // A submit can race the idle deadline. Close the queue
                            // under the same lock only if it is still empty.
                            session = None;
                            let Some(owner) = owner.upgrade() else { break };
                            let Ok(mut worker) = owner.lock() else { break };
                            let Ok(next) = receiver.try_recv() else {
                                *worker = None;
                                break;
                            };
                            next
                        }
                    };
                }
            })
            .map_err(|e| e.to_string())?;
        *worker = Some(sender);
        Ok(())
    }
}

struct Host {
    reset: Cell<bool>,
    env: ScriptEnv,
    output: RefCell<ScriptOutput>,
    budget: CpuBudget,
    counter: Cell<usize>,
}

// Capture live lexical bindings, including declarations before an early return.
// The parser excludes nested scopes and handles destructuring and comments.
fn instrument(code: String) -> Result<String, String> {
    let mut interner = Interner::default();
    let body = Parser::new(JsSource::from_bytes(&code))
        .parse_function_body(&mut interner, false, true)
        .map_err(|e| e.to_string())?;
    let mut names = lexically_declared_names(&body);
    names.extend(var_declared_names(&body));
    names.sort_unstable_by_key(|name| name.get());
    names.dedup();
    let mut source = String::new();
    if body.strict() {
        source.push_str("'use strict';");
    }
    for symbol in names {
        let name = interner.resolve_expect(symbol).to_string();
        let arg = if name == "v" { "value" } else { "v" };
        source.push_str(&format!(
            "__capture('{name}',()=>{name},{arg}=>{name}={arg});"
        ));
    }
    source.push_str(&code);
    Ok(source)
}

struct Session {
    context: AsyncContext,
    runtime: AsyncRuntime,
    current: Rc<RefCell<std::rc::Weak<Host>>>,
}

impl Session {
    async fn new() -> rquickjs::Result<Self> {
        let runtime = AsyncRuntime::new()?;
        runtime.set_memory_limit(MAX_HEAP_BYTES).await;
        let current = Rc::new(RefCell::new(std::rc::Weak::<Host>::new()));
        let active = current.clone();
        runtime
            .set_interrupt_handler(Some(Box::new(move || {
                active
                    .borrow()
                    .upgrade()
                    .is_none_or(|h| h.env.cancel.is_cancelled() || h.budget.is_expired())
            })))
            .await;
        let context = AsyncContext::full(&runtime).await?;
        context
            .with(|ctx| install_host_functions(ctx, current.clone()))
            .await?;

        Ok(Self {
            runtime,
            context,
            current,
        })
    }

    async fn evaluate(&self, h: &Rc<Host>, code: String) -> Result<Option<String>, String> {
        *self.current.borrow_mut() = Rc::downgrade(h);
        let source = format!("{BOOTSTRAP_JS}({})", JsonValue::String(code));
        let promise = self
            .context
            .with(|ctx| {
                ctx.eval::<Promise, _>(source)
                    .catch(&ctx)
                    .map(|p| Persistent::save(&ctx, p))
                    .map_err(|e| e.to_string())
            })
            .await?;
        self.runtime.idle().await.map_err(|e| e.to_string())?;
        self.context
            .with(|ctx| {
                let p = promise.restore(&ctx).map_err(|e| e.to_string())?;
                p.result::<Option<String>>()
                    .ok_or("Unresolved promise with no remaining jobs")?
                    .catch(&ctx)
                    .map_err(|e| e.to_string())
            })
            .await
    }
}

// Saved tool functions must always resolve the current call's registry and gate.
fn install_host_functions(
    ctx: Ctx<'_>,
    current: Rc<RefCell<std::rc::Weak<Host>>>,
) -> rquickjs::Result<()> {
    let globals = ctx.globals();
    let host = move || current.borrow().upgrade().ok_or(rquickjs::Error::Unknown);
    globals.set(
        "__emit",
        Function::new(ctx.clone(), {
            let host = host.clone();
            move |line: String| {
                host()?.output.borrow_mut().push_line(line);
                Ok::<_, rquickjs::Error>(())
            }
        })?,
    )?;
    globals.set(
        "reset",
        Function::new(ctx.clone(), {
            let host = host.clone();
            move || {
                host()?.reset.set(true);
                Ok::<_, rquickjs::Error>(())
            }
        })?,
    )?;
    globals.set(
        "__store_set",
        Function::new(ctx.clone(), {
            let host = host.clone();
            move |ctx: Ctx<'_>, key: String, value: Option<String>| {
                host()?
                    .env
                    .store
                    .lock()
                    .map_err(|_| Exception::throw_message(&ctx, "Store lock poisoned"))?
                    .set(key, value)
                    .map_err(|e| Exception::throw_message(&ctx, &e))
            }
        })?,
    )?;
    globals.set(
        "__store_get",
        Function::new(ctx.clone(), {
            let host = host.clone();
            move |ctx: Ctx<'_>, key: String| {
                Ok::<_, rquickjs::Error>(
                    host()?
                        .env
                        .store
                        .lock()
                        .map_err(|_| Exception::throw_message(&ctx, "Store lock poisoned"))?
                        .get(&key),
                )
            }
        })?,
    )?;
    globals.set(
        "__tool_names_json",
        Function::new(ctx.clone(), {
            let host = host.clone();
            move || {
                let mut names = BTreeSet::new();
                for (name, _) in host()?.env.callable_tools() {
                    names.insert(sanitize_identifier(&name));
                    names.insert(name);
                }
                Ok::<_, rquickjs::Error>(json!(names).to_string())
            }
        })?,
    )?;
    globals.set(
        "__list_tools_json",
        Function::new(ctx.clone(), {
            let host = host.clone();
            move || {
                let items: Vec<_> = host()?
                    .env
                    .callable_tools()
                    .into_iter()
                    .map(|(name, description)| json!({"name":name,"description":description}))
                    .collect();
                Ok::<_, rquickjs::Error>(JsonValue::Array(items).to_string())
            }
        })?,
    )?;
    globals.set(
        "__call_tool",
        Function::new(
            ctx.clone(),
            Async(move |name: String, kind: String, payload: String| {
                let h = host();
                async move {
                    let h = h?;
                    let (ok, output) = execute_nested_tool(&h, &name, &kind, &payload)
                        .await
                        .unwrap_or_else(|e| (false, e));
                    Ok::<_, rquickjs::Error>(json!({"ok":ok,"output":output}).to_string())
                }
            }),
        )?,
    )
}

async fn run_script(env: ScriptEnv, code: String, session: &mut Option<Session>) -> ScriptOutcome {
    let h = Rc::new(Host {
        budget: CpuBudget {
            remaining: Cell::new(env.budget),
            started: Cell::new(Instant::now()),
        },
        env,
        reset: Cell::new(false),
        output: RefCell::default(),
        counter: Cell::new(0),
    });
    let code = match instrument(code) {
        Ok(code) => code,
        Err(error) => {
            return ScriptOutcome {
                output: ScriptOutput::default(),
                error: Some(error),
            };
        }
    };
    let result = {
        let eval = async {
            if session.is_none() {
                *session = Some(Session::new().await.map_err(|e| e.to_string())?);
            }
            session
                .as_ref()
                .ok_or("Missing session")?
                .evaluate(&h, code)
                .await
        };
        let mut eval = std::pin::pin!(eval);
        let timed = std::future::poll_fn(|cx| {
            let budget = &h.budget;
            budget.started.set(Instant::now());
            let result = eval.as_mut().poll(cx);
            if result.is_pending() {
                budget.remaining.set(
                    budget
                        .remaining
                        .get()
                        .saturating_sub(budget.started.get().elapsed()),
                );
            }
            result
        });
        tokio::select! {
            _ = h.env.cancel.cancelled() => Err("Script cancelled".to_owned()),
            result = timed => result,
        }
    };
    let mut error = result.unwrap_or_else(|e| {
        h.reset.set(true);
        Some(e)
    });
    if h.env.cancel.is_cancelled() {
        h.reset.set(true);
        error = Some("Script cancelled".into());
    } else if h.budget.is_expired() {
        h.reset.set(true);
        error = Some("Script timed out".into());
    }
    if h.reset.get() || error.as_deref() == Some("out of memory") {
        *session = None;
    }
    ScriptOutcome {
        output: h.output.take(),
        error,
    }
}

/// Call a registered tool for the script. Gives whether it succeeded and its
/// output, or an error when the call was not made.
async fn execute_nested_tool(
    host: &Host,
    requested: &str,
    kind: &str,
    payload: &str,
) -> Result<(bool, String), String> {
    let env = &host.env;
    if env.cancel.is_cancelled() {
        return Err("Script cancelled".to_owned());
    }
    let canonical = env
        .resolve_tool_name(requested)
        .ok_or_else(|| format!("Unknown tool: '{requested}'"))?;
    if BLOCKED_TOOLS.contains(&canonical.as_str()) {
        return Err(format!(
            "Recursive call to '{canonical}' is not allowed inside js"
        ));
    }
    if !env.allows(&canonical) {
        return Err(format!(
            "Tool '{canonical}' is not permitted in read-only js mode"
        ));
    }
    let index = host.counter.get() + 1;
    host.counter.set(index);
    if index > MAX_TOOL_CALLS {
        return Err(format!(
            "Exceeded maximum nested tool calls per js script ({MAX_TOOL_CALLS})"
        ));
    }
    let arguments = parse_nested_args(&canonical, requested, kind, payload)?;

    let sub_call = ToolCall {
        id: format!("{}:js:{index}", env.parent_call_id),
        name: canonical.clone(),
        arguments,
    };
    let summary = truncate_chars(&env.registry.humanize(&sub_call), 100);

    if let Some(tx) = &env.progress_tx {
        let _ = tx.send(format!("[js #{index}] {canonical}: {summary}"));
    }

    let current_dir = env.working_dir.borrow().clone();
    let mut nested_ctx = ToolContext::new(
        &sub_call.id,
        sub_call.arguments.clone(),
        current_dir.as_ref(),
        &env.cancel,
    )
    .with_conversation(env.conversation);
    if let Some(llm) = &env.llm {
        nested_ctx = nested_ctx.with_llm(llm);
    }
    if let Some(provider) = &env.provider {
        nested_ctx = nested_ctx.with_provider(Arc::clone(provider));
    }
    if let Some(tx) = &env.progress_tx {
        nested_ctx = nested_ctx.with_progress(tx.clone());
    }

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

    let mut out = host.output.borrow_mut();
    out.calls.push(CallRecord {
        name: canonical,
        summary,
        ok,
    });
    out.diffs.extend(result.diffs().iter().cloned());
    out.sources.extend(result.sources().iter().cloned());
    out.files.extend(result.files().iter().cloned());
    if let Some(new_dir) = result.working_dir() {
        *env.working_dir.borrow_mut() = Some(new_dir.to_path_buf());
        out.working_dir = Some(new_dir.to_path_buf());
    }

    Ok((ok, text))
}

fn parse_nested_args(
    canonical: &str,
    requested: &str,
    kind: &str,
    payload: &str,
) -> Result<JsonValue, String> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use flashmind_types::tool::{GateDecision, ToolGate};
    use std::sync::atomic::{AtomicUsize, Ordering};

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
    async fn scripts_get_whole_results_and_a_long_answer_keeps_its_error() {
        let shared = make_registry();
        let mut registry = shared.read().await.clone();
        registry.register(Arc::new(JsTool::new(shared.clone())));
        registry.set_max_output_bytes(Some(4096));
        *shared.write().await = registry.clone();
        let call = ToolCall {
            id: "call".into(),
            name: "js".into(),
            arguments: json!({"code": "const r = await tools.echo({ msg: 'x'.repeat(100000) }); text(r.output.length); text(r.output); throw new Error('example failure');"}),
        };
        let result = registry
            .execute(&call, None, &CancellationToken::new())
            .await;
        let output = result.output();
        assert!(!result.is_success());
        assert!(output.starts_with("100005\n"));
        assert!(output.contains("example failure"), "{output}");
        assert!(output.contains("saved to "), "{output}");
        assert!(output.len() < 5000, "{}", output.len());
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
    async fn bindings_survive_calls_and_reset_preserves_store() {
        let tool = JsTool::new(make_registry());
        let init = run_js(
            &tool,
            r#"
          const {output} = await tools.echo({msg:"saved"});
          let n = 0;
          function next() { return ++n; }
          const data = new Map([[output, 40]]);
          store("backup", 17);
          return next();
        "#,
        )
        .await;
        assert!(init.is_success(), "{}", init.output());
        let read = run_js(&tool, "return data.get(output) + next();").await;
        assert_eq!(read.output(), "42");
        assert!(!run_js(&tool, "throw new Error('test');").await.is_success());
        assert_eq!(run_js(&tool, "return n;").await.output(), "2");
        assert!(run_js(&tool, "reset()").await.is_success());
        assert_eq!(
            run_js(&tool, "return typeof data + load('backup')")
                .await
                .output(),
            "undefined17"
        );
    }

    #[tokio::test]
    async fn idle_worker_exits_and_next_call_restores_only_store() {
        let mut tool = JsTool::new(make_registry());
        tool.idle_timeout = Duration::ZERO;
        assert!(
            run_js(&tool, "const value = 7; store('saved', value)")
                .await
                .is_success()
        );
        tokio::time::timeout(Duration::from_secs(2), async {
            while tool.worker.lock().expect("worker lock").is_some() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("idle worker must exit");
        let read = run_js(&tool, "return typeof value + load('saved')").await;
        assert_eq!(read.output(), "undefined7");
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
        let tool = JsTool::new(reg.clone());
        assert!(
            run_js(&tool, "const saved = tools.echo;")
                .await
                .is_success()
        );
        reg.write()
            .await
            .set_gate(Arc::clone(&gate) as Arc<dyn ToolGate>);

        let res = run_js(
            &tool,
            r#"
            const denied = await saved({ msg: "nope" });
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
        assert!(
            run_js(&tool, "const marker = 1; store('test', 2)")
                .await
                .is_success()
        );
        let buffer = run_js(
            &tool,
            "return new ArrayBuffer(64 * 1024 * 1024 + 1).byteLength;",
        )
        .await;
        assert!(!buffer.is_success());
        assert_eq!(
            run_js(&tool, "return typeof marker + load('test')")
                .await
                .output(),
            "undefined2",
            "{}",
            buffer.output()
        );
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
