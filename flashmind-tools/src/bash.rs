//! Shell command execution with an optional timeout.
//!
//! # Security
//!
//! - Commands are subject to [`ForbiddenCmd`](flashmind_types::tool::ForbiddenCmd) patterns checked by the tool registry
//! - A short list of destructive commands (force pushes, `pkill`, cloud deletes, recursive
//!   deletes outside the working directory) needs the user's confirmation; see `check_command`
//! - Unix commands run in a new process group; Linux cleanup also follows descendants that create separate sessions
//! - Commands have no timeout unless `timeout_secs` is supplied

use anyhow::Context;
use async_trait::async_trait;
use metrics;
use regex::Regex;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt::{self, Debug, Formatter};
#[cfg(target_os = "linux")]
use std::fs::File;
use std::future::pending;
use std::io;
use std::io::ErrorKind;
#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::process::{Child, Command};

use crate::process_group::ProcessGroup;
use crate::protected::ProtectedPaths;
use flashmind_types::MIN_SECRET_REDACT_LEN;
use flashmind_types::tool::{CommandAllowList, InterruptPayload, ToolContext};
use flashmind_types::tool::{Tool, ToolResult};

fn spawn_shell(mut configure: impl FnMut(&mut Command)) -> io::Result<Child> {
    let mut spawn = |shell| {
        let mut cmd = Command::new(shell);
        configure(&mut cmd);
        cmd.spawn()
    };
    spawn("bash").or_else(|error| {
        if error.kind() == ErrorKind::NotFound {
            spawn("sh")
        } else {
            Err(error)
        }
    })
}

/// Kill an unfinished command and its descendants when execution is dropped.
struct ChildGuard {
    pid: Option<u32>,
}

impl ChildGuard {
    fn new(child: &Child) -> Self {
        Self { pid: child.id() }
    }

    /// The command has been reaped. Returns its pid, which names the process
    /// group it started, so the caller decides what to do with leftovers.
    fn completed(&mut self) -> Option<u32> {
        self.pid.take()
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(pid) = self.pid {
            let Ok(pid) = libc::pid_t::try_from(pid) else {
                tracing::warn!("command pid exceeds the platform process id range");
                return;
            };
            // Descendants can create their own sessions, escaping the root's
            // process group. Find them before killing their parents.
            #[cfg(target_os = "linux")]
            kill_tree(&[pid]);
            // SAFETY: The positive child pid identifies the process group
            // created by setsid; negating it addresses that group only.
            let result = unsafe { libc::kill(-pid, libc::SIGKILL) };
            if result == -1 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() != Some(libc::ESRCH) {
                    tracing::warn!(%error, "failed to kill command process group");
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) struct ProcessHandle {
    pid: libc::pid_t,
    descriptor: OwnedFd,
    directory: File,
}

#[cfg(target_os = "linux")]
impl ProcessHandle {
    pub(crate) fn open(pid: libc::pid_t) -> io::Result<Self> {
        // SAFETY: pidfd_open accepts a positive process id and zero flags.
        let descriptor = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
        if descriptor == -1 {
            return Err(io::Error::last_os_error());
        }
        let descriptor = i32::try_from(descriptor).map_err(io::Error::other)?;
        // SAFETY: The successful syscall returned a fresh descriptor, and
        // ownership is transferred into OwnedFd exactly once.
        let descriptor = unsafe { OwnedFd::from_raw_fd(descriptor) };
        let directory = File::open(format!("/proc/{pid}"))?;
        let mut state = libc::pollfd {
            fd: descriptor.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: state is one initialized pollfd and its owned descriptor
        // remains open. The zero timeout only queries readiness.
        match unsafe { libc::poll(&mut state, 1, 0) } {
            -1 => return Err(io::Error::last_os_error()),
            0 => {}
            _ => return Err(io::Error::from_raw_os_error(libc::ESRCH)),
        }
        // If the old process exited and its pid was reused before opening
        // /proc, the pidfd is readable above. Pinning the live process's
        // directory keeps subsequent inspection independent of numeric reuse.
        Ok(Self {
            pid,
            descriptor,
            directory,
        })
    }

    fn proc_path(&self) -> PathBuf {
        PathBuf::from(format!("/proc/self/fd/{}", self.directory.as_raw_fd()))
    }

    fn signal(&self, signal: libc::c_int) {
        // SAFETY: The owned pidfd remains open and identifies this process
        // even if its numeric pid is subsequently reused. Null siginfo and
        // zero flags request an ordinary signal.
        let result = unsafe {
            libc::syscall(
                libc::SYS_pidfd_send_signal,
                self.descriptor.as_raw_fd(),
                signal,
                std::ptr::null::<libc::siginfo_t>(),
                0,
            )
        };
        if result == -1 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::ESRCH) {
                tracing::warn!(%error, signal, "failed to signal command descendant");
            }
        }
    }

    fn is_child_of(&self, parent: libc::pid_t) -> io::Result<bool> {
        let stat = std::fs::read_to_string(self.proc_path().join("stat"))?;
        Ok(parse_stat(&stat).is_some_and(|(_, ppid, _)| ppid == parent))
    }

    /// The process group of the pinned process.
    pub(crate) fn pgrp(&self) -> io::Result<libc::pid_t> {
        let stat = std::fs::read_to_string(self.proc_path().join("stat"))?;
        parse_stat(&stat)
            .map(|(.., pgrp)| pgrp)
            .ok_or_else(|| io::Error::other("malformed process stat"))
    }
}

#[cfg(target_os = "linux")]
impl AsRawFd for ProcessHandle {
    fn as_raw_fd(&self) -> std::os::fd::RawFd {
        self.descriptor.as_raw_fd()
    }
}

/// The state letter, parent and process group of a `/proc/<pid>/stat` line. The
/// command name may hold parentheses, so the fields follow the last `)`.
#[cfg(target_os = "linux")]
pub(crate) fn parse_stat(stat: &str) -> Option<(char, libc::pid_t, libc::pid_t)> {
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace();
    let state = fields.next()?.chars().next()?;
    let ppid = fields.next()?.parse().ok()?;
    let pgrp = fields.next()?.parse().ok()?;
    Some((state, ppid, pgrp))
}

#[cfg(target_os = "linux")]
pub(crate) fn process_disappeared(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::NotFound || error.raw_os_error() == Some(libc::ESRCH)
}

/// Stop `roots` and everything descended from them, then kill them all.
/// The roots may be reaped already, as when they are the leftovers of a
/// command whose shell has exited.
#[cfg(target_os = "linux")]
pub(crate) fn kill_tree(roots: &[libc::pid_t]) {
    // Bound synchronous Drop work and retained descriptors. The process-group
    // fallback still runs if the tree cannot be completely inspected.
    // Daemons already reparented before cancellation are outside this tree.
    const MAX_PROCESSES: usize = 4096;
    let mut processes = Vec::new();
    for &pid in roots {
        match ProcessHandle::open(pid) {
            Ok(root) => {
                root.signal(libc::SIGSTOP);
                processes.push(root);
            }
            Err(error) => {
                if !process_disappeared(&error) {
                    tracing::warn!(%error, "failed to inspect command descendants");
                }
            }
        }
    }
    let mut next = 0;
    let inspection = (|| -> io::Result<()> {
        while next < processes.len() {
            let parent = processes[next].pid;
            // Forks from any thread belong to that thread's children list.
            let threads = match std::fs::read_dir(processes[next].proc_path().join("task")) {
                Ok(threads) => threads,
                Err(error) if process_disappeared(&error) => {
                    next += 1;
                    continue;
                }
                Err(error) => return Err(error),
            };
            for thread in threads {
                let children = match std::fs::read_to_string(thread?.path().join("children")) {
                    Ok(children) => children,
                    Err(error) if process_disappeared(&error) => continue,
                    Err(error) => return Err(error),
                };
                for pid in children.split_whitespace() {
                    if processes.len() == MAX_PROCESSES {
                        return Err(io::Error::other("command descendant limit reached"));
                    }
                    let pid = pid.parse::<libc::pid_t>().map_err(io::Error::other)?;
                    let child = match ProcessHandle::open(pid) {
                        Ok(child) => child,
                        Err(error) if process_disappeared(&error) => continue,
                        Err(error) => return Err(error),
                    };
                    match child.is_child_of(parent) {
                        Ok(true) => {
                            child.signal(libc::SIGSTOP);
                            processes.push(child);
                        }
                        Ok(false) => {}
                        Err(error) if process_disappeared(&error) => {}
                        Err(error) => return Err(error),
                    }
                }
            }
            next += 1;
        }
        Ok(())
    })();
    if let Err(error) = inspection
        && !process_disappeared(&error)
    {
        tracing::warn!(%error, "could not inspect all command descendants");
    }
    for process in processes.into_iter().rev() {
        process.signal(libc::SIGKILL);
    }
}

fn record_exec(start: Instant) {
    metrics::counter!("tools.exec.calls").increment(1);
    metrics::histogram!("tools.exec.duration_seconds").record(start.elapsed().as_secs_f64());
}

/// Observe a redacted output line and decide whether the foreground result retains it.
pub(crate) type OutputHandler = dyn Fn(&str) -> bool + Send + Sync;

/// Read one stream of a command into `output` until it closes.
async fn capture_output<R: AsyncRead + Unpin>(
    pipe: Option<R>,
    stream: Stream,
    ctx: &ToolContext<'_>,
    secrets: &[String],
    output: &Mutex<Output>,
    handler: Option<&OutputHandler>,
) -> io::Result<()> {
    // Read past the cut by the longest secret so one that starts before the
    // cut is still whole when it is redacted.
    let read_limit = MAX_LINE_BYTES + secrets.iter().map(String::len).max().unwrap_or(0);
    if let Some(pipe) = pipe {
        let mut reader = BufReader::new(pipe);
        let mut bytes = Vec::new();
        while let Some((line, cut)) = next_line(&mut reader, &mut bytes, read_limit).await? {
            let mut line = redact_secrets(&line, secrets);
            if cut || line.len() > MAX_LINE_BYTES {
                line.truncate(line.floor_char_boundary(MAX_LINE_BYTES));
                line.push_str(" [line cut]");
            }
            let visible = crate::utils::strip_ansi(&line);
            let retain = handler.is_none_or(|handler| handler(&visible));
            lock(output).push(stream, retain, line, &visible);
            ctx.progress(&visible);
        }
    }
    Ok(())
}

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

/// The most bytes of one output line kept; the rest of the line is dropped.
const MAX_LINE_BYTES: usize = 4 * 1024;
/// The most bytes kept from the start, and from the end, of one stream.
const CAPTURE_BYTES: usize = 12 * 1024;
/// The most lines kept from the start, and from the end, of one stream.
const CAPTURE_LINES: usize = 100;
/// The most bytes of a command's complete output kept for the file that
/// holds it when its result leaves lines out.
const FULL_OUTPUT_BYTES: usize = 8 * 1024 * 1024;

/// The marker that stands for lines left out of a result.
fn omitted_marker(lines: usize) -> String {
    let unit = if lines == 1 { "line" } else { "lines" };
    format!("[{lines} {unit} omitted]")
}

#[derive(Clone, Copy)]
enum Stream {
    Stdout,
    Stderr,
}

/// What a command has printed so far. Both streams write into one value so
/// the result can be built at any time, including when the command is
/// killed at its timeout.
#[derive(Default)]
struct Output {
    stdout: Capture,
    stderr: Capture,
    /// Set when the caller limited the result with head or tail.
    preview: Option<Capture>,
    /// Every visible line in the order it arrived, for the output file.
    full: String,
    full_cut: bool,
}

impl Output {
    fn push(&mut self, stream: Stream, retain: bool, line: String, visible: &str) {
        if !retain {
            *self.capture(stream) = Capture::default();
            self.full.clear();
            self.full_cut = false;
            return;
        }
        if self.full.len() + visible.len() < FULL_OUTPUT_BYTES {
            self.full.push_str(visible);
            self.full.push('\n');
        } else {
            self.full_cut = true;
        }
        match &mut self.preview {
            Some(preview) => preview.push(visible.to_owned()),
            None => self.capture(stream).push(line),
        }
    }

    fn capture(&mut self, stream: Stream) -> &mut Capture {
        match stream {
            Stream::Stdout => &mut self.stdout,
            Stream::Stderr => &mut self.stderr,
        }
    }

    /// The text for the result, and the complete output when the text
    /// leaves lines out.
    fn take(&mut self) -> (String, Option<String>) {
        let (text, omitted) = match self.preview.take() {
            Some(preview) => {
                let omitted = preview.omitted > 0;
                (preview.finish(), omitted)
            }
            None => {
                let stdout = std::mem::take(&mut self.stdout);
                let stderr = std::mem::take(&mut self.stderr);
                let omitted = stdout.omitted > 0 || stderr.omitted > 0;
                let (stdout, stderr) = (stdout.finish(), stderr.finish());
                let text = if stderr.is_empty() {
                    stdout
                } else {
                    format!("{stdout}\n[stderr]\n{stderr}")
                };
                (text, omitted)
            }
        };
        let mut full = std::mem::take(&mut self.full);
        if std::mem::take(&mut self.full_cut) {
            full.push_str("[output past 8 MiB was not kept]\n");
        }
        (text, omitted.then_some(full))
    }
}

/// Reads the next line of `reader` without its line ending, keeping at
/// most `limit` bytes of it, so output without newlines cannot grow without
/// end. Invalid UTF-8 is replaced. Gives the line and whether it was cut;
/// none at the end of the output.
async fn next_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    bytes: &mut Vec<u8>,
    limit: usize,
) -> io::Result<Option<(String, bool)>> {
    bytes.clear();
    let mut cut = false;
    let mut read = false;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            break;
        }
        read = true;
        let newline = available.iter().position(|&byte| byte == b'\n');
        let chunk = &available[..newline.unwrap_or(available.len())];
        let room = limit.saturating_sub(bytes.len());
        bytes.extend_from_slice(&chunk[..chunk.len().min(room)]);
        cut |= chunk.len() > room;
        let used = newline.map_or(available.len(), |index| index + 1);
        reader.consume(used);
        if newline.is_some() {
            break;
        }
    }
    if !read {
        return Ok(None);
    }
    if bytes.last() == Some(&b'\r') {
        bytes.pop();
    }
    Ok(Some((String::from_utf8_lossy(bytes).into_owned(), cut)))
}

/// The output of one stream a command keeps for its result: its start and
/// its end, each bounded, so a command that prints without end cannot fill
/// memory and the model still sees how it finished.
struct Capture {
    /// The most lines kept from the start and from the end.
    head_limit: usize,
    tail_limit: usize,
    /// The most bytes kept from each of them.
    byte_limit: usize,
    head: String,
    head_lines: usize,
    head_full: bool,
    tail: VecDeque<String>,
    tail_bytes: usize,
    omitted: usize,
}

impl Default for Capture {
    fn default() -> Self {
        Self::new(CAPTURE_LINES, CAPTURE_LINES, CAPTURE_BYTES)
    }
}

impl Capture {
    fn new(head_limit: usize, tail_limit: usize, byte_limit: usize) -> Self {
        Self {
            head_limit,
            tail_limit,
            byte_limit,
            head: String::new(),
            head_lines: 0,
            head_full: false,
            tail: VecDeque::new(),
            tail_bytes: 0,
            omitted: 0,
        }
    }

    fn push(&mut self, line: String) {
        if !self.head_full
            && self.head_lines < self.head_limit
            && self.head.len() + line.len() < self.byte_limit
        {
            self.head.push_str(&line);
            self.head.push('\n');
            self.head_lines += 1;
            return;
        }
        self.head_full = true;
        self.tail_bytes += line.len() + 1;
        self.tail.push_back(line);
        while self.tail_bytes > self.byte_limit || self.tail.len() > self.tail_limit {
            let Some(dropped) = self.tail.pop_front() else {
                break;
            };
            self.tail_bytes -= dropped.len() + 1;
            self.omitted += 1;
        }
    }

    fn finish(self) -> String {
        let mut output = self.head;
        if self.omitted > 0 {
            output.push_str(&omitted_marker(self.omitted));
            output.push('\n');
        }
        for line in self.tail {
            output.push_str(&line);
            output.push('\n');
        }
        output
    }
}

const MAX_TIMEOUT_SECS: u64 = 1800;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BashArgs {
    command: String,
    #[serde(default)]
    timeout_secs: Option<u64>,
    #[serde(default)]
    tail: Option<usize>,
    #[serde(default)]
    head: Option<usize>,
    #[serde(default)]
    confirmed: bool,
}

// ---------------------------------------------------------------------------
// CommandApproval — typed interrupt payload for command permission prompts
// ---------------------------------------------------------------------------

/// Interrupt payload emitted when a command is not pre-approved.
///
/// The CLI downcasts this to show the approval prompt; after the user
/// approves, the LLM re-calls `exec` and the exact command passes the allowlist.
pub struct CommandApproval {
    pub command: String,
    allowlist: Arc<dyn CommandAllowList>,
    /// Why the command needs confirmation beyond not being allowed yet.
    reason: Option<String>,
}

impl Debug for CommandApproval {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandApproval")
            .field("command", &self.command)
            .finish_non_exhaustive()
    }
}

impl CommandApproval {
    pub(crate) fn new(command: String, allowlist: Arc<dyn CommandAllowList>) -> Self {
        Self {
            command,
            allowlist,
            reason: None,
        }
    }

    /// Approve this exact command for the current session.
    pub fn approve_for_session(&self) {
        self.allowlist
            .add_session_pattern(&glob::Pattern::escape(&self.command));
    }
}

impl BashTool {
    /// Whether `command`, run in `working_dir`, may run now. `None` lets it
    /// run; otherwise the result stands for the call.
    ///
    /// Forbidden commands always fail. With an allowlist, a command it does
    /// not allow returns a [`CommandApproval`] interrupt for the host to ask
    /// the user. Without one, every command runs, except the few that
    /// [`ProtectedPaths::confirmation_reason`] lists, which fail with a
    /// message the model can act on until it calls again with `confirmed`.
    /// They fail instead of interrupting because a host without an allowlist
    /// has nobody to approve them: an interrupt only ends the turn, and an
    /// unattended run (one-shot, scheduled, ACP or a subagent) would stop
    /// without saying why. `confirmed` keeps exec open for an action the user
    /// asked for; it does not bypass an allowlist.
    pub(crate) fn check_command(
        &self,
        call_id: &str,
        command: &str,
        working_dir: &Path,
        confirmed: bool,
    ) -> Option<ToolResult> {
        for rule in &self.forbidden_cmds {
            let Ok(re) = Regex::new(&rule.command) else {
                tracing::warn!(rule = %rule.command, "forbidden command rule is not a valid regex");
                return Some(ToolResult::failure(
                    call_id,
                    format!(
                        "Not run: the forbidden command rule `{}` ({}) is not a valid regex, so no \
                         command can be checked against it. Ask the user to correct the rule.",
                        rule.command, rule.reason
                    ),
                ));
            };
            if re.is_match(command) {
                tracing::warn!(reason = %rule.reason, "forbidden command blocked");
                return Some(ToolResult::failure(
                    call_id,
                    format!("Forbidden: {}", rule.reason),
                ));
            }
        }
        let reason = self.protected.confirmation_reason(command, working_dir);
        match &self.allowlist {
            Some(allowlist) if !allowlist.is_allowed(command) => {
                let approval = CommandApproval::new(command.to_owned(), allowlist.clone());
                Some(ToolResult::interrupt(
                    call_id,
                    Arc::new(CommandApproval { reason, ..approval }),
                ))
            }
            Some(_) => None,
            None if confirmed => None,
            None => reason.map(|reason| {
                tracing::warn!(%reason, "command needs confirmation");
                ToolResult::failure(
                    call_id,
                    format!(
                        "Not run: this command {reason}. Run it only if the user explicitly asked for \
                        this exact action; then call exec again with confirmed: true. Otherwise ask the user."
                    ),
                )
            }),
        }
    }
}

impl InterruptPayload for CommandApproval {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn display_output(&self) -> String {
        match &self.reason {
            Some(reason) => format!(
                "Command '{}' requires approval because it {reason}. The user will be prompted.",
                self.command
            ),
            None => format!(
                "Command '{}' requires approval. The user will be prompted.",
                self.command
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// BashTool
// ---------------------------------------------------------------------------

/// Persistent environment variable deltas across shell commands in one session.
#[derive(Clone, Default)]
pub struct ShellEnv {
    state: Arc<Mutex<ShellEnvState>>,
}

#[derive(Default)]
struct ShellEnvState {
    overrides: BTreeMap<String, String>,
    unsets: BTreeSet<String>,
}

const MAX_PERSISTED_ENV_VARS: usize = 256;
const MAX_PERSISTED_ENV_VALUE_BYTES: usize = 16 * 1024;

impl ShellEnv {
    /// Start commands without the variables `names`, such as the host's own
    /// API keys. A command that exports one makes it visible again.
    pub fn hiding(names: impl IntoIterator<Item = impl Into<String>>) -> Self {
        let env = Self::default();
        lock(&env.state).unsets = names.into_iter().map(Into::into).collect();
        env
    }

    /// Snapshot the effective starting environment for a spawned command and
    /// apply persisted overrides/unsets to `cmd`.
    fn prepare(&self, cmd: &mut Command, defaults: &[(&str, &str)]) -> HashMap<String, String> {
        let mut effective: HashMap<String, String> = std::env::vars().collect();
        for &(key, value) in defaults {
            cmd.env(key, value);
            effective.insert(key.to_owned(), value.to_owned());
        }
        let state = lock(&self.state);
        for key in &state.unsets {
            cmd.env_remove(key);
            effective.remove(key);
        }
        for (key, value) in &state.overrides {
            cmd.env(key, value);
            effective.insert(key.clone(), value.clone());
        }
        effective
    }

    /// Update persisted deltas from a NUL-separated `env -0` snapshot captured
    /// after a successful command.
    fn apply_snapshot(&self, before: &HashMap<String, String>, raw: &[u8]) {
        if raw.is_empty() {
            return;
        }
        let mut after: HashMap<String, String> = HashMap::new();
        for entry in raw.split(|&b| b == 0) {
            if entry.is_empty() {
                continue;
            }
            let Ok(text) = std::str::from_utf8(entry) else {
                continue;
            };
            let Some((key, value)) = text.split_once('=') else {
                continue;
            };
            if is_volatile_env_var(key) || value.len() > MAX_PERSISTED_ENV_VALUE_BYTES {
                continue;
            }
            after.insert(key.to_owned(), value.to_owned());
        }
        if after.is_empty() {
            return;
        }
        let mut state = lock(&self.state);
        for (key, value) in &after {
            if before.get(key) != Some(value) {
                state.unsets.remove(key);
                if state.overrides.contains_key(key)
                    || state.overrides.len() < MAX_PERSISTED_ENV_VARS
                {
                    state.overrides.insert(key.clone(), value.clone());
                }
            }
        }
        for key in before.keys() {
            if !is_volatile_env_var(key) && !after.contains_key(key) {
                state.overrides.remove(key);
                if state.unsets.len() < MAX_PERSISTED_ENV_VARS {
                    state.unsets.insert(key.clone());
                }
            }
        }
    }
}

fn is_volatile_env_var(key: &str) -> bool {
    matches!(
        key,
        "_" | "PWD"
            | "OLDPWD"
            | "SHLVL"
            | "RANDOM"
            | "LINENO"
            | "SECONDS"
            | "PPID"
            | "EUID"
            | "UID"
            | "GROUPS"
            | "BASH_COMMAND"
            | "BASH_EXECUTION_STRING"
            | "BASH_LINENO"
            | "BASH_SOURCE"
            | "FUNCNAME"
            | "PIPESTATUS"
            | "__FLSH_CWD_FILE"
            | "__FLSH_ENV_FILE"
            | "__flsh_rc"
    )
}

/// Shell command execution tool.
pub struct BashTool {
    pub protected: Arc<ProtectedPaths>,
    pub secrets: Vec<String>,
    pub forbidden_cmds: Vec<flashmind_types::tool::ForbiddenCmd>,
    pub allowlist: Option<Arc<dyn CommandAllowList>>,
    pub env: ShellEnv,
}

fn redact_secrets(output: &str, secrets: &[String]) -> String {
    let mut result = output.to_string();
    for secret in secrets {
        if secret.len() >= MIN_SECRET_REDACT_LEN {
            result = result.replace(secret.as_str(), "[REDACTED]");
        }
    }
    result
}

pub(crate) fn strip_redundant_cd<'a>(mut command: &'a str, working_dir: &Path) -> &'a str {
    // Only inspect a leading cd with a literal argument. Later commands may
    // run in a different directory, and shell expansions need shell context.
    static CD_PREFIX: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r#"^[ \t\n]*cd[ \t]+(?:--[ \t]+)?(?P<path>'[^']*'|"[^"$`\\]*"|[^\s;&|<>()'"\\$`*?\[\]{}~]+)[ \t]*(?P<separator>&&|;|\n|$)"#,
        )
        .expect("The literal cd prefix regex is valid.")
    });
    while let Some(captures) = CD_PREFIX.captures(command) {
        let path = &captures["path"];
        let path = if path.starts_with(['\'', '"']) {
            &path[1..path.len() - 1]
        } else {
            path
        };
        // Empty arguments and '-' have special shell behavior.
        if path.is_empty() || path.starts_with('-') || working_dir.join(path) != working_dir {
            break;
        }
        let Some(separator) = captures.name("separator") else {
            break;
        };
        let remainder = command[separator.end()..].trim_start_matches([' ', '\t', '\n']);
        // Leave case terminators and incomplete conditional commands alone.
        if (separator.as_str() == ";" && remainder.starts_with([';', '&']))
            || (separator.as_str() == "&&" && remainder.is_empty())
        {
            break;
        }
        command = remainder;
        if command.is_empty() {
            return ":";
        }
    }
    command
}

/// The directory a command runs in.
pub(crate) struct CommandDir {
    pub(crate) path: PathBuf,
    /// The session's working directory, when it no longer exists and the
    /// command runs in `path` instead.
    removed: Option<PathBuf>,
}

impl CommandDir {
    /// The session's working directory, or the process's without one. A
    /// session directory that was removed, such as a worktree the agent
    /// deleted while working in it, gives way to the nearest directory above
    /// it that still exists. A `.worktrees` directory gives way in turn to
    /// the repository that holds it.
    pub(crate) fn resolve(working_dir: Option<&PathBuf>) -> anyhow::Result<Self> {
        let Some(dir) = working_dir else {
            let path =
                std::env::current_dir().context("failed to determine command working directory")?;
            return Ok(Self {
                path,
                removed: None,
            });
        };
        if dir.is_dir() {
            return Ok(Self {
                path: dir.clone(),
                removed: None,
            });
        }
        let Some(mut path) = dir.ancestors().skip(1).find(|path| path.is_dir()) else {
            // Nothing to fall back to; spawning names the missing directory.
            return Ok(Self {
                path: dir.clone(),
                removed: None,
            });
        };
        if path.file_name().is_some_and(|name| name == ".worktrees")
            && let Some(parent) = path.parent()
        {
            path = parent;
        }
        Ok(Self {
            path: path.to_path_buf(),
            removed: Some(dir.clone()),
        })
    }

    /// Tell the model about a fallback directory at the start of `result`,
    /// and make it the session's working directory. Only successful results
    /// change the agent's directory, so after a failure the next command
    /// falls back, and says so, again.
    pub(crate) fn report(&self, mut result: ToolResult) -> ToolResult {
        let Some(removed) = &self.removed else {
            return result;
        };
        result.prepend_text(&format!(
            "[The working directory {} no longer exists. This command ran in {}, which is now the working directory.]\n",
            removed.display(),
            self.path.display()
        ));
        result.with_working_dir(self.path.clone())
    }
}

#[derive(Debug, PartialEq, Eq)]
enum OutputLimit {
    Head(usize),
    Tail(usize),
}

/// Splits a final `| head -N` or `| tail -N` stage off `command`.
///
/// Models pipe through head and tail despite the `head` and `tail`
/// arguments, which hides live progress from the user and replaces the
/// command's exit code with the filter's.
fn split_trailing_limit(command: &str) -> Option<(&str, OutputLimit)> {
    let pipe = last_top_level_pipe(command)?;
    let stage = command[pipe + 1..]
        .strip_prefix('&')
        .unwrap_or(&command[pipe + 1..]);
    let mut words = stage.split_whitespace();
    let program = words.next()?;
    let count = match (words.next()?, words.next()) {
        ("-n" | "--lines", Some(count)) => count,
        (option, None) => option
            .strip_prefix("--lines=")
            .or_else(|| option.strip_prefix("-n"))
            .or_else(|| option.strip_prefix('-'))?,
        _ => return None,
    };
    if words.next().is_some() || !count.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let count = count
        .parse()
        .ok()
        .filter(|count| (1..=1000).contains(count))?;
    let limit = match program {
        "head" => OutputLimit::Head(count),
        "tail" => OutputLimit::Tail(count),
        _ => return None,
    };
    let rest = command[..pipe].trim_end();
    (!rest.is_empty()).then_some((rest, limit))
}

/// Byte offset of the last `|` that separates pipeline stages at the top
/// level, outside quotes, subshells and `||`.
fn last_top_level_pipe(command: &str) -> Option<usize> {
    let bytes = command.as_bytes();
    let mut last = None;
    let mut depth = 0usize;
    let mut quote = None;
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        match (quote, byte) {
            (Some(b'\''), b'\'') | (Some(b'"'), b'"') => quote = None,
            (Some(b'"') | None, b'\\') => index += 1,
            (Some(_), _) => {}
            (None, b'\'' | b'"') => quote = Some(byte),
            (None, b'#') if index == 0 || bytes[index - 1].is_ascii_whitespace() => break,
            (None, b'(') => depth += 1,
            (None, b')') => depth = depth.checked_sub(1)?,
            (None, b'|') if bytes.get(index + 1) == Some(&b'|') => index += 1,
            (None, b'|') if depth == 0 => last = Some(index),
            _ => {}
        }
        index += 1;
    }
    if quote.is_some() || depth != 0 {
        return None;
    }
    last
}

#[async_trait]
impl Tool for BashTool {
    fn name(&self) -> &str {
        "exec"
    }

    fn description(&self) -> &str {
        "Run a shell command (bash/sh) in the working directory. Top-level cd and exported env vars persist across calls. Use head/tail instead of piping output; set timeout_secs for an optional limit (max 1800)."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to run."
                },
                "timeout_secs": {
                    "type": "integer",
                    "description": "Optional timeout in seconds (max 1800)."
                },
                "tail": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1000,
                    "description": "Last N combined lines (head + tail <= 1000)."
                },
                "head": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1000,
                    "description": "First N combined lines (head + tail <= 1000)."
                },
                "confirmed": {
                    "type": "boolean",
                    "description": "Set true only after exec refuses a destructive command the user explicitly requested."
                }
            },
            "required": ["command"]
        })
    }

    fn max_output_bytes(&self) -> usize {
        128 * 1024
    }

    fn max_output_lines(&self) -> usize {
        1002
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let (result, group) = self.execute_with_output(ctx, None).await?;
        // Leftover processes keep running untracked, as a plain command always
        // has: only a background-capable caller can adopt them.
        if let Some(group) = group {
            group.release();
        }
        Ok(result)
    }

    fn humanize(&self, args: &Value) -> String {
        let command = args.get("command").and_then(|v| v.as_str()).unwrap_or("");
        command.to_string()
    }
}

impl BashTool {
    /// A finished command's result: `text` redacted and without ANSI codes,
    /// keeping `full` as the complete output when the text leaves lines out.
    fn command_result(
        &self,
        call_id: &str,
        text: String,
        full: Option<String>,
        success: bool,
    ) -> ToolResult {
        let text = crate::utils::strip_ansi(&redact_secrets(&text, &self.secrets));
        let result = if success {
            ToolResult::success(call_id, text)
        } else {
            ToolResult::failure(call_id, text)
        };
        match full {
            Some(full) => result.with_full_output(full),
            None => result,
        }
    }

    /// Runs the command. When the shell exits and leaves processes running in
    /// its process group, they are returned: dropping the group kills them.
    pub(crate) async fn execute_with_output(
        &self,
        ctx: ToolContext<'_>,
        handler: Option<&OutputHandler>,
    ) -> anyhow::Result<(ToolResult, Option<ProcessGroup>)> {
        let dir = CommandDir::resolve(ctx.working_dir)?;
        let (result, group) = self.run_command(ctx, handler, &dir.path).await?;
        Ok((dir.report(result), group))
    }

    async fn run_command(
        &self,
        ctx: ToolContext<'_>,
        handler: Option<&OutputHandler>,
        working_dir: &Path,
    ) -> anyhow::Result<(ToolResult, Option<ProcessGroup>)> {
        let start = Instant::now();
        let mut args: BashArgs = ctx.parse_args(self.name())?;
        let head = args.head.unwrap_or(0);
        let tail = args.tail.unwrap_or(0);
        if args.head == Some(0)
            || args.tail == Some(0)
            || head.checked_add(tail).is_none_or(|total| total > 1000)
        {
            return Ok((
                ToolResult::failure(
                    ctx.tool_call_id,
                    "head and tail must be positive and total at most 1000 lines",
                ),
                None,
            ));
        }
        let command = strip_redundant_cd(&args.command, working_dir);
        if command != args.command {
            args.command = command.to_owned();
        }
        if args.head.is_none()
            && args.tail.is_none()
            && let Some((command, limit)) = split_trailing_limit(&args.command)
        {
            args.command = command.to_owned();
            match limit {
                OutputLimit::Head(count) => args.head = Some(count),
                OutputLimit::Tail(count) => args.tail = Some(count),
            }
        }
        let head = args.head.unwrap_or(0);
        let tail = args.tail.unwrap_or(0);
        let output = Mutex::new(Output {
            preview: (args.head.is_some() || args.tail.is_some())
                .then(|| Capture::new(head, tail, usize::MAX)),
            ..Output::default()
        });

        if let Some(result) =
            self.check_command(ctx.tool_call_id, &args.command, working_dir, args.confirmed)
        {
            return Ok((result, None));
        }

        let cwd_tracker =
            (cfg!(unix) && ctx.working_dir.is_some() && command_may_change_dir(&args.command))
                .then(|| TempStateFile::new("cwd"));
        let env_tracker = (cfg!(unix) && command_may_change_env(&args.command))
            .then(|| TempStateFile::new("env"));

        let shell_script =
            wrap_with_exit_trap(&args.command, cwd_tracker.is_some(), env_tracker.is_some());

        const SHELL_DEFAULTS: &[(&str, &str)] = &[
            ("NO_COLOR", "1"),
            // Prevent interactive editors from blocking during git commands.
            ("GIT_EDITOR", "true"),
            ("GIT_TERMINAL_PROMPT", "0"),
            ("EDITOR", "true"),
            ("VISUAL", "true"),
        ];
        let mut before_env: Option<HashMap<String, String>> = None;

        let child = spawn_shell(|cmd| {
            cmd.arg("-c").arg(&shell_script);
            let effective = self.env.prepare(cmd, SHELL_DEFAULTS);
            if env_tracker.is_some() {
                before_env = Some(effective);
            }
            if let Some(ref tracker) = cwd_tracker {
                cmd.env("__FLSH_CWD_FILE", &tracker.path);
            }
            if let Some(ref tracker) = env_tracker {
                cmd.env("__FLSH_ENV_FILE", &tracker.path);
            }

            // No input writer is available, so reads must return EOF immediately.
            cmd.stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .stdin(Stdio::null())
                .kill_on_drop(true);

            #[cfg(unix)]
            // SAFETY: The child only calls async-signal-safe setsid and signal
            // resets before exec.
            unsafe {
                cmd.pre_exec(|| {
                    if libc::setsid() == -1 {
                        return Err(io::Error::last_os_error());
                    }
                    // Ensure commands never inherit SIG_IGN from a parent harness.
                    for sig in [libc::SIGINT, libc::SIGQUIT, libc::SIGPIPE, libc::SIGTERM] {
                        libc::signal(sig, libc::SIG_DFL);
                    }
                    Ok(())
                });
            }

            cmd.current_dir(working_dir);
        });

        let mut child = match child {
            Ok(c) => c,
            Err(e) => {
                return Ok((
                    ToolResult::failure(
                        ctx.tool_call_id,
                        format!("Error spawning command in {}: {e}", working_dir.display()),
                    ),
                    None,
                ));
            }
        };
        let mut guard = ChildGuard::new(&child);

        let child_stdout = child.stdout.take();
        let child_stderr = child.stderr.take();

        let execution = async {
            let stdout_fut = capture_output(
                child_stdout,
                Stream::Stdout,
                &ctx,
                &self.secrets,
                &output,
                handler,
            );
            let stderr_fut = capture_output(
                child_stderr,
                Stream::Stderr,
                &ctx,
                &self.secrets,
                &output,
                handler,
            );
            let wait_fut = child.wait();
            tokio::pin!(stdout_fut, stderr_fut, wait_fut);
            let mut stdout_done = false;
            let mut stderr_done = false;
            let mut exit_status = None;
            let mut drain_deadline: Option<tokio::time::Instant> = None;
            while exit_status.is_none() || (!stdout_done || !stderr_done) {
                let expired = async {
                    match drain_deadline {
                        Some(at) => tokio::time::sleep_until(at).await,
                        None => pending().await,
                    }
                };
                tokio::select! {
                    res = &mut stdout_fut, if !stdout_done => {
                        res.context("failed to read command output")?;
                        stdout_done = true;
                    }
                    res = &mut stderr_fut, if !stderr_done => {
                        res.context("failed to read command output")?;
                        stderr_done = true;
                    }
                    status = &mut wait_fut, if exit_status.is_none() => {
                        exit_status = Some(status);
                        // Briefly drain buffered pipe data, but stop waiting if a
                        // background descendant inherited stdout/stderr.
                        drain_deadline = Some(tokio::time::Instant::now() + Duration::from_millis(200));
                    }
                    () = expired, if drain_deadline.is_some() => break,
                }
            }
            let exit_code = match exit_status.expect("wait_fut resolved before loop exit") {
                Ok(status) => status.code().unwrap_or(-1),
                Err(error) => {
                    tracing::warn!(%error, "exec: command execution error");
                    record_exec(start);
                    return Ok((
                        ToolResult::failure(
                            ctx.tool_call_id,
                            format!("Error executing command: {error}"),
                        ),
                        None,
                    ));
                }
            };
            // Anything the shell left running is still in its process group.
            let leftovers = guard.completed().and_then(ProcessGroup::capture);

            let (combined, full) = lock(&output).take();
            record_exec(start);
            let next_cwd = if exit_code == 0 {
                if let (Some(tracker), Some(before)) = (&env_tracker, &before_env)
                    && let Some(bytes) = tracker.read()
                {
                    self.env.apply_snapshot(before, &bytes);
                }
                cwd_tracker
                    .as_ref()
                    .and_then(|tracker| tracker.changed_dir(working_dir))
            } else {
                None
            };
            let mut body = format!("[exit code: {}]\n{}", exit_code, combined.trim());
            if let Some(ref new_dir) = next_cwd {
                body.push_str(&format!("\n[cwd: {}]", new_dir.display()));
            }
            let mut result = self.command_result(ctx.tool_call_id, body, full, exit_code == 0);
            if let Some(new_dir) = next_cwd {
                result = result.with_working_dir(new_dir);
            }
            Ok((result, leftovers))
        };
        let timeout = async {
            match args.timeout_secs {
                Some(seconds) => {
                    let seconds = seconds.clamp(1, MAX_TIMEOUT_SECS);
                    tokio::time::sleep(Duration::from_secs(seconds)).await;
                    seconds
                }
                None => pending().await,
            }
        };
        tokio::select! {
            biased;
            _ = ctx.cancel_token().cancelled() => {
                record_exec(start);
                Ok((ToolResult::failure(ctx.tool_call_id, "Cancelled"), None))
            }
            seconds = timeout => {
                record_exec(start);
                // The command is killed when `execution` drops; what it
                // printed until now is in `output`.
                let (combined, full) = lock(&output).take();
                let mut text = format!(
                    "Command timed out after {seconds}s and was killed. Omit timeout_secs to run without a time limit."
                );
                let combined = combined.trim();
                if !combined.is_empty() {
                    text.push_str("\nOutput before the timeout:\n");
                    text.push_str(combined);
                }
                Ok((self.command_result(ctx.tool_call_id, text, full, false), None))
            }
            result = execution => result,
        }
    }
}

/// Prefix `command` with an `EXIT` trap that records final `cwd` and/or `env`
/// on exit code 0 without altering the shell's exit status.
fn wrap_with_exit_trap(command: &str, track_cwd: bool, track_env: bool) -> String {
    let mut actions = Vec::new();
    if track_cwd {
        actions.push(r#"pwd -P > "${__FLSH_CWD_FILE:-}" 2>/dev/null"#);
    }
    if track_env {
        actions.push(r#"env -0 > "${__FLSH_ENV_FILE:-}" 2>/dev/null"#);
    }
    if actions.is_empty() {
        return command.to_owned();
    }
    format!(
        "trap '__flsh_rc=$?; if [ \"$__flsh_rc\" -eq 0 ]; then {}; fi; exit \"$__flsh_rc\"' EXIT\n{command}",
        actions.join("; ")
    )
}

/// Temporary file path recording shell state (cwd or env) on exit, removed
/// automatically when dropped.
struct TempStateFile {
    path: PathBuf,
}

impl TempStateFile {
    fn new(kind: &str) -> Self {
        Self {
            path: std::env::temp_dir().join(format!("flsh-{kind}-{}.tmp", uuid::Uuid::new_v4())),
        }
    }

    /// What the shell wrote. The command knows the path too, so anything but
    /// the shell's own small file is ignored: a link could name a file with
    /// secrets, and a pipe would never end.
    #[cfg(unix)]
    fn read(&self) -> Option<Vec<u8>> {
        use std::io::Read;
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

        const MAX_BYTES: u64 = 4 * 1024 * 1024;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&self.path)
            .ok()?;
        let metadata = file.metadata().ok()?;
        if !metadata.is_file() || metadata.nlink() != 1 || metadata.len() > MAX_BYTES {
            return None;
        }
        let mut bytes = Vec::new();
        file.take(MAX_BYTES).read_to_end(&mut bytes).ok()?;
        Some(bytes)
    }

    #[cfg(not(unix))]
    fn read(&self) -> Option<Vec<u8>> {
        None
    }

    fn changed_dir(&self, previous: &Path) -> Option<PathBuf> {
        let raw = String::from_utf8(self.read()?).ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let next = PathBuf::from(trimmed);
        if !next.is_dir() {
            return None;
        }
        let prev_canon = std::fs::canonicalize(previous).unwrap_or_else(|_| previous.to_path_buf());
        let next_canon = std::fs::canonicalize(&next).unwrap_or_else(|_| next.clone());
        (next_canon != prev_canon).then_some(next)
    }
}

impl Drop for TempStateFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Whether `command` may mutate exported environment variables (`export`,
/// `unset`, `source`, dot-source `. `, or an assignment with `=`).
fn command_may_change_env(command: &str) -> bool {
    command.contains('=')
        || contains_shell_word(command, &["export", "unset", "source"])
        || command.starts_with(". ")
        || command.contains("\n. ")
        || command.contains("; . ")
        || command.contains("&& . ")
        || command.contains("|| . ")
}

/// Whether `command` contains a shell directory-change word (`cd`, `pushd`, `popd`).
fn command_may_change_dir(command: &str) -> bool {
    contains_shell_word(command, &["cd", "pushd", "popd"])
}

fn contains_shell_word(command: &str, words: &[&str]) -> bool {
    command
        .split(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '_' | '-' | '/'))
        .any(|word| words.contains(&word))
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    #[tokio::test]
    async fn top_level_cd_updates_result_working_dir() {
        let root = tempdir().unwrap();
        let sub = root.path().join("nested");
        std::fs::create_dir(&sub).unwrap();
        let tool = make_tool();
        let cancel = CancellationToken::new();
        let root_path = root.path().to_path_buf();
        let ctx = ToolContext::new(
            "call_cd",
            json!({"command": "cd nested && pwd"}),
            Some(&root_path),
            &cancel,
        );
        let result = tool.execute(ctx).await.unwrap();
        assert!(result.is_success(), "{}", result.output());
        assert_eq!(
            result
                .working_dir()
                .map(std::fs::canonicalize)
                .transpose()
                .unwrap(),
            Some(std::fs::canonicalize(&sub).unwrap())
        );
        assert!(result.output().contains("[cwd:"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn exported_env_persists_and_unset_removes_across_calls() {
        let root = tempdir().unwrap();
        let tool = make_tool();
        let cancel = CancellationToken::new();
        let root_path = root.path().to_path_buf();

        let set = tool
            .execute(ToolContext::new(
                "call_1",
                json!({"command": "export FLSH_TEST_PERSIST=hello_world"}),
                Some(&root_path),
                &cancel,
            ))
            .await
            .unwrap();
        assert!(set.is_success(), "{}", set.output());

        let read = tool
            .execute(ToolContext::new(
                "call_2",
                json!({"command": "printf '%s' \"$FLSH_TEST_PERSIST\""}),
                Some(&root_path),
                &cancel,
            ))
            .await
            .unwrap();
        assert!(read.is_success(), "{}", read.output());
        assert!(read.output().contains("hello_world"), "{}", read.output());

        let unset = tool
            .execute(ToolContext::new(
                "call_3",
                json!({"command": "unset FLSH_TEST_PERSIST"}),
                Some(&root_path),
                &cancel,
            ))
            .await
            .unwrap();
        assert!(unset.is_success(), "{}", unset.output());

        let after = tool
            .execute(ToolContext::new(
                "call_4",
                json!({"command": "printf '%s' \"${FLSH_TEST_PERSIST:-MISSING}\""}),
                Some(&root_path),
                &cancel,
            ))
            .await
            .unwrap();
        assert!(after.is_success(), "{}", after.output());
        assert!(after.output().contains("MISSING"), "{}", after.output());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn background_child_holding_stdout_does_not_hang_exec() {
        let root = tempdir().unwrap();
        let tool = make_tool();
        let cancel = CancellationToken::new();
        let root_path = root.path().to_path_buf();

        let started = Instant::now();
        let (result, group) = tool
            .execute_with_output(
                ToolContext::new(
                    "call_bg_pipe",
                    json!({"command": "sleep 30 & echo started"}),
                    Some(&root_path),
                    &cancel,
                ),
                None,
            )
            .await
            .unwrap();
        drop(group);
        assert!(result.is_success(), "{}", result.output());
        assert!(result.output().contains("started"), "{}", result.output());
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "took {:?}",
            started.elapsed()
        );
    }
    #[test]
    fn bash_args_rejects_unknown_fields() {
        let error = serde_json::from_value::<BashArgs>(json!({"unexpected_parameter": true}))
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("unknown field `unexpected_parameter`")
        );
    }

    use super::*;
    use flashmind_types::tool::ForbiddenCmd;
    use std::sync::Mutex;
    use tempfile::tempdir;
    use tokio_util::sync::CancellationToken;

    #[cfg(unix)]
    #[tokio::test]
    async fn falls_back_to_sh_when_bash_is_missing() {
        use std::os::unix::fs::symlink;

        let tmp = tempdir().unwrap();
        symlink("/bin/sh", tmp.path().join("sh")).unwrap();
        let output = spawn_shell(|cmd| {
            cmd.env("PATH", tmp.path())
                .args(["-c", "printf fallback; printf error >&2; exit 7"])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
        })
        .unwrap()
        .wait_with_output()
        .await
        .unwrap();

        assert_eq!(output.stdout, b"fallback");
        assert_eq!(output.stderr, b"error");
        assert_eq!(output.status.code(), Some(7));
    }

    #[tokio::test]
    async fn prefers_bash_without_retrying_a_failed_command() {
        let output = spawn_shell(|cmd| {
            cmd.args(["-c", "printf '%s' \"$BASH_VERSION\"; exit 7"])
                .stdout(Stdio::piped());
        })
        .unwrap()
        .wait_with_output()
        .await
        .unwrap();

        assert!(!output.stdout.is_empty());
        assert_eq!(output.status.code(), Some(7));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn does_not_fall_back_on_permission_errors() {
        use std::os::unix::fs::symlink;

        let tmp = tempdir().unwrap();
        std::fs::write(tmp.path().join("bash"), "#!/bin/sh\nexit 0\n").unwrap();
        symlink("/bin/sh", tmp.path().join("sh")).unwrap();
        let error = spawn_shell(|cmd| {
            cmd.env("PATH", tmp.path()).args(["-c", "printf fallback"]);
        })
        .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::PermissionDenied);
    }

    #[test]
    fn strips_leading_cd_to_the_working_directory() {
        let cwd = Path::new("/path/to/work");
        for command in [
            "cd /path/to/work && echo done",
            " cd '/path/to/work'; echo done",
            "cd \"/path/to/work\"\necho done",
            "cd -- /path/to/work/ && echo done",
            "cd . && echo done",
            "cd . && cd /path/to/work && echo done",
        ] {
            assert_eq!(strip_redundant_cd(command, cwd), "echo done", "{command}");
        }
        for command in ["cd /path/to/work/.", "cd ./", "cd .;", "cd .\n"] {
            assert_eq!(strip_redundant_cd(command, cwd), ":", "{command}");
        }
        assert_eq!(
            strip_redundant_cd(
                "cd '/path/to/work space' && echo done",
                Path::new("/path/to/work space"),
            ),
            "echo done"
        );
        assert_eq!(
            strip_redundant_cd(
                "cd \"/path/to/work space\" && echo done",
                Path::new("/path/to/work space"),
            ),
            "echo done"
        );
        assert_eq!(
            strip_redundant_cd("cd . && cd child && echo done", cwd),
            "cd child && echo done"
        );
    }

    #[test]
    fn splits_a_trailing_head_or_tail_stage() {
        for (command, rest, limit) in [
            ("make 2>&1 | head -20", "make 2>&1", OutputLimit::Head(20)),
            ("make | tail -n 40", "make", OutputLimit::Tail(40)),
            ("make | tail -n40 ", "make", OutputLimit::Tail(40)),
            ("make |& tail --lines=5", "make", OutputLimit::Tail(5)),
            ("make | tail --lines 5", "make", OutputLimit::Tail(5)),
            (
                "run 2>&1 | grep -E \"a|b\" | head -20",
                "run 2>&1 | grep -E \"a|b\"",
                OutputLimit::Head(20),
            ),
            ("a || b | head -3", "a || b", OutputLimit::Head(3)),
        ] {
            assert_eq!(
                split_trailing_limit(command),
                Some((rest, limit)),
                "{command}"
            );
        }
    }

    #[test]
    fn keeps_other_head_and_tail_uses() {
        for command in [
            "make",
            "head -5 file",
            "make | tail -f",
            "make | tail -n +5",
            "make | head -c 100",
            "make | head -5 file",
            "make | head -0",
            "make | head -5000",
            "make | head -5; echo done",
            "make | head",
            "make || head -5",
            "echo 'x | head -5'",
            "x=$(make | head -5)",
            "(make | head -5)",
            "echo hi # | head -5",
            "| head -5",
            "echo `make | head -5`",
            "cat <<EOF\nmake | head -5\nEOF",
            "{ make | head -5; }",
            "echo \"a\\\" | head -5\"",
            "echo 'it'\\''s | head -5'",
        ] {
            assert_eq!(split_trailing_limit(command), None, "{command}");
        }
    }

    #[tokio::test]
    async fn cut_lines_still_redact_a_secret_across_the_cut() {
        let mut tool = make_tool();
        tool.secrets = vec!["supersecretapikey123".to_string()];
        let command = format!(
            "printf '%{}s%s\\n' '' supersecretapikey123",
            MAX_LINE_BYTES - 4
        );
        let result = crate::tests::execute_tool(&tool, "test-id", json!({ "command": command }))
            .await
            .unwrap();
        let output = result.output();
        assert!(!output.contains("supe"), "{}", &output[output.len() - 40..]);
        assert!(output.trim_end().ends_with(" [line cut]"));
    }

    #[tokio::test]
    async fn a_line_of_invalid_bytes_does_not_push_out_the_output() {
        let command = "echo first; head -c 20000 /dev/zero | tr '\\0' '\\377'; echo; echo last";
        let result =
            crate::tests::execute_tool(&make_tool(), "test-id", json!({ "command": command }))
                .await
                .unwrap();
        let output = result.output();
        assert!(output.contains("first\n"), "{output}");
        assert!(output.trim_end().ends_with("last"), "{output}");
        assert!(!output.contains("omitted"));
    }

    #[tokio::test]
    async fn endless_output_keeps_its_start_and_end_within_bounds() {
        let command = "seq 1 300000; head -c 100000 /dev/zero | tr '\\0' x; echo";
        let result =
            crate::tests::execute_tool(&make_tool(), "test-id", json!({"command": command}))
                .await
                .unwrap();
        let output = result.output();

        assert!(output.len() < 256 * 1024, "{} bytes", output.len());
        assert!(output.lines().count() < 10_000);
        let lines: Vec<_> = output.lines().collect();
        assert_eq!(lines[1], "1");
        assert!(output.contains("lines omitted"), "{output}");
        assert!(output.contains("300000\n"));
        let long = lines.last().unwrap();
        assert!(long.ends_with(" [line cut]"));
        assert_eq!(long.len(), MAX_LINE_BYTES + " [line cut]".len());
    }

    #[tokio::test]
    async fn converted_limits_return_the_lines_the_pipe_would_have() {
        let lines = "printf 'a|1\\nb\\nc|2\\nd\\ne|3\\nf\\n'";
        for command in [
            format!("{lines} | head -2"),
            format!("{lines} | tail -n 2"),
            format!("{lines} | head -n4"),
            format!("{lines} | tail --lines=1"),
            format!("{lines} |& tail --lines 3"),
            format!("{{ {lines}; echo err >&2; }} 2>&1 | tail -2"),
            format!("{lines} | grep -E \"\\|\" | head -2"),
            format!("{lines} | grep '|' | tail -1"),
            format!("{lines} | grep \"\\\"\\|c\" | tail -1"),
            format!("{lines} | cat | head -100"),
            format!("echo \"$({lines} | head -1)\" | tail -1"),
            format!("false || {lines} | head -3"),
            format!("({lines}) | tail -4"),
        ] {
            let piped = std::process::Command::new("bash")
                .args(["-c", &command])
                .output()
                .expect("bash runs the reference pipeline");
            let expected = String::from_utf8(piped.stdout).expect("output is UTF-8");
            let expected: Vec<_> = expected.lines().collect();

            assert!(
                split_trailing_limit(&command).is_some(),
                "not converted: {command}"
            );
            let result =
                crate::tests::execute_tool(&make_tool(), "test-id", json!({"command": command}))
                    .await
                    .unwrap();
            assert!(result.is_success(), "{command}: {}", result.output());
            let output = result.output();
            let actual: Vec<_> = output
                .lines()
                .skip(1)
                .filter(|line| !line.ends_with(" omitted]"))
                .collect();
            assert_eq!(actual, expected, "{command}");
        }
    }

    #[tokio::test]
    async fn trailing_head_pipe_becomes_the_head_argument() {
        let tool = make_tool();
        let result = crate::tests::execute_tool(
            &tool,
            "test-id",
            json!({"command": "printf 'line-1\\nline-2\\nline-3\\n'; exit 7 | head -n 1"}),
        )
        .await
        .unwrap();
        assert!(!result.is_success());
        assert_eq!(result.output(), "[exit code: 7]\nline-1\n[2 lines omitted]");
    }

    #[test]
    fn leaves_other_shell_commands_alone() {
        let cwd = Path::new("/path/to/work");
        for command in [
            "cd /path/to/work/child && echo done",
            "cd /path/to/work-other && echo done",
            "cd .. && echo done",
            "cd child; cd /path/to/work",
            "echo 'cd /path/to/work'",
            "# cd /path/to/work\necho done",
            "cd /path/to/work extra",
            "cd '/path/to/work'child",
            "cd /path/to/work${SUFFIX}",
            "cd \"/path/to/work$SUFFIX\"",
            "cd /path/to/work*",
            "cd $(pwd)",
            "cd \"$(pwd)\"",
            "cd -",
            "cd",
            "cd ''",
            "cd /path/to/work || echo fallback",
            "cd /path/to/work | cat",
            "cd /path/to/work & echo done",
            "cd /path/to/work > output && echo done",
            "cd /path/to/work 2>/dev/null && echo done",
            "cd /path/to/work &&",
            "cd /path/to/work;;",
            "cd /path/to/work;&",
        ] {
            assert_eq!(strip_redundant_cd(command, cwd), command);
        }
    }

    #[tokio::test]
    async fn redundant_cd_executes_an_allowed_command_without_a_retry() {
        let temp = tempdir().unwrap();
        let cwd = temp.path().join("work space");
        tokio::fs::create_dir(&cwd).await.unwrap();
        let cancel = CancellationToken::new();
        let policy = Arc::new(TestAllowList::default());
        policy.add_session_pattern("printf executed > marker");
        let mut tool = make_tool();
        tool.allowlist = Some(policy);
        let result = tool
            .execute(ToolContext::new(
                "test",
                json!({"command": format!("cd '{}' && printf executed > marker", cwd.display())}),
                Some(&cwd),
                &cancel,
            ))
            .await
            .unwrap();
        assert!(result.is_success(), "{}", result.output());
        assert_eq!(
            tokio::fs::read_to_string(cwd.join("marker")).await.unwrap(),
            "executed"
        );
    }

    #[tokio::test]
    async fn redundant_cd_approval_covers_the_command_that_executes() {
        let temp = tempdir().unwrap();
        let cwd = temp.path().to_path_buf();
        let cancel = CancellationToken::new();
        let policy = Arc::new(TestAllowList::default());
        let mut tool = make_tool();
        tool.allowlist = Some(policy);
        let args = json!({"command": "cd . && printf executed > marker"});
        let result = tool
            .execute(ToolContext::new("test", args.clone(), Some(&cwd), &cancel))
            .await
            .unwrap();
        assert!(result.is_interrupt());
        assert!(!cwd.join("marker").exists());
        let approval = result
            .payload()
            .unwrap()
            .as_any()
            .downcast_ref::<CommandApproval>()
            .unwrap();
        assert_eq!(approval.command, "printf executed > marker");
        approval.approve_for_session();
        let result = tool
            .execute(ToolContext::new("test", args, Some(&cwd), &cancel))
            .await
            .unwrap();
        assert!(result.is_success(), "{}", result.output());
        assert_eq!(
            tokio::fs::read_to_string(cwd.join("marker")).await.unwrap(),
            "executed"
        );
    }

    #[tokio::test]
    async fn redundant_cd_does_not_bypass_forbidden_commands() {
        let mut tool = make_tool();
        tool.forbidden_cmds.push(ForbiddenCmd {
            command: "^printf blocked$".into(),
            reason: "test restriction".into(),
            reconsider: false,
        });
        let result =
            crate::tests::execute_tool(&tool, "test", json!({"command": "cd . && printf blocked"}))
                .await
                .unwrap();
        assert!(!result.is_success());
        assert_eq!(result.output(), "Forbidden: test restriction");
    }

    #[tokio::test]
    async fn standalone_redundant_cd_succeeds() {
        let result = crate::tests::execute_tool(&make_tool(), "test", json!({"command": "cd ."}))
            .await
            .unwrap();
        assert!(result.is_success(), "{}", result.output());
        assert_eq!(result.output(), "[exit code: 0]\n");
    }

    #[tokio::test]
    async fn cd_to_a_different_directory_still_executes() {
        let temp = tempdir().unwrap();
        let cwd = temp.path().to_path_buf();
        tokio::fs::create_dir(cwd.join("child")).await.unwrap();
        let cancel = CancellationToken::new();
        let result = make_tool()
            .execute(ToolContext::new(
                "test",
                json!({"command": "cd child && printf executed > marker"}),
                Some(&cwd),
                &cancel,
            ))
            .await
            .unwrap();
        assert!(result.is_success());
        assert_eq!(
            tokio::fs::read_to_string(cwd.join("child/marker"))
                .await
                .unwrap(),
            "executed",
        );
    }

    #[tokio::test]
    async fn redundant_cd_uses_process_directory_without_a_workspace() {
        let cwd = std::env::current_dir().unwrap();
        let result = crate::tests::execute_tool(
            &make_tool(),
            "test",
            json!({"command": format!("cd '{}' && echo done", cwd.display())}),
        )
        .await
        .unwrap();
        assert!(result.is_success(), "{}", result.output());
        assert_eq!(result.output(), "[exit code: 0]\ndone");
    }

    #[tokio::test]
    async fn head_and_tail_limit_results_without_hiding_live_output_or_exit_status() {
        for (mut args, expected) in [
            (json!({"head": 2}), vec!["line-1", "line-2"]),
            (json!({"tail": 2}), vec!["line-4", "line-5"]),
            (
                json!({"head": 2, "tail": 2}),
                vec!["line-1", "line-2", "line-4", "line-5"],
            ),
            (
                json!({"head": 3, "tail": 3}),
                vec!["line-1", "line-2", "line-3", "line-4", "line-5"],
            ),
            (
                json!({}),
                vec!["line-1", "line-2", "line-3", "line-4", "line-5"],
            ),
        ] {
            args["command"] =
                json!("printf 'line-1\\nline-2\\nline-3\\nline-4\\nline-5\\n'; exit 7");
            let tool = make_tool();
            let cancel = CancellationToken::new();
            let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
            let result = tool
                .execute(ToolContext::new("test", args, None, &cancel).with_progress(sender))
                .await
                .unwrap();
            assert!(!result.is_success());
            let output = result.output();
            assert!(output.starts_with("[exit code: 7]\n"));
            assert_eq!(
                output
                    .lines()
                    .filter(|line| line.starts_with("line-"))
                    .collect::<Vec<_>>(),
                expected
            );
            let marker = match 5 - expected.len() {
                0 => None,
                1 => Some("[1 line omitted]".to_owned()),
                lines => Some(format!("[{lines} lines omitted]")),
            };
            assert_eq!(
                output.lines().find(|line| line.ends_with(" omitted]")),
                marker.as_deref(),
                "{output}"
            );
            let mut progress = Vec::new();
            while let Some(line) = receiver.recv().await {
                progress.push(line);
            }
            assert_eq!(progress, ["line-1", "line-2", "line-3", "line-4", "line-5"]);
        }
    }

    #[tokio::test]
    async fn output_selection_combines_both_streams_and_redacts_the_result() {
        let mut tool = make_tool();
        tool.secrets = vec!["example-secret-value".to_string()];
        let cancel = CancellationToken::new();
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let result = tool.execute(ToolContext::new("test", json!({
            "command": "printf 'stdout example-secret-value\\n'; printf 'stderr example-secret-value\\n' >&2",
            "head": 1, "tail": 1
        }), None, &cancel).with_progress(sender)).await.unwrap();
        assert!(result.is_success());
        let mut progress = Vec::new();
        while let Some(line) = receiver.recv().await {
            progress.push(line);
        }
        assert_eq!(progress.len(), 2);
        let output = result.output();
        assert_eq!(output.lines().skip(1).collect::<Vec<_>>(), progress);
        assert!(!output.contains("example-secret-value"));
        assert!(output.contains("stdout [REDACTED]"));
        assert!(output.contains("stderr [REDACTED]"));
    }

    #[tokio::test]
    async fn invalid_output_limits_do_not_execute_the_command() {
        let temp = tempdir().unwrap();
        let cwd = temp.path().to_path_buf();
        let cancel = CancellationToken::new();
        for mut args in [
            json!({"head": 0}),
            json!({"tail": 0}),
            json!({"head": 500, "tail": 501}),
            json!({"head": usize::MAX, "tail": 1}),
        ] {
            args["command"] = json!("printf executed > marker");
            let result = make_tool()
                .execute(ToolContext::new("test", args, Some(&cwd), &cancel))
                .await
                .unwrap();
            assert!(!result.is_success());
            assert!(result.output().contains("head and tail"));
        }
        assert!(!cwd.join("marker").exists());
    }

    #[test]
    fn command_label_is_the_unmodified_command() {
        let command = "cd /path/to/work && example \\\n  --first \\\n  --second";
        assert_eq!(make_tool().humanize(&json!({"command": command})), command);
    }

    #[tokio::test]
    async fn stderr_progress_is_delivered_while_the_command_is_running() {
        let tool = make_tool();
        let cancel = CancellationToken::new();
        let task_cancel = cancel.clone();
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let task = tokio::spawn(async move {
            let ctx = ToolContext::new(
                "test",
                json!({"command": "printf 'ready\\n' >&2; sleep 30", "head": 1, "tail": 1}),
                None,
                &task_cancel,
            )
            .with_progress(sender);
            tool.execute(ctx).await.unwrap()
        });
        let progress = tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .unwrap();
        assert_eq!(progress.as_deref(), Some("ready"));
        assert!(!task.is_finished());
        cancel.cancel();
        assert_eq!(task.await.unwrap().output(), "Cancelled");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn process_inspection_stays_anchored_after_the_process_exits() {
        let mut child = Command::new("bash")
            .args(["-c", "read -r line"])
            .stdin(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pid = libc::pid_t::try_from(child.id().unwrap()).unwrap();
        let mut process = ProcessHandle::open(pid).unwrap();
        let parent = libc::pid_t::try_from(std::process::id()).unwrap();
        assert!(process.is_child_of(parent).unwrap());
        child.kill().await.unwrap();
        // A replacement process can eventually receive the same numeric pid.
        // Substituting a live pid demonstrates that inspection never follows
        // that number once the original process directory has been pinned.
        process.pid = parent;
        assert!(matches!(
            process.is_child_of(parent).unwrap_err().raw_os_error(),
            Some(libc::ESRCH | libc::ENOENT)
        ));
        assert!(matches!(
            std::fs::read_dir(process.proc_path().join("task"))
                .unwrap_err()
                .raw_os_error(),
            Some(libc::ESRCH | libc::ENOENT)
        ));
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn stopping_a_command_kills_descendants_in_separate_sessions() {
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

        #[derive(Debug)]
        enum Stop {
            Cancel,
            Timeout,
            Drop,
        }

        struct DetachedChild(OwnedFd);

        impl Drop for DetachedChild {
            fn drop(&mut self) {
                // SAFETY: The owned pidfd identifies only this test's child.
                // Killing an already exited process is deliberately harmless.
                unsafe {
                    libc::syscall(
                        libc::SYS_pidfd_send_signal,
                        self.0.as_raw_fd(),
                        libc::SIGKILL,
                        0,
                        0,
                    );
                }
            }
        }

        for stop in [Stop::Cancel, Stop::Timeout, Stop::Drop] {
            let directory = tempdir().unwrap();
            let cwd = directory.path().to_path_buf();
            let tool = make_tool();
            let cancel = CancellationToken::new();
            let task_cancel = cancel.clone();
            let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
            let task = tokio::spawn(async move {
                let context = ToolContext::new("test", json!({
                    "command": r#"mkfifo hold
exec 3<>hold
setsid bash -c 'setsid bash -c '\''printf "%s\n" "$BASHPID"; read -r line <&3'\'' & printf "%s\n" "$BASHPID"; read -r line <&3' &
read -r line <&3"#,
                    "timeout_secs": 60,
                }), Some(&cwd), &task_cancel).with_progress(sender);
                tool.execute(context).await.unwrap()
            });
            let mut descendants = Vec::new();
            for _ in 0..2 {
                let line = tokio::time::timeout(Duration::from_secs(5), receiver.recv())
                    .await
                    .unwrap()
                    .unwrap();
                let pid: libc::pid_t = line.parse().unwrap();
                // SAFETY: getsid only queries the process identified by pid.
                assert_eq!(unsafe { libc::getsid(pid) }, pid);
                // SAFETY: pidfd_open receives a child pid and valid zero flags.
                let descriptor = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
                assert!(descriptor >= 0, "{}", io::Error::last_os_error());
                let descriptor = i32::try_from(descriptor).unwrap();
                // SAFETY: pidfd_open returned a new descriptor owned by this test.
                descendants.push(DetachedChild(unsafe { OwnedFd::from_raw_fd(descriptor) }));
            }
            match stop {
                Stop::Cancel => {
                    cancel.cancel();
                    assert_eq!(task.await.unwrap().output(), "Cancelled");
                }
                Stop::Timeout => {
                    tokio::time::pause();
                    tokio::time::advance(Duration::from_secs(60)).await;
                    assert!(task.await.unwrap().output().contains("timed out"));
                    tokio::time::resume();
                }
                Stop::Drop => {
                    task.abort();
                    assert!(task.await.unwrap_err().is_cancelled());
                }
            }
            let exited = tokio::task::spawn_blocking(move || {
                descendants.into_iter().all(|child| {
                    let mut descriptor = libc::pollfd {
                        fd: child.0.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // SAFETY: descriptor points to one initialized pollfd whose
                    // owned pidfd remains open for the duration of this call.
                    unsafe { libc::poll(&mut descriptor, 1, 2000) == 1 }
                })
            })
            .await
            .unwrap();
            assert!(exited, "{stop:?} left a detached descendant running");
        }
    }

    #[tokio::test]
    async fn live_output_from_both_streams_is_redacted_and_has_no_ansi_codes() {
        let mut tool = make_tool();
        tool.secrets = vec!["example-secret-value".into()];
        let cancel = CancellationToken::new();
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let result = tool.execute(ToolContext::new("test", json!({
            "command": "printf '\\033[31mexample-secret-value\\033[0m\\n'; printf 'example-secret-value\\n' >&2"
        }), None, &cancel).with_progress(sender)).await.unwrap();
        assert!(result.is_success());
        for _ in 0..2 {
            let line = receiver.recv().await.unwrap();
            assert!(!line.contains("example-secret-value"));
            assert!(!line.contains('\u{1b}'));
            assert!(line.contains("REDACTED"));
        }
    }

    #[derive(Default)]
    struct TestAllowList(Mutex<Vec<glob::Pattern>>);

    impl CommandAllowList for TestAllowList {
        fn is_allowed(&self, command: &str) -> bool {
            self.0
                .lock()
                .unwrap()
                .iter()
                .any(|pattern| pattern.matches(command))
        }

        fn add_session_pattern(&self, pattern: &str) {
            self.0
                .lock()
                .unwrap()
                .push(glob::Pattern::new(pattern).unwrap());
        }
    }

    #[tokio::test]
    async fn destructive_commands_fail_without_an_approver_and_ask_with_one() {
        // Deletes under the temp directory need no confirmation, so the
        // target lies elsewhere; it does not exist, so the command is harmless.
        let outside = PathBuf::from("/nonexistent-flashmind-test/keep");
        let temp = tempdir().unwrap();
        let cwd = temp.path().to_path_buf();
        let command = format!("rm -rf '{}'", outside.display());
        async fn run(tool: &BashTool, command: &str, cwd: &PathBuf) -> ToolResult {
            let cancel = CancellationToken::new();
            tool.execute(ToolContext::new(
                "test",
                json!({"command": command}),
                Some(cwd),
                &cancel,
            ))
            .await
            .unwrap()
        }
        let result = run(&make_tool(), &command, &cwd).await;
        assert!(!result.is_success());
        assert!(!result.is_interrupt());
        assert!(
            result.output().starts_with(&format!(
                "Not run: this command deletes {} recursively, outside the working directory. Run it only if the user explicitly asked for this exact action; then call exec again with confirmed: true.",
                outside.display()
            )),
            "{}",
            result.output()
        );

        let cancel = CancellationToken::new();
        let confirmed = make_tool()
            .execute(ToolContext::new(
                "test",
                json!({"command": command, "confirmed": true}),
                Some(&cwd),
                &cancel,
            ))
            .await
            .unwrap();
        assert!(confirmed.is_success(), "{}", confirmed.output());

        let policy = Arc::new(TestAllowList::default());
        let mut tool = make_tool();
        tool.allowlist = Some(policy.clone());
        let result = run(&tool, &command, &cwd).await;
        assert!(result.is_interrupt());
        // Confirming does not get around a host's allowlist.
        let result = tool
            .execute(ToolContext::new(
                "test",
                json!({"command": command, "confirmed": true}),
                Some(&cwd),
                &cancel,
            ))
            .await
            .unwrap();
        assert!(result.is_interrupt());
        assert!(
            result
                .output()
                .contains("requires approval because it deletes")
        );
        result
            .payload()
            .unwrap()
            .as_any()
            .downcast_ref::<CommandApproval>()
            .unwrap()
            .approve_for_session();
        let result = run(&tool, &command, &cwd).await;
        assert!(result.is_success(), "{}", result.output());

        let result = crate::tests::execute_tool(
            &make_tool(),
            "test",
            json!({"command": "rm -rf ./build; printf ran"}),
        )
        .await
        .unwrap();
        assert!(result.is_success(), "{}", result.output());
    }

    #[tokio::test]
    async fn approval_allows_only_the_exact_command_and_then_executes() {
        let policy = Arc::new(TestAllowList::default());
        let mut tool = make_tool();
        tool.allowlist = Some(policy.clone());
        let args = json!({ "command": "printf '%s' 'file[1]*?'" });
        let result = crate::tests::execute_tool(&tool, "test-id", args.clone())
            .await
            .unwrap();
        assert!(result.is_interrupt());
        let approval = result
            .payload()
            .unwrap()
            .as_any()
            .downcast_ref::<CommandApproval>()
            .unwrap();
        assert!(!policy.is_allowed(&approval.command));
        approval.approve_for_session();
        assert!(policy.is_allowed(&approval.command));
        assert!(!policy.is_allowed("printf '%s' 'file1abcx'"));
        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();
        assert!(result.is_success());
        assert_eq!(result.output(), "[exit code: 0]\nfile[1]*?");
    }

    #[tokio::test]
    async fn clipped_output_counts_its_omitted_lines_and_keeps_the_full_output() {
        let mut registry = flashmind_types::tool::ToolRegistry::new();
        registry.register(Arc::new(make_tool()));
        let cancel = CancellationToken::new();
        for (args, marker) in [
            (
                json!({"command": "seq 1 10", "head": 2, "tail": 3}),
                "[5 lines omitted]",
            ),
            (
                json!({"command": "seq 1 10 | head -n 4"}),
                "[6 lines omitted]",
            ),
            // 1000-byte lines fill the byte limit before the line limit.
            (
                json!({"command": "seq -f '%01000.0f' 1 200"}),
                "[176 lines omitted]",
            ),
        ] {
            let call = flashmind_types::ToolCall {
                id: "call".into(),
                name: "exec".into(),
                arguments: args,
            };
            let result = registry.execute(&call, None, &cancel).await;
            let output = result.output();
            assert!(result.is_success(), "{output}");
            assert!(output.contains(&format!("\n{marker}\n")), "{output}");
            let note = output.lines().last().unwrap();
            let path = note
                .strip_prefix("[full output (")
                .and_then(|rest| rest.split_once(") saved to "))
                .map(|(_, path)| path.trim_end_matches(']'))
                .unwrap_or_else(|| panic!("no saved file: {note}"));
            let saved = std::fs::read_to_string(path).unwrap();
            let expected: String = if marker.contains("176") {
                (1..=200).map(|n| format!("{n:01000}\n")).collect()
            } else {
                (1..=10).map(|n| format!("{n}\n")).collect()
            };
            assert_eq!(saved, expected);
        }

        let call = flashmind_types::ToolCall {
            id: "call".into(),
            name: "exec".into(),
            arguments: json!({"command": "seq 1 3", "head": 5}),
        };
        let output = registry.execute(&call, None, &cancel).await.output();
        assert_eq!(output, "[exit code: 0]\n1\n2\n3");
    }

    fn make_tool() -> BashTool {
        let dir = tempdir().unwrap();
        BashTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
            secrets: Vec::new(),
            forbidden_cmds: Vec::new(),
            allowlist: None,
            env: Default::default(),
        }
    }

    #[tokio::test]
    async fn commands_receive_stdin_eof_without_waiting_for_input() {
        let tool = make_tool();
        let result = crate::tests::execute_tool(
            &tool,
            "test-id",
            json!({
                "command": "if read -r answer; then exit 1; else printf 'stdin-eof'; fi",
                "timeout_secs": 1
            }),
        )
        .await
        .unwrap();
        assert!(result.is_success(), "{}", result.output());
        assert_eq!(result.output(), "[exit code: 0]\nstdin-eof");
    }

    #[tokio::test]
    async fn commands_can_supply_stdin_through_a_pipe() {
        let tool = make_tool();
        let result = crate::tests::execute_tool(
            &tool,
            "test-id",
            json!({
                "command": "printf 'example\\n' | (read -r answer && printf '%s' \"$answer\")"
            }),
        )
        .await
        .unwrap();
        assert!(result.is_success(), "{}", result.output());
        assert_eq!(result.output(), "[exit code: 0]\nexample");
    }

    #[tokio::test]
    async fn test_bash_echo() {
        let tool = make_tool();
        let args = json!({ "command": "echo hello" });
        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(result.is_success());
        assert!(result.output().contains("hello"));
    }

    #[tokio::test]
    async fn test_bash_exit_code() {
        let tool = make_tool();
        let args = json!({ "command": "exit 1" });
        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(!result.is_success());
        assert!(result.output().contains("exit code: 1"));
    }

    #[tokio::test]
    async fn a_removed_working_directory_falls_back_to_one_that_exists() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let other = temp.path().join("other/a");
        for (removed, expected) in [
            (repo.join(".worktrees/task"), &repo),
            (other.join("b"), &other),
        ] {
            std::fs::create_dir_all(&removed).unwrap();
            std::fs::remove_dir(&removed).unwrap();
            let cancel = CancellationToken::new();
            let result = make_tool()
                .execute(ToolContext::new(
                    "test",
                    json!({"command": "pwd"}),
                    Some(&removed),
                    &cancel,
                ))
                .await
                .unwrap();
            assert!(result.is_success(), "{}", result.output());
            assert_eq!(
                result.output(),
                format!(
                    "[The working directory {} no longer exists. This command ran in {}, which is now the working directory.]\n[exit code: 0]\n{}",
                    removed.display(),
                    expected.display(),
                    expected.display()
                )
            );
            assert_eq!(result.working_dir(), Some(expected.as_path()));
        }
    }

    #[tokio::test]
    async fn test_bash_working_dir() {
        let dir = tempdir().unwrap();
        let tool = make_tool();
        let args = json!({"command": "pwd"});
        let cwd = dir.path().to_path_buf();
        let cancel = CancellationToken::new();
        let result = tool
            .execute(ToolContext::new("test-id", args, Some(&cwd), &cancel))
            .await
            .unwrap();
        assert!(result.is_success());
        assert!(result.output().contains(cwd.to_str().unwrap()));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hidden_variables_do_not_reach_commands_until_one_sets_them() {
        let name = "CARGO_MANIFEST_DIR";
        assert!(std::env::var(name).is_ok(), "cargo sets it for tests");
        let mut tool = make_tool();
        tool.env = ShellEnv::hiding([name]);
        let show = json!({"command": format!("echo \"[${{{name}-hidden}}]\"")});
        let result = crate::tests::execute_tool(&tool, "1", show.clone())
            .await
            .unwrap();
        assert_eq!(result.output().trim(), "[exit code: 0]\n[hidden]");

        let set = json!({"command": format!("export {name}=mine")});
        crate::tests::execute_tool(&tool, "2", set).await.unwrap();
        let result = crate::tests::execute_tool(&tool, "3", show).await.unwrap();
        assert_eq!(result.output().trim(), "[exit code: 0]\n[mine]");
    }

    #[test]
    fn test_redact_secrets() {
        let secrets = vec!["sk-abc123456789".to_string(), "xoxb-my-token".to_string()];
        let output = "API key: sk-abc123456789\nToken: xoxb-my-token\nSafe: hello";
        let redacted = redact_secrets(output, &secrets);
        assert!(redacted.contains("[REDACTED]"));
        assert!(!redacted.contains("sk-abc123456789"));
        assert!(!redacted.contains("xoxb-my-token"));
        assert!(redacted.contains("Safe: hello"));
    }

    #[test]
    fn test_redact_skips_short_secrets() {
        let secrets = vec!["short".to_string()];
        let output = "value: short";
        let redacted = redact_secrets(output, &secrets);
        assert_eq!(redacted, output);
    }

    #[tokio::test]
    async fn test_bash_secrets_redacted_in_output() {
        let mut tool = make_tool();
        tool.secrets = vec!["supersecretapikey123".to_string()];
        let args = json!({ "command": "echo supersecretapikey123" });
        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();
        assert!(result.is_success());
        assert!(!result.output().contains("supersecretapikey123"));
        assert!(result.output().contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn test_bash_forbidden_command_blocked() {
        let mut tool = make_tool();
        tool.forbidden_cmds.push(ForbiddenCmd {
            command: "^cat".to_string(),
            reason: "Use file_read tool instead".to_string(),
            reconsider: false,
        });
        let args = json!({ "command": "cat /etc/hosts" });
        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();
        assert!(!result.is_success());
        assert!(result.output().contains("Forbidden"));
    }

    #[tokio::test]
    async fn test_bash_forbidden_allows_non_matching() {
        let mut tool = make_tool();
        tool.forbidden_cmds.push(ForbiddenCmd {
            command: "^cat".to_string(),
            reason: "Use file_read".to_string(),
            reconsider: false,
        });
        let args = json!({ "command": "echo hello" });
        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();
        assert!(result.is_success());
    }

    #[tokio::test]
    async fn an_invalid_forbidden_rule_refuses_every_command() {
        let mut tool = make_tool();
        tool.forbidden_cmds.push(ForbiddenCmd {
            command: "^rm (".to_string(),
            reason: "No deletes".to_string(),
            reconsider: false,
        });
        let args = json!({ "command": "echo hello" });
        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();
        assert!(!result.is_success());
        assert!(result.output().contains("^rm ("), "{}", result.output());
    }

    #[tokio::test]
    async fn test_bash_timeout_kills_command() {
        let tool = make_tool();
        let args = json!({
            "command": "sleep 30",
            "timeout_secs": 1
        });
        let result = crate::tests::execute_tool(&tool, "test-id", args)
            .await
            .unwrap();

        assert!(!result.is_success());
        assert!(result.output().contains("timed out"));
    }

    #[tokio::test]
    async fn a_timed_out_command_returns_the_output_it_printed() {
        let mut tool = make_tool();
        tool.secrets = vec!["example-secret-value".into()];
        for (args, expected) in [
            (json!({}), vec!["before", "[REDACTED]", "after"]),
            (json!({"tail": 1}), vec!["[2 lines omitted]", "after"]),
        ] {
            let mut args = args;
            args["command"] = json!("printf 'before\\nexample-secret-value\\nafter\\n'; sleep 30");
            args["timeout_secs"] = json!(1);
            let result = crate::tests::execute_tool(&tool, "test-id", args)
                .await
                .unwrap();
            assert!(!result.is_success());
            let output = result.output();
            let mut lines = output.lines();
            assert_eq!(
                lines.next(),
                Some(
                    "Command timed out after 1s and was killed. Omit timeout_secs to run without a time limit."
                )
            );
            assert_eq!(lines.next(), Some("Output before the timeout:"));
            assert_eq!(lines.collect::<Vec<_>>(), expected, "{output}");
        }
    }

    #[tokio::test]
    async fn commands_without_a_timeout_keep_running_until_cancelled() {
        for command in [
            "printf 'ready\\n'; sleep 30",
            "printf 'ready\\n'; exec 1>&-; sleep 30",
        ] {
            let tool = make_tool();
            let cancel = CancellationToken::new();
            let task_cancel = cancel.clone();
            let (progress, mut output) = tokio::sync::mpsc::unbounded_channel();
            let task = tokio::spawn(async move {
                let context =
                    ToolContext::new("test-id", json!({ "command": command }), None, &task_cancel)
                        .with_progress(progress);
                tool.execute(context).await.unwrap()
            });
            assert_eq!(output.recv().await.as_deref(), Some("ready"));
            tokio::time::pause();
            tokio::time::advance(Duration::from_secs(601)).await;
            tokio::task::yield_now().await;
            assert!(
                !task.is_finished(),
                "An omitted timeout must not stop the command."
            );
            cancel.cancel();
            let result = task.await.unwrap();
            assert!(!result.is_success());
            assert_eq!(result.output(), "Cancelled");
            tokio::time::resume();
        }
    }

    #[tokio::test]
    async fn find_commands_are_passed_to_the_shell_unchanged() {
        let result = crate::tests::execute_tool(
            &make_tool(),
            "test-id",
            json!({ "command": "find () { printf 'example\\n'; }; find" }),
        )
        .await
        .unwrap();
        assert!(result.is_success());
        assert_eq!(result.output(), "[exit code: 0]\nexample");
    }

    #[tokio::test]
    async fn explicit_timeout_applies_after_stdout_closes() {
        let result = crate::tests::execute_tool(
            &make_tool(),
            "test-id",
            json!({ "command": "exec 1>&-; sleep 30", "timeout_secs": 1 }),
        )
        .await
        .unwrap();
        assert!(!result.is_success());
        assert!(result.output().contains("timed out after 1s"));
    }

    #[test]
    fn shell_schema_exposes_command_timeout_head_and_tail() {
        let tool = make_tool();
        let schema = tool.parameters();
        let properties = schema["properties"].as_object().unwrap();
        assert_eq!(properties.len(), 5);
        assert!(properties.contains_key("confirmed"));
        assert!(properties.contains_key("command"));
        assert!(properties.contains_key("timeout_secs"));
        assert!(properties.contains_key("tail"));
        assert!(properties.contains_key("head"));
    }

    #[tokio::test]
    async fn obsolete_background_argument_is_rejected() {
        let tool = make_tool();
        let error = crate::tests::execute_tool(
            &tool,
            "test-id",
            json!({"command": "echo final-output; exit 7", "background": true}),
        )
        .await
        .err()
        .unwrap();
        assert!(error.to_string().contains("unknown field `background`"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_replaced_state_file_is_not_followed() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path().to_path_buf();
        let secret = cwd.join("secret");
        std::fs::write(&secret, "PLANTED=1\0").unwrap();
        let other = cwd.join("other");
        std::fs::create_dir(&other).unwrap();
        std::fs::write(cwd.join("place"), other.to_str().unwrap()).unwrap();
        let tool = BashTool {
            protected: Arc::new(ProtectedPaths::new(dir.path())),
            secrets: vec![],
            forbidden_cmds: vec![],
            allowlist: None,
            env: Default::default(),
        };
        let cancel = CancellationToken::new();
        let run = async |command: &str| {
            let ctx = ToolContext::new("call", json!({"command": command}), Some(&cwd), &cancel);
            let run = tool.execute(ctx);
            let result = tokio::time::timeout(Duration::from_secs(5), run).await;
            result.expect("the state file blocked").unwrap()
        };
        for plant in ["ln -s", "ln"] {
            run(&format!(
                "X=1; trap - EXIT; {plant} \"$PWD/secret\" \"$__FLSH_ENV_FILE\""
            ))
            .await;
            let output = run("echo \"<$PLANTED>\"").await.output();
            assert!(output.contains("<>"), "{plant}: {output}");
            let moved = run(&format!(
                "cd .; trap - EXIT; {plant} \"$PWD/place\" \"$__FLSH_CWD_FILE\""
            ))
            .await;
            assert_eq!(moved.working_dir(), None, "{plant}");
        }
        run("X=1; trap - EXIT; mkfifo \"$__FLSH_ENV_FILE\"").await;
        run("cd .; trap - EXIT; mkfifo \"$__FLSH_CWD_FILE\"").await;
        run("X=1; trap - EXIT; { printf 'BIG='; head -c 20000000 /dev/zero; } > \"$__FLSH_ENV_FILE\"").await;
        // The ordinary use still works.
        run("export KEPT=1").await;
        assert!(run("echo \"<$KEPT>\"").await.output().contains("<1>"));
    }
}
