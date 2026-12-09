//! Shell tasks that outlive a turn and remain owned by the tool registry.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Context;
use async_trait::async_trait;
use flashmind_types::tool::{Tool, ToolContext, ToolResult};
use flashmind_types::utils::truncate_utf8;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::bash::{BashTool, CommandDir, strip_redundant_cd};
use crate::process_group::ProcessGroup;

const MAX_JOBS: usize = 32;
const MAX_LINES: usize = 100;
const MAX_LINE_BYTES: usize = 1000;

/// How a background job ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobEnd {
    Completed,
    Failed,
    /// Cancelled, by [`Jobs::stop`] or by the `process` tool.
    Stopped,
}

/// A change in the background jobs of a tool registry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobEvent {
    /// A job runs in the background: it was started with
    /// `run_in_background`, or a foreground command moved there.
    Started {
        id: Uuid,
        tool_call_id: String,
        command: String,
    },
    /// A job that was announced as started has ended. Sent once, after
    /// `Started`.
    Ended {
        id: Uuid,
        end: JobEnd,
        /// The tail of the output, for a job that did not complete.
        summary: Option<String>,
    },
}

#[derive(Default)]
struct ProcessState {
    lines: VecDeque<String>,
    /// Lines the job has printed, including those `lines` no longer holds.
    printed: usize,
    /// `printed` when `process` last returned this job's output.
    read: usize,
    /// `process` has returned the job's result.
    result_read: bool,
    result: Option<ToolResult>,
    progress: Option<UnboundedSender<String>>,
    background: bool,
    /// `Started` was sent, so the end of the job is sent too.
    announced: bool,
    end: Option<JobEnd>,
}

impl ProcessState {
    fn output(&self, id: Uuid) -> String {
        let status = match &self.result {
            None => "running",
            Some(result) if result.is_success() => "completed",
            Some(_) => "failed or stopped",
        };
        let mut output = format!("Process {id}: {status}");
        for line in &self.lines {
            output.push('\n');
            output.push_str(line);
        }
        if let Some(result) = &self.result {
            output.push('\n');
            output.push_str(&result.output());
        }
        output
    }

    /// The status line and the output `process` has not returned before,
    /// or with `all` everything still retained. Marks it as returned, so
    /// polling a job does not resend its whole log each time.
    fn unread_output(&mut self, id: Uuid, all: bool) -> String {
        let status = match &self.result {
            None => "running",
            Some(result) if result.is_success() => "completed",
            Some(_) => "failed or stopped",
        };
        let mut output = format!("Process {id}: {status}");
        let shown = if all {
            self.lines.len()
        } else {
            (self.printed - self.read).min(self.lines.len())
        };
        let earlier = self.printed - shown;
        if earlier > 0 {
            let unit = if earlier == 1 { "line" } else { "lines" };
            if all {
                output.push_str(&format!(
                    "\n[{earlier} earlier {unit} no longer kept; only the last {MAX_LINES} are]"
                ));
            } else {
                let lost = earlier.saturating_sub(self.read);
                let lost = if lost > 0 {
                    format!(", {lost} of them dropped before they were read")
                } else {
                    String::new()
                };
                output.push_str(&format!(
                    "\n[{earlier} earlier {unit} not shown{lost}; pass all=true to get the last {MAX_LINES} lines again]"
                ));
            }
        }
        for line in self.lines.range(self.lines.len() - shown..) {
            output.push('\n');
            output.push_str(line);
        }
        if let Some(result) = &self.result
            && (all || !self.result_read)
        {
            output.push('\n');
            output.push_str(&result.output());
            self.result_read = true;
        }
        self.read = self.printed;
        output
    }
}

/// A foreground command's shell exited and left processes running.
struct Orphaned {
    result: ToolResult,
    group: ProcessGroup,
    /// Answered with the group when the job takes it over. Dropped unanswered,
    /// the foreground has released the group or gone.
    adopt: oneshot::Sender<ProcessGroup>,
}

struct BackgroundJob {
    id: Uuid,
    cancel: CancellationToken,
    state: Arc<Mutex<ProcessState>>,
    task: Option<JoinHandle<ToolResult>>,
    /// Becomes true once the job has recorded its result.
    finished: watch::Receiver<bool>,
}

impl BackgroundJob {
    fn is_finished(&self) -> bool {
        self.task.as_ref().is_some_and(JoinHandle::is_finished)
            || self
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .result
                .is_some()
    }
}

impl Drop for BackgroundJob {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .progress = None;
        if let Some(task) = &self.task {
            task.abort();
        }
    }
}

#[derive(Default)]
struct Processes {
    jobs: Mutex<Vec<BackgroundJob>>,
    observer: Mutex<Option<UnboundedSender<JobEvent>>>,
    /// Jobs still running when the session ends are left running.
    outlive_session: AtomicBool,
    /// Milliseconds after which a foreground command with no timeout moves
    /// to the background; zero leaves it in the foreground.
    background_after_ms: AtomicU64,
}

impl Processes {
    fn notify(&self, event: JobEvent) {
        let mut observer = self.observer.lock().unwrap_or_else(|e| e.into_inner());
        if observer
            .as_ref()
            .is_some_and(|observer| observer.send(event).is_err())
        {
            *observer = None;
        }
    }

    /// Announces `job` as a background job, and its end if it has come.
    /// The job's own task sends the end once this has run.
    fn announce(&self, job: &BackgroundJob, tool_call_id: &str, command: &str) {
        self.notify(JobEvent::Started {
            id: job.id,
            tool_call_id: tool_call_id.to_owned(),
            command: command.to_owned(),
        });
        let ended = {
            let mut state = job.state.lock().unwrap_or_else(|e| e.into_inner());
            state.announced = true;
            ended_event(job.id, &state)
        };
        if let Some(event) = ended {
            self.notify(event);
        }
    }
}

/// The `Ended` event of a finished job, when it was announced.
fn ended_event(id: Uuid, state: &ProcessState) -> Option<JobEvent> {
    let (end, result) = (state.end?, state.result.as_ref()?);
    let summary = (end != JobEnd::Completed).then(|| result.output());
    state
        .announced
        .then_some(JobEvent::Ended { id, end, summary })
}

/// A handle on the background jobs of one tool registry, for a client that
/// reports them and stops them.
#[derive(Clone)]
pub struct Jobs {
    processes: Arc<Processes>,
}

impl Jobs {
    /// The job events from now on. Only the latest subscriber gets them.
    pub fn subscribe(&self) -> UnboundedReceiver<JobEvent> {
        // Unbounded: one small event per job change, drained by its owner
        // as they come, and at most 32 jobs run at once.
        let (events, receiver) = mpsc::unbounded_channel();
        *self
            .processes
            .observer
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(events);
        receiver
    }

    /// Stops a running job. False when `id` names no running job.
    pub fn stop(&self, id: Uuid) -> bool {
        let jobs = self
            .processes
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(job) = jobs.iter().find(|job| job.id == id) else {
            return false;
        };
        if job.is_finished() {
            return false;
        }
        job.cancel.cancel();
        true
    }

    /// Tells the model that background jobs keep running after the session
    /// ends. The owner must then end the process without dropping the jobs,
    /// since a dropped job kills its process: see [`Jobs::running`].
    pub fn outlive_session(&self) {
        self.processes
            .outlive_session
            .store(true, Ordering::Relaxed);
    }

    /// Moves a foreground command that sets no timeout to the background
    /// once it has run for `after`, so a long command returns control.
    pub fn background_after(&self, after: Duration) {
        let millis = u64::try_from(after.as_millis()).unwrap_or(u64::MAX);
        self.processes
            .background_after_ms
            .store(millis, Ordering::Relaxed);
    }

    /// The status line and last `lines` lines of output of a retained job.
    pub fn tail(&self, id: Uuid, lines: usize) -> Option<String> {
        let jobs = self
            .processes
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let job = jobs.iter().find(|job| job.id == id)?;
        let output = job
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .output(id);
        let mut all = output.lines();
        let status = all.next().unwrap_or_default();
        let rest: Vec<&str> = all.collect();
        let start = rest.len().saturating_sub(lines);
        Some(
            std::iter::once(status)
                .chain(rest[start..].iter().copied())
                .collect::<Vec<_>>()
                .join("\n"),
        )
    }

    /// The number of jobs still running.
    pub fn running(&self) -> usize {
        self.processes
            .jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|job| !job.is_finished())
            .count()
    }
}

fn make_room(jobs: &mut Vec<BackgroundJob>) -> bool {
    if jobs.len() < MAX_JOBS {
        return true;
    }
    if let Some(index) = jobs.iter().position(BackgroundJob::is_finished) {
        jobs.remove(index);
        return true;
    }
    false
}

fn background_result(call_id: &str, id: Uuid) -> ToolResult {
    ToolResult::success(
        call_id,
        format!(
            "Started background process {id}. Use process with action=wait to wait for it to finish, action=status to read its output, or action=stop to stop it. Startup has not been verified."
        ),
    )
}

macro_rules! exec_description {
    ($lifetime:literal) => {
        concat!(
            "Execute a shell command using bash, or sh if bash is unavailable. Set run_in_background=true for servers, watchers, or other long-running commands. \
            Background execution returns a process ID immediately; use process to read output or stop it. \
            Run the command directly, without nohup, setsid, or a trailing &. ",
            $lifetime,
            " Starting a task does not confirm readiness: check its output and verify the service before reporting success. \
            Foreground commands return stdout and stderr with the exit code and have no timeout by default. \
            Set timeout_secs for an optional limit (max 1800). \
            Set head and/or tail to limit returned output (at most 1000 lines total). \
            Commands already start in your working directory. Do not prefix them with cd to that directory."
        )
    };
}

const EXEC_DESCRIPTION: &str = exec_description!(
    "Background tasks survive turn cancellation and stop when this agent session exits."
);
const EXEC_DESCRIPTION_OUTLIVING: &str = exec_description!(
    "Background tasks survive turn cancellation and keep running after this agent session exits, so a service started this way stays up when you finish."
);

/// `command` with its output sent to `log`, which is followed into the job's
/// pipe. The job reads its output as before, but the command never writes to
/// that pipe, so it keeps running cleanly once this process, the pipe's reader,
/// has exited. The command shares the shell's process group, so stopping the
/// job still stops it, and the job exits with the command's status.
fn outliving_command(command: &str, log: &Path) -> String {
    let log = format!("'{}'", log.display().to_string().replace('\'', r"'\''"));
    format!(
        "{{ {command}\n}} > {log} 2>&1 & pid=$!\n\
        if tail --pid=$pid -n 0 /dev/null 2>/dev/null; then\n\
        tail -n +1 -F --pid=$pid {log} 2>/dev/null; wait $pid\n\
        else\n\
        tail -n +1 -f {log} 2>/dev/null & follow=$!; wait $pid; status=$?; kill $follow 2>/dev/null; exit $status\n\
        fi"
    )
}

/// Shell execution with optional background tasks.
pub struct BackgroundExecTool {
    shell: Arc<BashTool>,
    processes: Arc<Processes>,
}

impl BackgroundExecTool {
    pub fn new(shell: Arc<BashTool>) -> Self {
        Self {
            shell,
            processes: Arc::new(Processes::default()),
        }
    }

    pub fn jobs(&self) -> Jobs {
        Jobs {
            processes: self.processes.clone(),
        }
    }

    pub fn process_tool(&self) -> ProcessTool {
        ProcessTool {
            processes: self.processes.clone(),
        }
    }

    fn spawn_job(
        &self,
        id: Uuid,
        ctx: &ToolContext<'_>,
        cwd: PathBuf,
        foreground: bool,
    ) -> (BackgroundJob, oneshot::Receiver<Orphaned>) {
        let cancel = CancellationToken::new();
        let state = Arc::new(Mutex::new(ProcessState {
            progress: if foreground {
                ctx.progress_sender()
            } else {
                None
            },
            background: !foreground,
            ..ProcessState::default()
        }));
        let task_state = state.clone();
        // Weak: the jobs own their tasks, and a task must not keep them alive.
        let processes = Arc::downgrade(&self.processes);
        let job_id = id;
        let task_cancel = cancel.clone();
        let shell = self.shell.clone();
        let call_id = ctx.tool_call_id.to_owned();
        let args = ctx.args.clone();
        let retain_preview = args.get("head").is_some() || args.get("tail").is_some();
        let (finish, finished) = watch::channel(false);
        // Only a job still in the foreground has a reader: a job that is
        // already in the background keeps its leftovers without asking.
        let (orphan_sender, orphan_receiver) = oneshot::channel();
        let task = tokio::spawn(async move {
            let context = ToolContext::new(&call_id, args, Some(&cwd), &task_cancel);
            let output_state = task_state.clone();
            let capture = move |line: &str| {
                let mut state = output_state.lock().unwrap_or_else(|e| e.into_inner());
                if state.lines.len() == MAX_LINES {
                    state.lines.pop_front();
                }
                state.printed += 1;
                state
                    .lines
                    .push_back(truncate_utf8(line, MAX_LINE_BYTES).to_owned());
                if let Some(progress) = &state.progress
                    && progress.send(line.to_owned()).is_err()
                {
                    state.progress = None;
                }
                !state.background || retain_preview
            };
            let (result, group) = match shell.execute_with_output(context, Some(&capture)).await {
                Ok(executed) => executed,
                Err(error) => (
                    ToolResult::failure(&call_id, format!("Background command failed: {error:#}")),
                    None,
                ),
            };
            // The job runs until what the shell left running has exited.
            // Its result is not recorded before, so the job counts as running.
            if let Some(group) = group {
                let (adopt, adopted) = oneshot::channel();
                let group = match orphan_sender.send(Orphaned {
                    result: result.clone(),
                    group,
                    adopt,
                }) {
                    Ok(()) => adopted.await.ok(),
                    Err(orphaned) => Some(orphaned.group),
                };
                if let Some(mut group) = group {
                    // Stopping the job kills the group when it drops here.
                    tokio::select! {
                        biased;
                        () = task_cancel.cancelled() => {}
                        () = group.exited() => {}
                    }
                }
            }
            let output = result.output();
            let output = truncate_utf8(&output, MAX_LINE_BYTES).to_owned();
            let summary = if result.is_success() {
                ToolResult::success(&call_id, output)
            } else {
                ToolResult::failure(&call_id, output)
            };
            let ended = {
                let mut state = task_state.lock().unwrap_or_else(|e| e.into_inner());
                state.progress = None;
                state.end = Some(if task_cancel.is_cancelled() {
                    JobEnd::Stopped
                } else if summary.is_success() {
                    JobEnd::Completed
                } else {
                    JobEnd::Failed
                });
                state.result = Some(summary);
                ended_event(job_id, &state)
            };
            finish.send_replace(true);
            if let (Some(event), Some(processes)) = (ended, processes.upgrade()) {
                processes.notify(event);
            }
            result
        });
        let job = BackgroundJob {
            id,
            cancel,
            state,
            task: Some(task),
            finished,
        };
        (job, orphan_receiver)
    }
}

#[derive(Deserialize)]
struct ExecArgs {
    command: String,
    #[serde(default)]
    run_in_background: bool,
    #[serde(default)]
    confirmed: bool,
}

#[async_trait]
impl Tool for BackgroundExecTool {
    fn name(&self) -> &str {
        self.shell.name()
    }

    fn concurrent(&self) -> bool {
        false
    }

    fn supports_background(&self) -> bool {
        true
    }

    fn description(&self) -> &str {
        if self.processes.outlive_session.load(Ordering::Relaxed) {
            EXEC_DESCRIPTION_OUTLIVING
        } else {
            EXEC_DESCRIPTION
        }
    }

    fn parameters(&self) -> Value {
        let mut schema = self.shell.parameters();
        schema["properties"]["run_in_background"] = json!({
            "type": "boolean",
            "description": "Start a managed background task and return immediately. Defaults to false."
        });
        schema
    }

    fn max_output_bytes(&self) -> usize {
        self.shell.max_output_bytes()
    }

    fn max_output_lines(&self) -> usize {
        self.shell.max_output_lines()
    }

    fn humanize(&self, args: &Value) -> String {
        self.shell.humanize(args)
    }

    async fn execute(&self, mut ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        crate::utils::validate_tool_args(&ctx.args, &self.parameters())?;
        let args: ExecArgs = ctx.parse_args(self.name())?;
        if let Some(arguments) = ctx.args.as_object_mut() {
            arguments.remove("run_in_background");
        }
        let request = ctx.background_request().cloned();
        if !args.run_in_background && request.is_none() {
            return self.shell.execute(ctx).await;
        }
        if ctx.cancel_token().is_cancelled() {
            return Ok(ToolResult::failure(ctx.tool_call_id, "Cancelled"));
        }
        let dir = CommandDir::resolve(ctx.working_dir)?;
        let cwd = dir.path.clone();
        let command = strip_redundant_cd(&args.command, &cwd);
        if let Some(result) =
            self.shell
                .check_command(ctx.tool_call_id, command, &cwd, args.confirmed)
        {
            return Ok(result);
        }
        ctx.args["command"] = json!(command);
        if args.run_in_background {
            // Supply a default only when the caller did not choose an output limit.
            if ctx.args.get("head").is_none() && ctx.args.get("tail").is_none() {
                ctx.args["tail"] = json!(MAX_LINES);
            }
            let mut jobs = self
                .processes
                .jobs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !make_room(&mut jobs) {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    "Background process limit reached (32). Stop a process first.",
                ));
            }
            let id = Uuid::new_v4();
            if self.processes.outlive_session.load(Ordering::Relaxed) {
                let log = std::env::temp_dir().join(format!("flsh-job-{id}.log"));
                ctx.args["command"] = json!(outliving_command(command, &log));
            }
            let (job, _) = self.spawn_job(id, &ctx, cwd, false);
            self.processes.announce(&job, ctx.tool_call_id, command);
            jobs.push(job);
            return Ok(dir.report(background_result(ctx.tool_call_id, id)));
        }
        let request = request.context("foreground execution requires a background control")?;
        let (mut job, mut orphaned) = self.spawn_job(Uuid::new_v4(), &ctx, cwd, true);
        let after = match self.processes.background_after_ms.load(Ordering::Relaxed) {
            0 => None,
            _ if ctx.args.get("timeout_secs").is_some() => None,
            millis => Some(Duration::from_millis(millis)),
        };
        let automatic = async move {
            match after {
                Some(after) => tokio::time::sleep(after).await,
                None => std::future::pending().await,
            }
        };
        tokio::pin!(automatic);
        let mut can_background = true;
        // False once the job ended without leftovers to adopt.
        let mut watch_orphans = true;
        loop {
            let mut orphan = None;
            let automatic = tokio::select! {
                biased;
                () = ctx.cancel_token().cancelled() => {
                    return Ok(ToolResult::failure(ctx.tool_call_id, "Cancelled"));
                }
                result = job.task.as_mut().context("foreground execution has no task")? => {
                    return result.context("foreground command task failed").map(|result| dir.report(result));
                }
                () = request.requested(), if can_background => false,
                () = &mut automatic, if can_background => true,
                received = &mut orphaned, if watch_orphans => {
                    match received {
                        Ok(left) => {
                            orphan = Some(left);
                            false
                        }
                        Err(_) => {
                            watch_orphans = false;
                            continue;
                        }
                    }
                }
            };
            let mut jobs = self
                .processes
                .jobs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !make_room(&mut jobs) {
                if let Some(left) = orphan.take() {
                    // Left running and untracked, as a command's leftovers were
                    // before jobs could adopt them.
                    left.group.release();
                    let mut result = left.result;
                    result.append_text(&format!(
                        "\n[Processes this command left running were not tracked: the background process limit ({MAX_JOBS}) was reached.]"
                    ));
                    return Ok(dir.report(result));
                }
                ctx.progress("Background process limit reached (32). This command is still running in the foreground.");
                can_background = false;
                continue;
            }
            {
                let mut state = job.state.lock().unwrap_or_else(|e| e.into_inner());
                state.progress = None;
                state.background = true;
            }
            let id = job.id;
            self.processes.announce(&job, ctx.tool_call_id, command);
            jobs.push(job);
            if let Some(left) = orphan {
                let mut result = left.result;
                result.append_text(&format!(
                    "\n[Processes this command left running continue as background process {id}. Use process with action=status or action=stop.]"
                ));
                let _ = left.adopt.send(left.group);
                return Ok(dir.report(result));
            }
            // Leftovers that arrived as the command was moved to the background.
            // Closed first, so leftovers that come later go back to the job
            // instead of being dropped here, which would kill them.
            orphaned.close();
            if let Ok(left) = orphaned.try_recv() {
                let _ = left.adopt.send(left.group);
            }
            if automatic {
                let secs = after.map_or(0, |after| after.as_secs());
                return Ok(dir.report(ToolResult::success(
                    ctx.tool_call_id,
                    format!(
                        "Still running after {secs} s, so it continues as background process {id}. Use process with action=status to read its output so far, or action=stop to stop it. Set timeout_secs on a command to keep it in the foreground."
                    ),
                )));
            }
            return Ok(dir.report(background_result(ctx.tool_call_id, id)));
        }
    }
}

/// Read output and stop shell tasks started with `exec`.
pub struct ProcessTool {
    processes: Arc<Processes>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Action {
    List,
    Status,
    Wait,
    Stop,
}

const DEFAULT_WAIT_SECS: u64 = 60;
const MAX_WAIT_SECS: u64 = 600;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProcessArgs {
    action: Action,
    id: Option<Uuid>,
    timeout_secs: Option<u64>,
    #[serde(default)]
    all: bool,
}

#[async_trait]
impl Tool for ProcessTool {
    fn name(&self) -> &str {
        "process"
    }

    fn concurrent(&self) -> bool {
        false
    }

    fn description(&self) -> &str {
        "List background shell tasks, read their latest output and completion status, wait for one to finish, or stop one. \
        Use the process ID returned by exec. wait returns when the task finishes or after timeout_secs (default 60, max 600), whichever comes first. \
        The status, wait and stop actions return only output that earlier calls did not return; set all=true for all retained output. \
        Output retains the last 100 lines. \
        Up to 32 tasks are retained; completed tasks may be removed when new tasks start."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "action": { "type": "string", "enum": ["list", "status", "wait", "stop"] },
                "id": { "type": "string", "description": "Process ID, required for status, wait and stop." },
                "timeout_secs": { "type": "integer", "minimum": 1, "maximum": MAX_WAIT_SECS, "description": "Longest time wait blocks, in seconds. Defaults to 60." },
                "all": { "type": "boolean", "description": "Return all retained output, not only what earlier calls did not return. Defaults to false." }
            },
            "required": ["action"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ProcessArgs = ctx.parse_args(self.name())?;
        if matches!(args.action, Action::List) && ctx.args.get("id").is_some() {
            anyhow::bail!("id is not supported by list");
        }
        if !matches!(args.action, Action::Wait) && args.timeout_secs.is_some() {
            anyhow::bail!("timeout_secs is only supported by wait");
        }
        if matches!(args.action, Action::List) && args.all {
            anyhow::bail!("all is not supported by list");
        }
        let state;
        let task;
        let id;
        let mut finished;
        {
            let mut jobs = self
                .processes
                .jobs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if matches!(args.action, Action::List) {
                let output = jobs
                    .iter()
                    .map(|job| {
                        let status = if job.is_finished() {
                            "finished"
                        } else {
                            "running"
                        };
                        format!("{}: {status}", job.id)
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                return Ok(ToolResult::success(
                    ctx.tool_call_id,
                    if output.is_empty() {
                        "No background processes.".to_owned()
                    } else {
                        output
                    },
                ));
            }
            let Some(requested_id) = args.id else {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    "id is required for status, wait and stop",
                ));
            };
            id = requested_id;
            let Some(job) = jobs.iter_mut().find(|job| job.id == id) else {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    "Unknown background process ID",
                ));
            };
            state = job.state.clone();
            finished = job.finished.clone();
            if matches!(args.action, Action::Stop) {
                job.cancel.cancel();
            }
            task = if matches!(args.action, Action::Stop) || job.is_finished() {
                job.task.take()
            } else {
                None
            };
        }
        // A finished job's task was taken above, so only a running one is waited for.
        let wait = matches!(args.action, Action::Wait) && task.is_none();
        if let Some(task) = task
            && let Err(error) = task.await
        {
            state.lock().unwrap_or_else(|e| e.into_inner()).result = Some(ToolResult::failure(
                ctx.tool_call_id,
                format!("Background process task failed: {error}"),
            ));
        }
        if wait {
            let limit = args
                .timeout_secs
                .unwrap_or(DEFAULT_WAIT_SECS)
                .clamp(1, MAX_WAIT_SECS);
            tokio::select! {
                // An error means the job is gone, which also ends the wait.
                _ = finished.wait_for(|done| *done) => {}
                () = tokio::time::sleep(std::time::Duration::from_secs(limit)) => {}
                () = ctx.cancel_token().cancelled() => {
                    return Ok(ToolResult::failure(ctx.tool_call_id, "Cancelled"));
                }
            }
        }
        let output = state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .unread_output(id, args.all);
        Ok(ToolResult::success(ctx.tool_call_id, output))
    }
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn exec_preserves_output_limits_and_rejects_unknown_arguments() {
        let dir = tempdir().unwrap();
        let exec = BackgroundExecTool::new(Arc::new(shell(dir.path())));
        let cancel = CancellationToken::new();
        let cwd = dir.path().to_path_buf();
        for args in [
            json!({"command":"true","run_in_background":false,"typo":1}),
            json!({"command":"true","run_in_background":true,"typo":1}),
        ] {
            assert!(
                exec.execute(ToolContext::new("test", args, Some(&cwd), &cancel))
                    .await
                    .is_err()
            );
        }
        let result = exec.execute(ToolContext::new("test",json!({"command":"printf 'first\nsecond\nthird\n'","run_in_background":true,"head":1}),Some(&cwd),&cancel)).await.unwrap();
        assert!(result.is_success());
        let task = exec
            .processes
            .jobs
            .lock()
            .unwrap()
            .last_mut()
            .unwrap()
            .task
            .take()
            .unwrap();
        let output = task.await.unwrap().output();
        assert!(output.contains("first"));
        assert!(!output.contains("second"));
        let process = exec.process_tool();
        assert!(
            process
                .execute(ToolContext::new(
                    "test",
                    json!({"action":"list","id":Uuid::new_v4()}),
                    Some(&cwd),
                    &cancel
                ))
                .await
                .is_err()
        );
    }

    #[test]
    fn process_rejects_unknown_fields() {
        let error = serde_json::from_value::<super::ProcessArgs>(
            serde_json::json!({"unexpected_parameter":true}),
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("unknown field"));
    }

    use std::path::Path;
    use std::time::Duration;

    use flashmind_types::tool::{BackgroundRequest, CommandAllowList, ForbiddenCmd};
    use tempfile::tempdir;

    use super::*;
    use crate::protected::ProtectedPaths;

    fn shell(cwd: &Path) -> BashTool {
        BashTool {
            protected: Arc::new(ProtectedPaths::new(cwd)),
            secrets: vec!["example-secret".to_owned()],
            forbidden_cmds: Vec::new(),
            allowlist: None,
        }
    }

    fn process_id(result: &ToolResult) -> Uuid {
        assert!(result.is_success(), "{}", result.output());
        result
            .output()
            .split_whitespace()
            .nth(3)
            .unwrap()
            .trim_end_matches('.')
            .parse()
            .unwrap()
    }

    #[tokio::test]
    async fn foreground_commands_still_return_their_output_and_exit_status() {
        let cwd = tempdir().unwrap();
        let exec = BackgroundExecTool::new(Arc::new(shell(cwd.path())));
        let cancel = CancellationToken::new();
        let request = BackgroundRequest::default();
        let result = exec
            .execute(
                ToolContext::new(
                    "test",
                    json!({
                        "command": "printf 'example-secret'; exit 7"
                    }),
                    None,
                    &cancel,
                )
                .with_background_request(&request),
            )
            .await
            .unwrap();
        assert!(!result.is_success());
        assert_eq!(result.output(), "[exit code: 7]\n[REDACTED]");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn backgrounding_keeps_the_process_and_releases_live_output() {
        use tokio::io::AsyncWriteExt;
        use tokio::process::Command;
        use tokio::sync::mpsc;

        let directory = tempdir().unwrap();
        let cwd = directory.path().to_path_buf();
        assert!(
            Command::new("mkfifo")
                .arg("control")
                .current_dir(&cwd)
                .status()
                .await
                .unwrap()
                .success()
        );
        let mut control = tokio::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(cwd.join("control"))
            .await
            .unwrap();
        let exec = Arc::new(BackgroundExecTool::new(Arc::new(shell(&cwd))));
        let process = exec.process_tool();
        let request = BackgroundRequest::default();
        let task_request = request.clone();
        let turn_cancel = CancellationToken::new();
        let task_cancel = turn_cancel.clone();
        let task_exec = exec.clone();
        let task_cwd = cwd.clone();
        let (progress, mut output) = mpsc::unbounded_channel();
        let foreground = tokio::spawn(async move {
            let command = "printf 'launched\\n' >> launches; exec 3<>control; printf 'ready\\n'; read -r line <&3; printf 'finished\\n'";
            task_exec
                .execute(
                    ToolContext::new(
                        "command",
                        json!({"command": command}),
                        Some(&task_cwd),
                        &task_cancel,
                    )
                    .with_background_request(&task_request)
                    .with_progress(progress),
                )
                .await
                .unwrap()
        });
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), output.recv())
                .await
                .unwrap()
                .as_deref(),
            Some("ready")
        );
        request.request();
        let result = tokio::time::timeout(Duration::from_secs(5), foreground)
            .await
            .unwrap()
            .unwrap();
        let id = process_id(&result);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), output.recv())
                .await
                .unwrap(),
            None
        );
        turn_cancel.cancel();
        control.write_all(b"finish\n").await.unwrap();
        let task = exec.processes.jobs.lock().unwrap()[0].task.take().unwrap();
        let result = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        assert!(result.is_success(), "{}", result.output());
        assert_eq!(
            tokio::fs::read_to_string(cwd.join("launches"))
                .await
                .unwrap(),
            "launched\n"
        );
        let result = crate::tests::execute_tool(
            &process,
            "status",
            json!({
                "action": "status", "id": id.to_string()
            }),
        )
        .await
        .unwrap();
        assert!(result.output().contains("finished"));
        assert!(result.output().contains("[exit code: 0]"));
    }

    #[tokio::test]
    async fn background_completion_retains_output_redaction_and_failure() {
        let cwd = tempdir().unwrap();
        let exec = BackgroundExecTool::new(Arc::new(shell(cwd.path())));
        let process = exec.process_tool();
        let result = crate::tests::execute_tool(
            &exec,
            "test",
            json!({
                "command": "printf 'example-secret\\n'; exit 7",
                "run_in_background": true
            }),
        )
        .await
        .unwrap();
        let id = process_id(&result);
        let task = exec.processes.jobs.lock().unwrap()[0].task.take().unwrap();
        tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .unwrap()
            .unwrap();
        let result = crate::tests::execute_tool(
            &process,
            "status",
            json!({
                "action": "status", "id": id.to_string()
            }),
        )
        .await
        .unwrap();
        let output = result.output();
        assert!(output.contains("failed or stopped"));
        assert!(output.contains("[exit code: 7]"));
        assert!(output.contains("[REDACTED]"));
        assert!(!output.contains("example-secret"));
    }

    #[tokio::test]
    async fn jobs_report_their_start_before_their_end_even_when_they_end_at_once() {
        let cwd = tempdir().unwrap();
        let exec = BackgroundExecTool::new(Arc::new(shell(cwd.path())));
        let mut events = exec.jobs().subscribe();
        let result = crate::tests::execute_tool(
            &exec,
            "test",
            json!({ "command": "exit 3", "run_in_background": true }),
        )
        .await
        .unwrap();
        let id = process_id(&result);
        assert_eq!(
            events.recv().await,
            Some(JobEvent::Started {
                id,
                tool_call_id: "test".to_owned(),
                command: "exit 3".to_owned(),
            })
        );
        let Some(JobEvent::Ended { id: ended, end, .. }) = events.recv().await else {
            panic!("the job should report its end");
        };
        assert_eq!((ended, end), (id, JobEnd::Failed));
    }

    #[tokio::test]
    async fn background_commands_require_approval_and_respect_forbidden_commands() {
        struct Deny;
        impl CommandAllowList for Deny {
            fn is_allowed(&self, _: &str) -> bool {
                false
            }
            fn add_session_pattern(&self, _: &str) {}
        }

        let cwd = tempdir().unwrap();
        let mut bash = shell(cwd.path());
        bash.allowlist = Some(Arc::new(Deny));
        bash.forbidden_cmds.push(ForbiddenCmd {
            command: "forbidden-command".to_owned(),
            reason: "blocked".to_owned(),
            reconsider: false,
        });
        let exec = BackgroundExecTool::new(Arc::new(bash));
        for command in ["printf ready", "forbidden-command"] {
            let result = crate::tests::execute_tool(
                &exec,
                "test",
                json!({
                    "command": command, "run_in_background": true
                }),
            )
            .await
            .unwrap();
            if command == "forbidden-command" {
                assert_eq!(result.output(), "Forbidden: blocked");
            } else {
                assert!(result.is_interrupt());
                assert!(
                    result
                        .payload()
                        .unwrap()
                        .as_any()
                        .downcast_ref::<crate::bash::CommandApproval>()
                        .is_some()
                );
            }
            assert!(exec.processes.jobs.lock().unwrap().is_empty());
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn background_command_survives_turn_cancellation_and_stops_on_request_or_drop() {
        use std::process::Stdio;

        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        use tokio::process::Command;

        for stop_with_tool in [true, false] {
            let directory = tempdir().unwrap();
            let cwd = directory.path().to_path_buf();
            assert!(
                Command::new("mkfifo")
                    .args(["ready", "hold"])
                    .current_dir(&cwd)
                    .status()
                    .await
                    .unwrap()
                    .success()
            );
            let mut control = tokio::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(cwd.join("hold"))
                .await
                .unwrap();
            let mut reader = Command::new("cat")
                .arg("ready")
                .current_dir(&cwd)
                .stdout(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .unwrap();
            let mut ready = BufReader::new(reader.stdout.take().unwrap()).lines();
            let exec = BackgroundExecTool::new(Arc::new(shell(&cwd)));
            let process = exec.process_tool();
            let turn_cancel = CancellationToken::new();
            let result = exec
            .execute(ToolContext::new(
                "start",
                json!({
                    "command": "exec 3<>hold; exec 4>ready; printf 'ready\\n' >&4; while read -r line <&3; do printf '%s\\n' \"$line\" >&4; done",
                    "run_in_background": true
                }),
                Some(&cwd),
                &turn_cancel,
            ))
            .await
            .unwrap();
            let id = process_id(&result);
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(5), ready.next_line())
                    .await
                    .unwrap()
                    .unwrap()
                    .as_deref(),
                Some("ready")
            );
            turn_cancel.cancel();
            control.write_all(b"alive\n").await.unwrap();
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(5), ready.next_line())
                    .await
                    .unwrap()
                    .unwrap()
                    .as_deref(),
                Some("alive")
            );
            let result = crate::tests::execute_tool(
                &process,
                "status",
                json!({
                    "action": "status", "id": id.to_string()
                }),
            )
            .await
            .unwrap();
            assert!(result.output().contains(": running"));
            if stop_with_tool {
                let stopped = tokio::time::timeout(
                    Duration::from_secs(5),
                    crate::tests::execute_tool(
                        &process,
                        "stop",
                        json!({
                            "action": "stop", "id": id.to_string()
                        }),
                    ),
                )
                .await
                .unwrap()
                .unwrap();
                assert!(stopped.output().contains("Cancelled"));
                let result = crate::tests::execute_tool(
                    &process,
                    "list",
                    json!({
                        "action": "list"
                    }),
                )
                .await
                .unwrap();
                assert!(result.output().contains(&format!("{id}: finished")));
            } else {
                drop(exec);
                drop(process);
            }
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(5), ready.next_line())
                    .await
                    .unwrap()
                    .unwrap(),
                None
            );
            assert!(reader.wait().await.unwrap().success());
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn outliving_jobs_write_to_a_file_and_keep_their_exit_status() {
        for outlive in [false, true] {
            let cwd = tempdir().unwrap();
            let exec = BackgroundExecTool::new(Arc::new(shell(cwd.path())));
            if outlive {
                exec.jobs().outlive_session();
            }
            let result = crate::tests::execute_tool(
                &exec,
                "test",
                json!({
                    "command": "readlink /proc/self/fd/1; readlink /proc/self/fd/2 >&2; exit 7",
                    "run_in_background": true
                }),
            )
            .await
            .unwrap();
            let id = process_id(&result);
            let task = exec.processes.jobs.lock().unwrap()[0].task.take().unwrap();
            tokio::time::timeout(Duration::from_secs(5), task)
                .await
                .unwrap()
                .unwrap();
            let status = crate::tests::execute_tool(
                &exec.process_tool(),
                "status",
                json!({ "action": "status", "id": id.to_string() }),
            )
            .await
            .unwrap()
            .output();
            assert!(status.contains("[exit code: 7]"), "{status}");
            let log = format!("flsh-job-{id}.log");
            // Status repeats the live lines in the final result.
            let targets: std::collections::BTreeSet<&str> = status
                .lines()
                .filter(|line| line.contains("pipe:[") || line.contains(&log))
                .collect();
            // Both streams share one log, or each has its own pipe.
            assert_eq!(targets.len(), if outlive { 1 } else { 2 }, "{status}");
            assert!(
                targets.iter().all(|line| line.contains(&log) == outlive),
                "{status}"
            );
            if outlive {
                std::fs::remove_file(std::env::temp_dir().join(log)).unwrap();
            }
        }
    }

    #[tokio::test]
    async fn long_foreground_commands_move_to_the_background_unless_timed() {
        let cwd = tempdir().unwrap();
        let exec = BackgroundExecTool::new(Arc::new(shell(cwd.path())));
        let jobs = exec.jobs();
        jobs.background_after(Duration::from_millis(200));
        let cancel = CancellationToken::new();
        let run = |args: Value| {
            let request = BackgroundRequest::default();
            let exec = &exec;
            let cancel = &cancel;
            async move {
                exec.execute(
                    ToolContext::new("test", args, None, cancel).with_background_request(&request),
                )
                .await
                .unwrap()
            }
        };

        let moved = run(json!({ "command": "sleep 30" })).await;
        assert!(
            moved.output().starts_with("Still running after"),
            "{}",
            moved.output()
        );
        assert_eq!(jobs.running(), 1);
        let id = moved
            .output()
            .split("background process ")
            .nth(1)
            .and_then(|rest| rest.split('.').next())
            .unwrap()
            .parse()
            .unwrap();
        assert!(jobs.stop(id));

        let timed = run(json!({ "command": "sleep 0.5; printf done", "timeout_secs": 10 })).await;
        assert!(timed.is_success(), "{}", timed.output());
        assert!(timed.output().contains("done"), "{}", timed.output());
    }

    #[tokio::test]
    async fn wait_returns_when_the_job_finishes_or_its_timeout_passes() {
        let cwd = tempdir().unwrap();
        let exec = BackgroundExecTool::new(Arc::new(shell(cwd.path())));
        let process = exec.process_tool();
        let start = |command: &'static str| {
            crate::tests::execute_tool(
                &exec,
                "test",
                json!({ "command": command, "run_in_background": true }),
            )
        };
        let wait = |id: Uuid, secs: u64| {
            crate::tests::execute_tool(
                &process,
                "wait",
                json!({ "action": "wait", "id": id.to_string(), "timeout_secs": secs }),
            )
        };

        let quick = process_id(&start("sleep 0.3; printf finished").await.unwrap());
        let done = tokio::time::timeout(Duration::from_secs(5), wait(quick, 30))
            .await
            .unwrap()
            .unwrap()
            .output();
        assert!(done.contains(": completed"), "{done}");
        assert!(done.contains("finished"), "{done}");

        let slow = process_id(&start("sleep 30").await.unwrap());
        let pending = tokio::time::timeout(Duration::from_secs(5), wait(slow, 1))
            .await
            .unwrap()
            .unwrap()
            .output();
        assert!(pending.contains(": running"), "{pending}");
        assert!(exec.jobs().stop(slow));

        assert!(
            crate::tests::execute_tool(
                &process,
                "status",
                json!({ "action": "status", "id": slow.to_string(), "timeout_secs": 1 }),
            )
            .await
            .is_err()
        );
    }

    #[tokio::test]
    async fn background_commands_fall_back_from_a_removed_working_directory() {
        let temp = tempdir().unwrap();
        let removed = temp.path().join("gone");
        let exec = BackgroundExecTool::new(Arc::new(shell(temp.path())));
        let cancel = CancellationToken::new();
        let result = exec
            .execute(ToolContext::new(
                "test",
                json!({"command": "pwd", "run_in_background": true}),
                Some(&removed),
                &cancel,
            ))
            .await
            .unwrap();
        let output = result.output();
        assert!(
            output.starts_with(&format!(
                "[The working directory {} no longer exists. This command ran in {}",
                removed.display(),
                temp.path().display()
            )),
            "{output}"
        );
        assert_eq!(result.working_dir(), Some(temp.path()));
        let task = exec.processes.jobs.lock().unwrap()[0].task.take().unwrap();
        let output = task.await.unwrap().output();
        assert_eq!(output, format!("[exit code: 0]\n{}", temp.path().display()));
    }

    #[tokio::test]
    async fn status_and_wait_return_only_output_not_returned_before() {
        let cwd = tempdir().unwrap();
        let go = cwd.path().join("go");
        let exec = BackgroundExecTool::new(Arc::new(shell(cwd.path())));
        let process = exec.process_tool();
        let command = format!(
            "echo one; echo two; while [ ! -e '{}' ]; do sleep 0.05; done; echo three",
            go.display()
        );
        let id = process_id(
            &crate::tests::execute_tool(
                &exec,
                "start",
                json!({ "command": command, "run_in_background": true }),
            )
            .await
            .unwrap(),
        );
        let call = |args: Value| crate::tests::execute_tool(&process, "process", args);
        let status = json!({ "action": "status", "id": id.to_string() });

        // Each poll returns only lines the ones before it did not.
        let mut seen = Vec::new();
        for _ in 0..100 {
            let output = call(status.clone()).await.unwrap().output();
            seen.extend(
                output
                    .lines()
                    .skip(1)
                    .filter(|line| !line.starts_with('['))
                    .map(str::to_owned),
            );
            if seen.iter().any(|line| line == "two") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(seen, ["one", "two"]);
        let returned = 2;

        std::fs::write(&go, "").unwrap();
        let done = call(json!({ "action": "wait", "id": id.to_string(), "timeout_secs": 30 }))
            .await
            .unwrap()
            .output();
        let done: Vec<_> = done.lines().collect();
        assert_eq!(
            done[..3],
            [
                format!("Process {id}: completed").as_str(),
                format!("[{returned} earlier lines not shown; pass all=true to get the last 100 lines again]").as_str(),
                "three",
            ],
            "{done:?}"
        );
        assert!(done[3].starts_with("[exit code: 0]"), "{done:?}");

        let again = call(status.clone()).await.unwrap().output();
        assert_eq!(
            again,
            format!(
                "Process {id}: completed\n[{} earlier lines not shown; pass all=true to get the last 100 lines again]",
                returned + 1
            )
        );

        let all = call(json!({ "action": "status", "id": id.to_string(), "all": true }))
            .await
            .unwrap()
            .output();
        assert!(all.contains("one\ntwo\nthree\n[exit code: 0]"), "{all}");
        assert!(!all.contains("not shown"), "{all}");
    }

    #[tokio::test]
    async fn outliving_jobs_are_described_and_counted_while_they_run() {
        let cwd = tempdir().unwrap();
        let exec = BackgroundExecTool::new(Arc::new(shell(cwd.path())));
        let jobs = exec.jobs();
        assert!(
            exec.description()
                .contains("stop when this agent session exits")
        );
        jobs.outlive_session();
        assert!(
            exec.description()
                .contains("keep running after this agent session exits")
        );

        let start = |command: &'static str| {
            crate::tests::execute_tool(
                &exec,
                "test",
                json!({ "command": command, "run_in_background": true }),
            )
        };
        let server = process_id(&start("sleep 30").await.unwrap());
        process_id(&start("exit 0").await.unwrap());
        let finished = exec.processes.jobs.lock().unwrap()[1].task.take().unwrap();
        tokio::time::timeout(Duration::from_secs(5), finished)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(jobs.running(), 1);

        assert!(jobs.stop(server));
        let stopped = exec.processes.jobs.lock().unwrap()[0].task.take().unwrap();
        tokio::time::timeout(Duration::from_secs(5), stopped)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(jobs.running(), 0);
    }

    /// Runs `command` in the foreground, with a background request available.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    async fn foreground(exec: &BackgroundExecTool, command: &str) -> ToolResult {
        let cancel = CancellationToken::new();
        let request = BackgroundRequest::default();
        tokio::time::timeout(
            Duration::from_secs(10),
            exec.execute(
                ToolContext::new("call", json!({ "command": command }), None, &cancel)
                    .with_background_request(&request),
            ),
        )
        .await
        .unwrap()
        .unwrap()
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn processes_left_running_by_a_foreground_command_become_a_background_job() {
        use tokio::io::Interest;
        use tokio::io::unix::AsyncFd;

        let cwd = tempdir().unwrap();
        let exec = BackgroundExecTool::new(Arc::new(shell(cwd.path())));
        let jobs = exec.jobs();
        let mut events = jobs.subscribe();
        let command = "sleep 30 > /dev/null 2>&1 & echo $!";
        let result = foreground(&exec, command).await;
        assert!(result.is_success(), "{}", result.output());
        let output = result.output();
        let pid: libc::pid_t = output.lines().nth(1).unwrap().parse().unwrap();
        let note = output.lines().last().unwrap();
        assert!(
            note.starts_with(
                "[Processes this command left running continue as background process "
            ),
            "{output}"
        );
        let Some(JobEvent::Started {
            id,
            tool_call_id,
            command: started,
        }) = events.recv().await
        else {
            panic!("the leftover should be announced as a job");
        };
        assert_eq!((tool_call_id.as_str(), started.as_str()), ("call", command));
        assert!(note.contains(&id.to_string()));
        assert_eq!(jobs.running(), 1);

        let process = crate::bash::ProcessHandle::open(pid).unwrap();
        // SAFETY: The handle owns its pidfd, which stays open while registered.
        let exit = unsafe { AsyncFd::register_with_interest(process, Interest::READABLE) }.unwrap();
        assert!(jobs.stop(id));
        let Some(JobEvent::Ended { id: ended, end, .. }) = events.recv().await else {
            panic!("the job should report its end");
        };
        assert_eq!((ended, end), (id, JobEnd::Stopped));
        let _ = tokio::time::timeout(Duration::from_secs(5), exit.readable())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(jobs.running(), 0);
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[tokio::test]
    async fn a_job_adopted_from_leftovers_ends_when_they_exit() {
        let cwd = tempdir().unwrap();
        let exec = BackgroundExecTool::new(Arc::new(shell(cwd.path())));
        let mut events = exec.jobs().subscribe();
        let result = foreground(&exec, "(sleep 1) >/dev/null 2>&1 &").await;
        assert!(result.output().contains("continue as background process"));
        let Some(JobEvent::Started { id, .. }) = events.recv().await else {
            panic!("the leftover should be announced as a job");
        };
        let Some(JobEvent::Ended { id: ended, end, .. }) = events.recv().await else {
            panic!("the job should report its end");
        };
        assert_eq!((ended, end), (id, JobEnd::Completed));
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[tokio::test]
    async fn a_command_that_leaves_nothing_running_is_not_a_job() {
        let cwd = tempdir().unwrap();
        let exec = BackgroundExecTool::new(Arc::new(shell(cwd.path())));
        let mut events = exec.jobs().subscribe();
        let result = foreground(&exec, "echo hi").await;
        assert_eq!(result.output(), "[exit code: 0]\nhi");
        assert!(events.try_recv().is_err());
        assert!(exec.processes.jobs.lock().unwrap().is_empty());
    }
}
