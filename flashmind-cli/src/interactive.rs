mod ask;
mod display;

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use anyhow::{Context, Result};
use futures_util::{Stream, StreamExt};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::text::{Line, Span};

use flashmind_core::subagent::Notifications;
use flashmind_core::{
    Agent, AgentManager, AgentRun, CancellationToken, Conversation, ConversationEntry, EntryKind,
    INTERRUPTED_TURN, RunBoundary, ToolBatch, ToolBatchEvent,
};
use flashmind_memory::session::SessionSummary;
use flashmind_memory::session::{SessionStore, SessionWriter};
use flashmind_skills::{DiskSkillProvider, SkillProvider};
use flashmind_tools::persona::PersonaSource;
use flashmind_tui::styles::{S_AGENT, S_DIM, S_TOOL_FAIL};
use flashmind_tui::widgets::repl::{GapPage, HistoryEvent, HistoryPage, HistorySource};
use flashmind_tui::widgets::{
    ChoiceOption, ChoicePicker, ChoicePickerAction, PastedImage, StatusInfo,
};
use flashmind_tui::{CommandInfo, Repl, Tui};
use flashmind_types::llm::TokenUsage;
use flashmind_types::utils::truncate_utf8;
use flashmind_types::{
    AgentEvent, AgentInput, ContentPart, InteractionMode, LlmProvider, Model, ModelCategory,
    ModelPricing, Provider, ReasoningLevel, RequestUsage, SessionId,
};
use tokio::sync::RwLock;

use crate::autocompact::AutoCompactCommand;
use crate::command_rules::Question;
use crate::config::Config;
use crate::metadata::{MetadataLoader, ModelMetadata};
use crate::prompt::{current_git_branch, prompt_input};
use crate::provider::{
    ModelChoice, apply_model, build_provider, configured_providers, resume_model,
};
use crate::session::{
    Before, Undone, answer_open_tool_calls, append_unsaved, format_session_age,
    load_conversation_from, new_session_key, read_page, read_span, record_tool, skill_entry,
    skill_message, skill_prompt, summary_cost, summary_totals, summary_usage, typed_skill,
};
use crate::session_title::{PendingTitle, TitleWriter};
use crate::setup::{run_choice, run_choice_action};
use crate::terminal_title::TerminalTitle;
use crate::tools::AlwaysOnSkills;
use flashmind_types::SessionUsage;

use crate::usage::{ModelPriceSummary, UsageSummary, context_pct};

/// Show the newest page of the saved transcript, and let the screen read
/// older ones as it is scrolled back.
fn replay_history(repl: &mut Repl<'_>, store: &SessionStore, key: &str) -> io::Result<()> {
    let source = TranscriptHistory::new(store, key);
    let page = source
        .undone()
        .and_then(|undone| read_page(store, key, Before::END, &undone))
        .map_err(io::Error::other)?;
    repl.show_history(conversation_display_events(&page.entries))?;
    repl.set_history_source(Arc::new(source), page.older.map(|before| before.0));
    Ok(())
}

/// Let the screen read what is older than its transcript from the saved
/// transcript of `key`, from `older` back.
fn use_transcript(repl: &mut Repl<'_>, store: &SessionStore, key: &str, older: Option<Before>) {
    repl.set_history_source(
        Arc::new(TranscriptHistory::new(store, key)),
        older.map(|before| before.0),
    );
}

/// Older pages of a saved transcript, for the screen to read on demand.
struct TranscriptHistory {
    store: SessionStore,
    key: String,
    undone: Undone,
}

impl TranscriptHistory {
    fn new(store: &SessionStore, key: &str) -> Self {
        Self {
            store: store.clone(),
            key: key.to_owned(),
            undone: Undone::default(),
        }
    }

    fn undone(&self) -> anyhow::Result<Arc<HashSet<u64>>> {
        self.undone.get(&self.store, &self.key)
    }
}

impl HistorySource for TranscriptHistory {
    fn older(&self, before: u64) -> Result<HistoryPage, String> {
        let read = || -> anyhow::Result<HistoryPage> {
            let before = Before(before);
            let page = read_page(&self.store, &self.key, before, &*self.undone()?)?;
            Ok(HistoryPage {
                events: conversation_display_events(&page.entries),
                older: page.older.map(|before| before.0),
            })
        };
        read().map_err(|error| error.to_string())
    }

    fn span(&self, start: u64, end: u64) -> Result<GapPage, String> {
        let undone = self.undone().map_err(|error| error.to_string())?;
        let (entries, rest) =
            read_span(&self.store, &self.key, Before(start), Before(end), &undone)
                .map_err(|error| error.to_string())?;
        Ok(GapPage {
            events: conversation_display_events(&entries),
            rest: rest.map(|before| before.0),
        })
    }
}

fn restore_conversation_entries(conversation: &Conversation) -> &[ConversationEntry] {
    let entries = conversation.entries();
    let start = entries
        .iter()
        .rposition(ConversationEntry::is_summary)
        .unwrap_or(0);
    &entries[start..]
}

pub(crate) fn conversation_display_events(entries: &[ConversationEntry]) -> Vec<HistoryEvent> {
    let tool_names: HashMap<&str, &str> = entries
        .iter()
        .filter_map(|entry| match &entry.kind {
            EntryKind::Assistant { tool_calls, .. } => tool_calls.as_ref(),
            _ => None,
        })
        .flatten()
        .map(|call| (call.id.as_str(), call.name.as_str()))
        .collect();
    let agent = HistoryEvent::Agent;
    let mut events = Vec::new();
    // A skill entry comes before the message it was invoked with, and is
    // shown after it.
    let mut skill = None;
    for entry in entries {
        match &entry.kind {
            EntryKind::SystemPrompt(_) => {}
            EntryKind::User { content, .. } => {
                events.push(HistoryEvent::User(content.clone()));
                events.extend(skill.take());
            }
            EntryKind::Developer {
                content, tag: None, ..
            } if crate::session::skill_entry(content).is_some() => {
                skill = crate::session::skill_entry(content)
                    .map(|(name, body)| HistoryEvent::Skill { name, body });
            }
            EntryKind::Assistant {
                content, reasoning, ..
            } => {
                if let Some(reasoning) = reasoning {
                    events.push(agent(AgentEvent::ReasoningDelta(reasoning.clone())));
                }
                events.push(agent(AgentEvent::TextDelta(content.clone())));
                events.push(agent(AgentEvent::Done(String::new())));
            }
            EntryKind::Tool {
                call_id, output, ..
            } => {
                let name = tool_names.get(call_id.as_str()).copied().unwrap_or("tool");
                events.push(agent(AgentEvent::ToolResult {
                    id: call_id.clone(),
                    name: name.into(),
                    output: output.clone(),
                    success: !output.starts_with("[exit code:")
                        || output.starts_with("[exit code: 0]"),
                    elapsed_ms: 0,
                    sources: Vec::new(),
                }));
            }
            EntryKind::Developer { tag: Some(tag), .. } if tag == "summary" => {
                events.push(agent(AgentEvent::Compacted(entry.summary_text().into())));
            }
            EntryKind::Developer { tag: Some(tag), .. }
                if tag == "interaction_mode" || tag == "reminder" => {}
            EntryKind::Developer { .. } => {
                events.push(agent(AgentEvent::Status(entry.summary_text().into())));
            }
        }
    }
    events
}

/// Save `images` in `dir`, for a model that needs a tool to look at them.
fn save_pasted_images(images: &[PastedImage], dir: &Path) -> Result<Vec<PathBuf>> {
    use base64::Engine;
    let mut paths = Vec::with_capacity(images.len());
    for img in images {
        let ext = match img.media_type.as_str() {
            "image/png" => "png",
            "image/gif" => "gif",
            "image/webp" => "webp",
            _ => "jpg",
        };
        let name = format!("{}.{ext}", uuid::Uuid::new_v4().as_simple());
        let path = dir.join(name);
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&img.data)
            .context("the pasted data is not valid")?;
        std::fs::write(&path, &bytes)
            .with_context(|| format!("cannot write {}", path.display()))?;
        paths.push(path);
    }
    Ok(paths)
}

/// `text` with a note on where its pasted images are, or that they are lost
/// when `saved` is empty.
fn with_saved_images(text: &str, saved: &[PathBuf]) -> String {
    let paths: Vec<String> = saved.iter().map(|p| p.display().to_string()).collect();
    match paths.as_slice() {
        [] => format!(
            "{text}\n\n[The user pasted images that could not be saved, so you cannot see them.]"
        ),
        [path] => format!(
            "{text}\n\n[The user shared an image saved at {path}. \
             Use the `attach` tool to analyze it.]"
        ),
        paths => format!(
            "{text}\n\n[The user shared {} images saved at: {}. \
             Use the `attach` tool to analyze them.]",
            paths.len(),
            paths.join(", ")
        ),
    }
}

// ---------------------------------------------------------------------------
// Slash command list (for autocomplete)
// ---------------------------------------------------------------------------

pub(crate) fn slash_commands() -> Vec<CommandInfo> {
    vec![
        CommandInfo::new("/model", "Switch model").with_args("[provider:name]"),
        CommandInfo::new("/models", "Browse models, newest first").with_args("[provider:name]"),
        CommandInfo::new("/mode", "Switch Read or Act mode (Shift+Tab)").with_args("[read|act]"),
        CommandInfo::new("/thinking", "Set reasoning level")
            .with_args("[off|minimal|low|medium|high|xhigh|max]"),
        CommandInfo::new("/reasoning", "Expand or collapse reasoning blocks")
            .with_args("[show|hide|toggle]"),
        CommandInfo::new("/status", "Show model, context, cost, session info"),
        CommandInfo::new("/context", "Show context window usage breakdown"),
        CommandInfo::new("/new", "Start a new session"),
        CommandInfo::new("/clear", "Clear conversation"),
        CommandInfo::new("/compact", "Compress conversation context"),
        CommandInfo::new("/autocompact", "Set when to compact automatically")
            .with_args("[global|model|session] [on|off|auto|inherit|<tokens>]"),
        CommandInfo::new("/undo", "Remove the last user message and its replies"),
        CommandInfo::new("/retry", "Retry last message, optionally with more context")
            .with_args("[extra context]"),
        CommandInfo::new("/resume", "List and switch sessions"),
        CommandInfo::new("/rename", "Rename current session").with_args("<title>"),
        CommandInfo::new("/system", "View or set system prompt").with_args("[prompt]"),
        CommandInfo::new("/export", "Export conversation to markdown").with_args("[path]"),
        CommandInfo::new("/fork", "Fork current session"),
        CommandInfo::new("/tools", "List tools, or show/hide output")
            .with_args("[expand|collapse]"),
        CommandInfo::new("/skills", "List installed skills"),
        CommandInfo::new("/agents", "List custom agents"),
        CommandInfo::new("/subagents", "Open a subagent conversation (Ctrl+G)"),
        CommandInfo::new("/agents-create", "Create an agent (Tab Tab enriches)")
            .with_args("<name>")
            .with_example("/agents-create helper"),
        CommandInfo::new("/help", "Show this help"),
        CommandInfo::new("/quit", "Exit flsh"),
    ]
}

async fn build_available_commands(
    skill_provider: &RwLock<DiskSkillProvider>,
    agents: &crate::agents::AgentStore,
) -> Vec<CommandInfo> {
    let mut extras = Vec::new();
    for skill in skill_provider.read().await.list() {
        extras.push(CommandInfo::new(
            format!("/{}", skill.meta.name),
            skill.meta.description.clone().unwrap_or_default(),
        ));
    }
    for def in agents.list() {
        extras.push(CommandInfo::new(
            format!("/{}", def.name),
            def.description.unwrap_or_else(|| "Custom agent".into()),
        ));
    }
    order_commands(slash_commands(), extras)
}

/// Built-in commands first, then skills and agents, each group sorted by
/// name. An extra never replaces a command listed before it.
fn order_commands(mut builtin: Vec<CommandInfo>, extras: Vec<CommandInfo>) -> Vec<CommandInfo> {
    builtin.sort_by(|a, b| a.name.cmp(&b.name));
    let mut added: Vec<CommandInfo> = Vec::new();
    for command in extras {
        let taken = builtin
            .iter()
            .chain(&added)
            .any(|existing| existing.name == command.name);
        if !taken {
            added.push(command);
        }
    }
    added.sort_by(|a, b| a.name.cmp(&b.name));
    builtin.extend(added);
    builtin
}

// ---------------------------------------------------------------------------
// Status bar helpers
// ---------------------------------------------------------------------------

/// Refresh the status bar with full state (used after turns and model/thinking changes).
fn refresh_status(
    repl: &mut Repl<'_>,
    active: &ModelChoice,
    thinking: ReasoningLevel,
    usage: &SessionUsage,
    agent: &Agent,
) {
    let cwd = agent.working_dir();
    repl.set_status(StatusInfo {
        working_dir: cwd.map(Path::to_path_buf),
        model: active.model.name().to_string(),
        thinking: Some(thinking),
        cost: Some(usage.total_cost),
        context: active
            .context_window
            .and_then(|cw| repl.last_usage().map(|u| (u.prompt_tokens, cw))),
        git_branch: current_git_branch(cwd),
    });
}

/// Reset the status bar for new or cleared sessions.
fn reset_status(
    repl: &mut Repl<'_>,
    active: &ModelChoice,
    thinking: ReasoningLevel,
    agent: &Agent,
) {
    let cwd = agent.working_dir();
    repl.set_status(StatusInfo {
        working_dir: cwd.map(Path::to_path_buf),
        model: active.model.name().to_string(),
        thinking: Some(thinking),
        cost: None,
        context: None,
        git_branch: current_git_branch(cwd),
    });
}

/// Output lines of a `!` command kept for the agent, counted from the end.
const SHELL_CONTEXT_LINES: usize = 200;

/// Run a shell-escape command (input starting with `!`) and print its output
/// to the transcript.  Uses the user's shell (`$SHELL`, falling back to `sh`)
/// with `-c`.  Output is streamed line-by-line so long-running commands feel
/// responsive.  A non-zero exit status is reported but doesn't abort the REPL.
///
/// Returns a note with the command and the tail of its output for the
/// conversation, so the agent sees what the user ran. Returns `None` when the
/// shell could not start or the command was interrupted.
async fn run_shell_escape(
    repl: &mut Repl<'_>,
    cmdline: &str,
    cwd: &Path,
) -> Result<Option<String>> {
    use std::process::Stdio;
    use tokio::io::{AsyncBufReadExt, BufReader};
    use tokio::process::Command;

    let shell = std::env::var("SHELL").unwrap_or_else(|_| "sh".to_string());
    let mut child = match Command::new(shell)
        .current_dir(cwd)
        .arg("-c")
        .arg(cmdline)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
    {
        Ok(child) => child,
        Err(error) => {
            repl.println(Line::from(Span::styled(
                format!("Cannot run shell: {error}"),
                S_TOOL_FAIL,
            )))?;
            return Ok(None);
        }
    };
    let mut stdout =
        BufReader::new(child.stdout.take().context("shell stdout was not piped")?).lines();
    let mut stderr =
        BufReader::new(child.stderr.take().context("shell stderr was not piped")?).lines();
    let (sender, output) = tokio::sync::mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
    let task_cancel = cancel.clone();
    let task = async move {
        let mut stdout_open = true;
        let mut stderr_open = true;
        let mut captured = VecDeque::new();
        let mut keep = |line: &str| {
            if captured.len() == SHELL_CONTEXT_LINES {
                captured.pop_front();
            }
            captured.push_back(line.to_string());
        };
        while stdout_open || stderr_open {
            tokio::select! {
                _ = task_cancel.cancelled() => {
                    child.kill().await?;
                    return Ok::<_, io::Error>(None);
                }
                line = stdout.next_line(), if stdout_open => match line? {
                    Some(line) => { keep(&line); let _ = sender.send(line); }
                    None => stdout_open = false,
                },
                line = stderr.next_line(), if stderr_open => match line? {
                    Some(line) => {
                        let line = format!("stderr: {line}");
                        keep(&line);
                        let _ = sender.send(line);
                    }
                    None => stderr_open = false,
                },
            }
        }
        tokio::select! {
            _ = task_cancel.cancelled() => { child.kill().await?; Ok(None) }
            status = child.wait() => status.map(|status| Some(ShellRun { status, captured })),
        }
    };
    repl.set_activity("shell");
    let status = repl.run_task_with_output(&cancel, task, output).await?;
    repl.clear_activity();
    let note = match status? {
        Some(ShellRun { status, captured }) => {
            if !status.success() {
                repl.println(Line::from(Span::styled(
                    format!("[exit {status}]"),
                    S_TOOL_FAIL,
                )))?;
            }
            Some(shell_note(cmdline, &status.to_string(), captured))
        }
        None => {
            repl.println(Line::from(Span::styled("Shell command interrupted", S_DIM)))?;
            None
        }
    };
    repl.println(Line::default())?;
    Ok(note)
}

/// A finished `!` command: its exit status and the tail of its output.
struct ShellRun {
    status: ExitStatus,
    captured: VecDeque<String>,
}

/// The conversation note for a `!` command the user ran.
fn shell_note(cmdline: &str, status: &str, captured: VecDeque<String>) -> String {
    let mut note = format!(
        "The user ran a shell command themselves ({status}). Its output is shown for context; it is not a request.\n\n$ {cmdline}\n"
    );
    if captured.len() == SHELL_CONTEXT_LINES {
        note.push_str(&format!(
            "[earlier output omitted, last {SHELL_CONTEXT_LINES} lines follow]\n"
        ));
    }
    for line in captured {
        note.push_str(&line);
        note.push('\n');
    }
    note
}

// ---------------------------------------------------------------------------
// One-shot mode
// ---------------------------------------------------------------------------

/// What a `--prompt` run asks and how it reports.
pub struct OneShot<'a> {
    pub prompt: String,
    /// Print every agent event as a JSON line.
    pub json: bool,
    /// A second turn sent after the answer, asking the model to verify it.
    pub final_check: Option<&'a str>,
    /// The run's background jobs, reported to the model as they end.
    pub jobs: Option<flashmind_tools::background::Jobs>,
    /// The run's subagents. Their results start another turn, and the run
    /// ends once none is left running.
    pub subagents: Option<Arc<AgentManager>>,
}

pub async fn run_oneshot(
    agent: &mut Agent,
    conversation: &mut Conversation,
    OneShot {
        prompt,
        json,
        final_check,
        jobs,
        subagents,
    }: OneShot<'_>,
    pricing: &ModelPricing,
    store: &SessionStore,
    key: &str,
) -> Result<()> {
    if json {
        let session = serde_json::json!({"type": "session_started", "data": {"session_id": key}});
        println!("{session}");
    }
    let mut usage = SessionUsage::default();
    let model = agent.llm().model.clone();
    let mut render = |event: AgentEvent| -> Result<()> {
        if let Some(request_usage) = event_usage(&event) {
            // Only the run's own model has a known price here. A request on
            // another model counts what its provider billed.
            if event_model(&event, &model) == &model {
                usage.add(request_usage, pricing);
            } else {
                usage.add(request_usage, &ModelPricing::default());
            }
        }
        if json {
            println!("{}", serde_json::to_string(&event)?);
        } else {
            match event {
                AgentEvent::TextDelta(text) => print!("{text}"),
                AgentEvent::Done(_) => println!(),
                _ => {}
            }
        }
        Ok(())
    };
    let cancel = CancellationToken::new();
    // The system prompt was written for this directory.
    let cwd = agent.working_dir().unwrap_or(Path::new(".")).to_path_buf();
    let mut watch = jobs.map(crate::oneshot_jobs::JobWatch::new);
    let mut notifications = subagents.map(Notifications::new);
    // A final check is a second user turn, sent once the first one has ended.
    let mut inputs = std::collections::VecDeque::from([prompt_input(&cwd, prompt).await]);
    if let Some(check) = final_check {
        inputs.push_back(prompt_input(&cwd, check.to_owned()).await);
    }
    let mut result: Result<String> = Ok(String::new());
    while let Some(input) = inputs.pop_front() {
        let mut run = AgentRun::new(conversation, input, None);
        append_unsaved(store, key, conversation).await?;
        result = async {
            loop {
                let boundary = {
                    let mut step = run.advance(agent, conversation, &cancel);
                    while let Some(event) = step.next().await {
                        render(event)?;
                    }
                    step.take_result()
                        .context("Agent step ended without a result")??
                };
                match boundary {
                    RunBoundary::Checkpoint(_) => {
                        append_unsaved(store, key, conversation).await?;
                    }
                    RunBoundary::Tools(calls) => {
                        let mut interrupted = false;
                        for batch in agent.tool_batches(&calls) {
                            let mut execution = agent.stream_tool_batch(&batch, &cancel);
                            while let Some(event) = execution.next().await {
                                match event {
                                    ToolBatchEvent::Event(event) => render(event)?,
                                    ToolBatchEvent::Completed { tool, .. } => {
                                        interrupted |= tool.result.is_interrupt();
                                        let events = record_tool(tool, conversation);
                                        append_unsaved(store, key, conversation).await?;
                                        for event in events {
                                            render(event)?;
                                        }
                                    }
                                }
                            }
                            if interrupted {
                                let content = conversation
                                    .entries()
                                    .iter()
                                    .rfind(|entry| entry.is_assistant())
                                    .map_or_else(String::new, |entry| entry.content().to_owned());
                                answer_open_tool_calls(
                                    conversation,
                                    "Tool execution was interrupted.",
                                );
                                return Ok(content);
                            }
                        }
                    }
                    RunBoundary::Done(content) => return Ok(content),
                    RunBoundary::BeforeModel => {
                        sync_changed_workspace(agent, conversation, &cwd);
                        if let Some(note) = watch.as_mut().and_then(|watch| watch.ended_note()) {
                            conversation.add(ConversationEntry::system_message(note));
                        }
                        if let Some(notifications) = &mut notifications {
                            notifications.deliver(conversation);
                        }
                    }
                    RunBoundary::Settling => {
                        if notifications
                            .as_mut()
                            .is_some_and(|notifications| notifications.deliver(conversation))
                        {
                            run.continue_turn();
                        }
                    }
                }
            }
        }
        .await;
        run.finish(conversation);
        if result.is_err() {
            answer_open_tool_calls(conversation, "The turn ended before this tool completed.");
        }
        append_unsaved(store, key, conversation).await?;
        match &result {
            Ok(content) => render(AgentEvent::Done(content.clone()))?,
            Err(error) => render(AgentEvent::Error(error.to_string()))?,
        }
        if result.is_err() {
            break;
        }
        if let Some(prompt) = watch
            .as_mut()
            .and_then(|watch| watch.still_running_prompt())
        {
            inputs.push_front(prompt_input(&cwd, prompt).await);
        } else if let Some(notifications) = &mut notifications
            && (notifications.has_finished() || notifications.active_count().await > 0)
        {
            // The answer waits for every subagent the turn started.
            notifications.finished().await;
            notifications.deliver(conversation);
            inputs.push_front(AgentInput::Resume);
        }
    }
    store.update_session_usage(key, &usage, None).await?;
    result?;

    eprintln!("{}", UsageSummary(&usage));
    let provider = agent.provider();
    crate::credits::report_with_session_cost(
        provider,
        (provider.name() == "openrouter" && !usage.cost_unknown).then_some(usage.total_cost),
    )
    .await;
    Ok(())
}

// ---------------------------------------------------------------------------
// Resume mode
// ---------------------------------------------------------------------------

pub async fn run_resume(
    cli: &crate::Cli,
    config: &Config,
    all: bool,
    session_id: Option<&SessionId>,
) -> Result<()> {
    // Always load every directory's sessions; tabs scope the view in-UI.
    let store_sessions: Vec<(SessionStore, Vec<SessionSummary>)> =
        crate::session::list_all_sessions().await?;

    let mut flat = flatten_sessions(&store_sessions);
    let selected_index = if let Some(session_id) = session_id {
        flat.iter()
            .position(|entry| entry.summary.chat_key == session_id.as_str())
            .with_context(|| format!("Session not found: {session_id}"))?
    } else {
        if flat.is_empty() {
            println!("No sessions to resume.");
            return Ok(());
        }

        let mut tui = Tui::new();
        let Some(index) = choose_session(
            &mut tui,
            &mut flat,
            "Select a session to resume:",
            None,
            all,
            std::env::current_dir().ok().as_deref(),
        )
        .await?
        else {
            if flat.is_empty() {
                println!("No sessions to resume.");
            }
            return Ok(());
        };
        index
    };

    let selected = &flat[selected_index];
    let session = selected.summary;
    let store = selected.store;
    let chat_key = session.chat_key.clone();
    let writer = store.claim_writer(&chat_key)?;
    let sessions = store.list_sessions().await?;
    let session = sessions
        .iter()
        .find(|session| session.chat_key == chat_key)
        .context("session no longer exists")?;

    // If the session was from a different directory, chdir to it.
    if let Some(ref wd) = session.working_dir {
        let target = Path::new(wd);
        if target.is_dir() {
            std::env::set_current_dir(target)?;
        } else {
            anyhow::bail!("session working directory no longer exists: {wd}");
        }
    }

    let model = resume_model(cli, config, session)?;
    let mut startup =
        crate::start_session(cli, config, &model, &std::env::current_dir()?, true).await?;

    let mut conversation = load_conversation_from(store, &chat_key, &startup.system_prompt).await?;

    // Restore running cost and last token usage from session metadata so the
    // status bar and cost accumulator pick up where the previous session left
    // off.
    let usage = summary_totals(session);
    let last_usage = summary_usage(session);

    run_interactive(
        &mut startup,
        &mut conversation,
        store,
        config,
        SessionState {
            writer,
            session_key: chat_key.clone(),
            ephemeral: false,
            usage,
            last_usage,
            titles: TitleWriter::new(cli, config)?,
        },
    )
    .await?;
    startup.tool_sync.shutdown().await;

    Ok(())
}

// ---------------------------------------------------------------------------
// Interactive REPL
// ---------------------------------------------------------------------------

fn cancellable_compaction<'a>(
    conversation: &'a mut Conversation,
    provider: &'a dyn LlmProvider,
    model: &'a Model,
    cancel: &'a CancellationToken,
) -> impl Stream<Item = AgentEvent> + 'a {
    flashmind_core::compaction::compact_manually(conversation, provider, model)
        .take_until(cancel.cancelled())
}

const MODEL_COMMAND_TIMEOUT: Duration = Duration::from_secs(15);

async fn switch_model_interactively(
    agent: &mut Agent,
    model: &str,
    config: &Config,
    repl: &mut Repl<'_>,
) -> Result<Option<ModelChoice>> {
    let result = repl
        .run_cancellable_task(
            "switching model",
            tokio::time::timeout(MODEL_COMMAND_TIMEOUT, apply_model(agent, model, config)),
        )
        .await?;
    match result {
        Some(Ok(Ok(choice))) => Ok(Some(choice)),
        Some(Ok(Err(error))) => {
            repl.println(Line::from(format!("  Could not switch model: {error}")))?;
            Ok(None)
        }
        Some(Err(_)) => {
            repl.println(Line::from(
                "  Model switch timed out; current model unchanged.",
            ))?;
            Ok(None)
        }
        None => Ok(None),
    }
}

async fn handle_model_command(
    args: &str,
    agent: &mut Agent,
    config: &Config,
    tui: &mut Tui,
    repl: &mut Repl<'_>,
) -> Result<Option<ModelChoice>> {
    let input = args.trim();

    if !input.is_empty() {
        let Some(choice) = switch_model_interactively(agent, input, config, repl).await? else {
            return Ok(None);
        };
        repl.println(Line::from(Span::styled(
            format!(
                "  Switched to {} {}",
                choice.model.name(),
                ModelPriceSummary(&choice.pricing)
            ),
            S_AGENT,
        )))?;
        return Ok(Some(choice));
    }

    let mut providers = configured_providers(config);
    providers.retain(
        |(_, provider)| !matches!(provider, Provider::Custom(name) if name == "elevenlabs"),
    );
    if providers.is_empty() {
        repl.println(Line::from(
            "  No providers configured. Run `flsh setup` first.",
        ))?;
        return Ok(None);
    }

    let chosen_provider = if providers.len() == 1 {
        providers[0].1.clone()
    } else {
        let current = agent.llm().model.provider.clone();
        // Put the current provider first.
        providers.sort_by_key(|(_, p)| if *p == current { 0 } else { 1 });
        let options: Vec<ChoiceOption> = providers
            .iter()
            .map(|(label, p)| {
                let suffix = if *p == current { " ◀" } else { "" };
                ChoiceOption {
                    label: format!("{label}{suffix}"),
                    accepts_input: false,
                }
            })
            .collect();
        let mut picker = ChoicePicker::new("Provider".into(), options);
        match run_choice(tui, &mut picker)? {
            Some(resp) => providers[resp.selected].1.clone(),
            None => return Ok(None),
        }
    };

    let tmp_provider = build_provider(&chosen_provider, config)?;

    repl.println(Line::from(format!(
        "  Fetching models from {}...",
        tmp_provider.name()
    )))?;
    let providers = Arc::new([(chosen_provider.clone(), tmp_provider)].into());
    let result = repl
        .run_cancellable_task(
            "fetching models",
            flashmind_tools::list_models::list_models(
                &providers,
                Some(ModelCategory::Chat),
                None,
                None,
            ),
        )
        .await?;
    let mut models = match result {
        Some(Ok(models)) => models,
        Some(Err(error)) => {
            repl.println(Line::from(format!("  Failed to list models: {error}")))?;
            return Ok(None);
        }
        None => return Ok(None),
    };
    if models.is_empty() {
        repl.println(Line::from("  No models found."))?;
        return Ok(None);
    }

    crate::reference_prices::enrich(&chosen_provider, &mut models).await;

    let model_idx = match crate::setup::run_model_picker(tui, &models)? {
        Some(idx) => idx,
        None => return Ok(None),
    };
    let chosen = &models[model_idx];
    let model: Model = chosen.id.parse()?;
    let Some(choice) = switch_model_interactively(agent, &model.to_string(), config, repl).await?
    else {
        return Ok(None);
    };

    repl.println(Line::from(Span::styled(
        format!(
            "  Switched to {} {}",
            model.name(),
            ModelPriceSummary(&choice.pricing)
        ),
        S_AGENT,
    )))?;

    Ok(Some(choice))
}

pub struct SessionState {
    pub writer: Option<SessionWriter>,
    pub session_key: String,
    pub ephemeral: bool,
    /// Cumulative usage restored on resume.
    pub usage: SessionUsage,
    /// Last token usage to restore (status bar + context display).
    pub last_usage: Option<TokenUsage>,
    /// Writes the title of a session that has none from its next prompt.
    pub titles: TitleWriter,
}

fn apply_metadata(
    metadata: ModelMetadata,
    agent: &mut Agent,
    active: &mut ModelChoice,
    reasoning: &mut ReasoningLevel,
) {
    if metadata.apply(agent) {
        active.context_window = metadata.context_window();
        active.pricing = metadata.pricing;
        *reasoning = agent.llm().reasoning;
    }
}

fn list_agents(repl: &mut Repl<'_>, store: &crate::agents::AgentStore) -> io::Result<()> {
    let defs = store.list();
    if defs.is_empty() {
        repl.println(Line::from(
            "  No agents yet. Create one with /agents-create <name>",
        ))?;
    } else {
        repl.println(Line::default())?;
        for d in defs {
            let model = d.model.as_deref().unwrap_or("(current model)");
            repl.println(Line::from(vec![
                Span::styled(format!("  /{}", d.name), S_AGENT),
                Span::styled(format!("  {model}"), S_DIM),
            ]))?;
            if let Some(first) = d.system_prompt.lines().next() {
                let snippet: String = first.chars().take(72).collect();
                repl.println(Line::from(Span::styled(format!("      {snippet}"), S_DIM)))?;
            }
        }
        repl.println(Line::default())?;
    }
    Ok(())
}

fn delete_agent(
    repl: &mut Repl<'_>,
    store: &crate::agents::AgentStore,
    name: &str,
) -> Result<bool> {
    if name.is_empty() {
        repl.println(Line::from("  Usage: /agents delete <name>"))?;
    } else if store.delete(name)? {
        repl.println(Line::from(Span::styled(
            format!("  Deleted agent '{name}'"),
            S_AGENT,
        )))?;
        return Ok(true);
    } else if store.get(name).is_some() {
        repl.println(Line::from(
            "  Imported Markdown agents must be edited or removed in their source directory.",
        ))?;
    } else {
        repl.println(Line::from(format!("  No agent named '{name}'")))?;
    }
    Ok(false)
}

fn handle_autocompact(
    args: &str,
    agent: &mut Agent,
    config: &mut Config,
    model: &Model,
    repl: &mut Repl<'_>,
) -> Result<()> {
    match AutoCompactCommand::parse(args) {
        Some(command) => {
            command.apply(config, model);
            crate::autocompact::apply_settings(agent, config);
            repl.println(Line::from(command.describe(config, model)))?;
            repl.println(Line::from(Span::styled(
                crate::autocompact::describe(agent, config),
                S_AGENT,
            )))?;
            if command.should_save()
                && let Err(error) = crate::config::update_config(|doc| {
                    command.save(doc, config, model);
                    Ok(())
                })
            {
                repl.println(Line::from(format!("  Could not save to config: {error}")))?;
            }
        }
        None => repl.println(Line::from(crate::autocompact::USAGE))?,
    }
    Ok(())
}

async fn prepare_retry(
    args: &str,
    conversation: &mut Conversation,
    repl: &mut Repl<'_>,
    notifications: &Notifications,
    store: &SessionStore,
    session_key: &str,
) -> Result<bool> {
    let extra = args.trim();
    // Find the last user message after the latest compaction summary
    let last_user_msg = restore_conversation_entries(conversation)
        .iter()
        .rev()
        .find(|e| e.is_user())
        .map(|e| e.content().to_string());
    if notifications.active_count().await > 0 {
        repl.println(Line::from(
            "  Wait for subagents to finish before retrying.",
        ))?;
        return Ok(false);
    }
    if let Some(original) = last_user_msg {
        undo_conversation(conversation);

        let retry_msg = if extra.is_empty() {
            original
        } else {
            format!("{original}\n\n{extra}")
        };
        append_unsaved(store, session_key, conversation).await?;
        repl.clear_transcript()?;
        replay_history(repl, store, session_key)?;
        conversation.add(ConversationEntry::user(&retry_msg));

        Ok(true)
    } else {
        repl.println(Line::from(Span::styled("  Nothing to retry", S_DIM)))?;
        Ok(false)
    }
}

async fn compact_conversation(
    agent: &Agent,
    conversation: &mut Conversation,
    repl: &mut Repl<'_>,
    mut accounting: UsageAccounting<'_>,
) -> Result<()> {
    conversation.set_compaction_context(agent.llm(), agent.tools().definitions());
    let cancel = CancellationToken::new();
    let stream =
        cancellable_compaction(conversation, agent.provider(), &agent.llm().model, &cancel);
    tokio::pin!(stream);
    repl.set_activity("compacting");
    stream_accounted_events(repl, &cancel, stream, &mut accounting).await?;
    repl.clear_activity();
    persist_cost_usage(
        accounting.store,
        accounting.session_key,
        accounting.total,
        repl.last_usage(),
    )
    .await
}

pub async fn run_interactive(
    startup: &mut crate::Startup,
    conversation: &mut Conversation,
    store: &SessionStore,
    config: &Config,
    state: SessionState,
) -> Result<()> {
    use flashmind_tui::{ReplConfig, ReplEvent};

    let agent = &mut startup.agent;
    let skill_provider = &startup.skill_provider;
    let always_skills = &startup.always_skills;

    let presence = crate::presence::Presence::open(
        &state.session_key,
        agent.working_dir().unwrap_or(Path::new(".")),
    );
    let presence_updates = presence.updates();

    // Shadow with an owned clone so /resume can swap the active store when
    // switching to a session from a different working directory.
    let mut store: SessionStore = store.clone();
    let store = &mut store;
    let mut writer = state.writer;

    let mut session_config = config.clone();
    let config = &mut session_config;
    // Removed when the session ends.
    let mut ephemeral_images = Vec::new();

    let mut skill_context = crate::tools::skill_instructions(
        &crate::tools::skill_index(&*skill_provider.read().await, config, &always_skills.loaded),
        agent.tools().contains("skill_load"),
    );
    skill_context.push_str(&always_skills.prompt);
    let agent_store = crate::agents::AgentStore::open()?;
    skill_context.push_str(&agent_store.instructions(agent.tools().contains("delegate")));
    let terminal_title = TerminalTitle::new();
    let sessions = store.list_sessions().await?;
    let mut title = PendingTitle::new(
        sessions
            .iter()
            .find(|session| session.chat_key == state.session_key)
            .and_then(|session| session.title.clone()),
    );
    if let Some(saved) = title.current() {
        presence_updates.title(&state.session_key, saved);
    }
    let initial_task = title
        .current()
        .or_else(|| {
            conversation
                .entries()
                .iter()
                .rev()
                .find(|entry| entry.is_user())
                .map(|entry| entry.content())
        })
        .unwrap_or("");
    let mut tui = Tui::new();

    let history_file = if state.ephemeral {
        None
    } else {
        crate::paths::state_dir().ok().map(|d| d.join("history"))
    };
    let cwd = agent.working_dir().unwrap_or(Path::new(".")).to_path_buf();
    let mention_provider = Arc::new(crate::mention::CwdMentionProvider::new(cwd.clone()))
        as Arc<dyn flashmind_tui::MentionProvider>;
    let model_completion = Arc::new(crate::model_completion::ModelCompletion::default());
    let repl_config = ReplConfig {
        prompt: "▸".to_string(),
        greeting: None,
        history_file,
        available_commands: build_available_commands(skill_provider, &agent_store).await,
        mention_provider: Some(mention_provider),
        argument_provider: Some(model_completion.clone()),
        stream_chars_per_second: config
            .stream_chars_per_second
            .unwrap_or_else(|| ReplConfig::default().stream_chars_per_second),
        tool_display_interval: config
            .tool_display_interval_ms
            .map(Duration::from_millis)
            .unwrap_or_else(|| ReplConfig::default().tool_display_interval),
        ..Default::default()
    };

    let mut repl = Repl::new(repl_config).with_tui(&tui);
    terminal_title.set(&mut repl, initial_task);
    repl.set_subagent_source(Arc::new(crate::subagents::SubagentConversations::new(
        startup.subagents.clone(),
    )));
    repl.enable_subagent_progress();
    repl.set_notifications(config.notifications.unwrap_or(true));
    repl.set_expand_reasoning(false)?;
    if let Some(name) = config.pet.as_deref().map(str::trim) {
        if name.eq_ignore_ascii_case("random") {
            repl.enable_pet(flashmind_tui::random_pet());
        } else if let Some(kind) = flashmind_tui::Pet::from_name(name) {
            repl.enable_pet(kind);
        } else if !name.eq_ignore_ascii_case("off") && !name.eq_ignore_ascii_case("none") {
            tracing::warn!(pet = %name, "unknown pet name");
        }
    }
    if let Ok((w, _)) = ratatui::crossterm::terminal::size() {
        repl.set_renderer_width(w.into());
    }
    let mut session_key = state.session_key;
    let children = Arc::new(crate::session::ChildSaver::new(store.clone(), &session_key));
    startup.subagents.set_child_transcripts(children.clone());
    let mut active = ModelChoice {
        model: agent.llm().model.clone(),
        pricing: startup.pricing.clone(),
        context_window: startup.context_window,
    };
    store.update_model(&session_key, &active.model).await?;
    let mut current_reasoning = startup.reasoning;
    let mut system_prompt = startup.system_prompt.clone();
    let mut turn_count: usize = 0;

    // Default agent state, captured so `/agents reset` can restore it after a
    // custom agent has been switched in.
    let default_system_prompt = system_prompt.clone();
    let default_model_str = active.model.to_string();
    let default_reasoning = current_reasoning;

    repl.set_mode(conversation.interaction_mode());
    conversation.set_interaction_mode(repl.mode());

    tui.append_lines(&banner_lines(agent.tools().list().len(), always_skills))?;
    replay_history(&mut repl, store, &session_key)?;
    let unknown_keys = config.unknown_keys_notice();
    for line in unknown_keys
        .iter()
        .chain(&startup.mcp_failures)
        .flat_map(|notice| notice.lines())
    {
        repl.println(Line::from(Span::styled(format!("  {line}"), S_TOOL_FAIL)))?;
    }

    // Restore running cost and last token usage from the session state (resume).
    let mut usage = state.usage;
    if let Some(ref u) = state.last_usage {
        repl.set_usage(u.prompt_tokens, u.completion_tokens);
    }
    refresh_status(&mut repl, &active, current_reasoning, &usage, agent);
    repl.draw_input()?;

    let mut metadata = MetadataLoader::start(agent);
    let providers = configured_providers(config)
        .into_iter()
        .map(|(_, p)| p)
        .filter(|provider| !matches!(provider, Provider::Custom(name) if name == "elevenlabs"));
    let mut catalog_tasks = model_completion.start(providers, config);

    let mut notifications = Notifications::new(startup.subagents.clone());
    let mut ask = ask::AskUser {
        questions: startup.questions.take(),
        tui: tui.clone(),
    };
    loop {
        let cwd = agent.working_dir().unwrap_or(Path::new(".")).to_path_buf();
        repl.set_mention_provider(Arc::new(crate::mention::CwdMentionProvider::new(
            cwd.clone(),
        )));
        let mut completed = Vec::new();
        // A subagent can ask while no turn runs.
        let mut question = None;
        let input = repl.read_input_until(|repl| {
            metadata.discard_if_changed(agent);
            if let Some(result) = metadata.try_ready() {
                apply_metadata(result, agent, &mut active, &mut current_reasoning);
                refresh_status(repl, &active, current_reasoning, &usage, agent);
                repl.draw_input()?;
            }
            while let Some(result) = catalog_tasks.try_join_next() {
                if let Err(error) = result {
                    tracing::warn!(%error, "model catalog task failed");
                }
            }
            for event in agent.drain_background_events() {
                if let Some(request_usage) = event_usage(&event) {
                    let pricing =
                        event_pricing(&event, &active.model, &active.pricing, &model_completion);
                    store.record_request(
                        &session_key,
                        RequestUsage::new(event_model(&event, &active.model), request_usage),
                    );
                    accrue_cost(repl, &mut usage, &pricing, request_usage.clone());
                }
                repl.emit_event(&event)?;
            }
            if let Some(new) = title.poll() {
                terminal_title.set(repl, new);
                repl.draw_input()?;
            }
            question = ask.waiting();
            if question.is_some() {
                return Ok(true);
            }
            completed = notifications.take_completed();
            Ok(!completed.is_empty())
        })?;
        if let Some(question) = question {
            notify_question(&repl, &question)?;
            ask.ask(question)?;
            continue;
        }
        let background = input.is_none();
        let (mut text, pasted_images) = match input {
            Some(ReplEvent::UserInput(text, images)) => (text, images),
            Some(ReplEvent::Quit) => break,
            None => (String::new(), Vec::new()),
        };
        conversation.set_interaction_mode(repl.mode());
        for message in completed {
            conversation.add(message);
        }
        let mut invoked_skill = None;
        // Shell escape: lines starting with `!` run as a shell command. The
        // command and its output go into the conversation for the next turn
        // without starting one.
        if let Some(cmdline) = text.strip_prefix('!') {
            let cmdline = cmdline.trim();
            if cmdline.is_empty() {
                continue;
            }
            if let Some(note) = run_shell_escape(&mut repl, cmdline, &cwd).await? {
                conversation.add(ConversationEntry::system_message(note));
            }
            continue;
        }
        // Slash command dispatch
        if let Some(rest) = text.strip_prefix('/') {
            let (cmd, args) = rest.split_once(' ').unwrap_or((rest, ""));
            match cmd {
                "mode" => {
                    if args.trim().is_empty() {
                        repl.println(Line::from(format!(
                            "  {} mode. Shift+Tab switches modes.",
                            repl.mode()
                        )))?;
                    } else {
                        match args.trim().parse::<InteractionMode>() {
                            Ok(mode) => {
                                repl.set_mode(mode);
                                conversation.set_interaction_mode(mode);
                                append_unsaved(store, &session_key, conversation).await?;
                                repl.println(Line::from(format!("  {mode} mode")))?;
                            }
                            Err(_) => repl.println(Line::from("  Usage: /mode [read|act]"))?,
                        }
                    }
                    continue;
                }
                "subagents" => {
                    repl.open_subagents()?;
                    continue;
                }
                "agents" | "agents-create" => {
                    let trimmed = args.trim();
                    let (first, rest) = trimmed.split_once(' ').unwrap_or((trimmed, ""));
                    let rest = rest.trim();
                    let (action, name, draft) = if cmd == "agents-create" {
                        ("create", first, (!rest.is_empty()).then_some(rest))
                    } else {
                        (first, rest, None)
                    };
                    let changed = match action {
                        "" | "list" => {
                            list_agents(&mut repl, &agent_store)?;
                            false
                        }
                        "create" => crate::agents::create_agent_flow(
                            &mut tui,
                            &mut repl,
                            agent,
                            &agent_store,
                            (!name.is_empty()).then_some(name),
                            draft,
                        )
                        .await?
                        .is_some(),
                        "delete" | "rm" => delete_agent(&mut repl, &agent_store, name)?,
                        "reset" => {
                            let Some(choice) = switch_model_interactively(
                                agent,
                                &default_model_str,
                                config,
                                &mut repl,
                            )
                            .await?
                            else {
                                continue;
                            };
                            conversation.set_system(&default_system_prompt);
                            system_prompt = default_system_prompt.clone();
                            active = choice;
                            store.update_model(&session_key, &active.model).await?;
                            agent.llm_mut().reasoning = default_reasoning;
                            current_reasoning = default_reasoning;
                            refresh_status(&mut repl, &active, current_reasoning, &usage, agent);
                            repl.println(Line::from(Span::styled(
                                "  Reset to default agent",
                                S_AGENT,
                            )))?;
                            false
                        }
                        _ => {
                            repl.println(Line::from(
                                "  Usage: /agents [list|create <name>|delete <name>|reset]",
                            ))?;
                            false
                        }
                    };
                    if changed {
                        repl.set_available_commands(
                            build_available_commands(skill_provider, &agent_store).await,
                        );
                    }
                    continue;
                }
                "model" | "models" => {
                    if let Some(choice) =
                        handle_model_command(args, agent, config, &mut tui, &mut repl).await?
                    {
                        active = choice;
                        store.update_model(&session_key, &active.model).await?;
                        refresh_status(&mut repl, &active, current_reasoning, &usage, agent);
                    }
                    continue;
                }
                "thinking" => {
                    let input = args.trim();
                    let level = if input.is_empty() {
                        let levels = <ReasoningLevel as strum::VariantArray>::VARIANTS;
                        let labels: Vec<_> = levels.iter().map(|level| level.label()).collect();
                        let mut picker = ChoicePicker::new(
                            format!("Thinking (current: {current_reasoning})"),
                            crate::setup::options(&labels),
                        );
                        run_choice(&mut tui, &mut picker)?
                            .and_then(|resp| levels.get(resp.selected).copied())
                    } else {
                        match input {
                            "med" | "on" => Some(ReasoningLevel::Medium),
                            input => match input.parse() {
                                Ok(level) => Some(level),
                                Err(_) => {
                                    repl.println(Line::from(
                                        "  Usage: /thinking [off|minimal|low|medium|high|xhigh|max]",
                                    ))?;
                                    None
                                }
                            },
                        }
                    };
                    if let Some(level) = level {
                        agent.llm_mut().reasoning = level;
                        current_reasoning = level;
                        refresh_status(&mut repl, &active, current_reasoning, &usage, agent);
                        repl.println(Line::from(Span::styled(
                            format!("  Thinking: {level}"),
                            S_AGENT,
                        )))?;
                    }
                    continue;
                }
                "reasoning" => {
                    display::reasoning(&mut repl, args)?;
                    continue;
                }
                "tools" => {
                    display::tools(&mut repl, agent, args)?;
                    continue;
                }
                "new" => {
                    persist_cost_usage(store, &session_key, &usage, repl.last_usage()).await?;
                    repl.clear_transcript()?;
                    if conversation.summarizable_entry_count() > 0 {
                        append_unsaved(store, &session_key, conversation).await?;
                    }
                    config.session_auto_compact = None;
                    crate::autocompact::apply_settings(agent, config);
                    session_key = new_session_key();
                    children.follow(store, &session_key);
                    drop(std::mem::replace(
                        &mut writer,
                        store.claim_writer(&session_key)?,
                    ));
                    presence.switch(&session_key, agent.working_dir().unwrap_or(Path::new(".")));
                    use_transcript(&mut repl, store, &session_key, None);
                    *conversation = crate::session::new_conversation(&system_prompt);
                    conversation.set_interaction_mode(repl.mode());
                    title.switch(None);
                    terminal_title.set(&mut repl, "");
                    turn_count = 0;
                    usage = SessionUsage::default();
                    reset_status(&mut repl, &active, current_reasoning, agent);
                    repl.println(Line::from(Span::styled("  New session started", S_AGENT)))?;
                    continue;
                }
                "clear" => {
                    repl.clear_transcript()?;
                    // The transcript keeps what was said; a reader of it
                    // starts again after this point.
                    let system = usize::from(
                        conversation
                            .entries()
                            .first()
                            .is_some_and(|e| e.is_system()),
                    );
                    conversation.truncate(system);
                    append_unsaved(store, &session_key, conversation).await?;
                    use_transcript(&mut repl, store, &session_key, None);
                    *conversation = crate::session::new_conversation(&system_prompt);
                    conversation.set_interaction_mode(repl.mode());
                    terminal_title.set(&mut repl, title.current().unwrap_or(""));
                    turn_count = 0;
                    usage = SessionUsage::default();
                    append_unsaved(store, &session_key, conversation).await?;
                    reset_status(&mut repl, &active, current_reasoning, agent);
                    persist_cost_usage(store, &session_key, &usage, repl.last_usage()).await?;
                    repl.println(Line::from(Span::styled("  Conversation cleared", S_AGENT)))?;
                    continue;
                }
                "autocompact" => {
                    handle_autocompact(args, agent, config, &active.model, &mut repl)?;
                    continue;
                }

                "undo" => {
                    if notifications.active_count().await > 0 {
                        repl.println(Line::from("  Wait for subagents to finish before undo."))?;
                        continue;
                    }
                    if let Some((prompt, images)) = undo_prompt(conversation) {
                        append_unsaved(store, &session_key, conversation).await?;
                        turn_count = conversation
                            .entries()
                            .iter()
                            .filter(|entry| entry.is_user())
                            .count();
                        repl.clear_transcript()?;
                        replay_history(&mut repl, store, &session_key)?;
                        refresh_status(&mut repl, &active, current_reasoning, &usage, agent);
                        repl.println(Line::from("  Last user message and replies removed."))?;
                        repl.restore_input(&prompt, images);
                    } else {
                        repl.println(Line::from("  Nothing to undo."))?;
                    }
                    continue;
                }
                "compact" | "retry" => {
                    let resume = if cmd == "compact" {
                        let accounting = UsageAccounting {
                            total: &mut usage,
                            active: &active,
                            catalog: &model_completion,
                            store,
                            session_key: &session_key,
                            presence: &presence_updates,
                            ask: &mut ask,
                        };
                        compact_conversation(agent, conversation, &mut repl, accounting).await?;
                        refresh_status(&mut repl, &active, current_reasoning, &usage, agent);
                        append_unsaved(store, &session_key, conversation).await?;
                        steer(&mut repl, conversation)?
                    } else {
                        prepare_retry(
                            args,
                            conversation,
                            &mut repl,
                            &notifications,
                            store,
                            &session_key,
                        )
                        .await?
                    };
                    if resume {
                        conversation.mark_turn_start();
                        run_turn_loop(
                            agent,
                            conversation,
                            &mut repl,
                            UsageAccounting {
                                total: &mut usage,
                                active: &active,
                                catalog: &model_completion,
                                store,
                                session_key: &session_key,
                                presence: &presence_updates,
                                ask: &mut ask,
                            },
                            &mut notifications,
                        )
                        .await?;
                        startup.tool_sync.sync(agent.tools_mut()).await;
                        refresh_status(&mut repl, &active, current_reasoning, &usage, agent);
                        append_unsaved(store, &session_key, conversation).await?;
                    }
                    continue;
                }
                "sessions" | "resume" => {
                    if state.ephemeral {
                        repl.println(Line::from(
                            "  Session switching is unavailable in ephemeral mode.",
                        ))?;
                        continue;
                    }
                    persist_cost_usage(store, &session_key, &usage, repl.last_usage()).await?;
                    if conversation.summarizable_entry_count() > 0 {
                        append_unsaved(store, &session_key, conversation).await?;
                    }
                    // Load every directory's sessions so /resume can switch
                    // across working directories; tabs scope the view in-UI.
                    let store_sessions = crate::session::list_all_sessions().await?;
                    let mut flat = flatten_sessions(&store_sessions);
                    if flat.is_empty() {
                        repl.println(Line::from("  No sessions saved."))?;
                        continue;
                    }
                    if let Some(index) = choose_session(
                        &mut tui,
                        &mut flat,
                        "Switch session:",
                        Some(&session_key),
                        false,
                        agent.working_dir(),
                    )
                    .await?
                    {
                        let chosen = &flat[index];
                        if chosen.summary.chat_key != session_key {
                            let new_store = chosen.store;
                            let new_writer = match new_store.claim_writer(&chosen.summary.chat_key)
                            {
                                Ok(writer) => writer,
                                Err(error) => {
                                    repl.println(Line::from(format!("  {error:#}")))?;
                                    continue;
                                }
                            };
                            config.session_auto_compact = None;
                            crate::autocompact::apply_settings(agent, config);
                            // If the session lives in another directory, chdir
                            // there first so relative tool paths line up.
                            if let Some(ref wd) = chosen.summary.working_dir {
                                let target = Path::new(wd);
                                if Some(target) != agent.working_dir() {
                                    if target.is_dir() {
                                        agent.set_working_dir(target.to_path_buf());
                                    } else {
                                        repl.println(Line::from(format!(
                                            "  Session directory no longer exists: {wd}"
                                        )))?;
                                        continue;
                                    }
                                }
                            }
                            *store = new_store.clone();
                            drop(std::mem::replace(&mut writer, new_writer));
                            session_key = chosen.summary.chat_key.clone();
                            children.follow(store, &session_key);
                            if let Some(dir) = agent.working_dir() {
                                agent.llm_mut().session_id = Some(crate::session::cache_key(dir)?);
                            }
                            *conversation =
                                load_conversation_from(store, &session_key, &system_prompt).await?;
                            presence.switch(
                                &session_key,
                                agent.working_dir().unwrap_or(Path::new(".")),
                            );
                            repl.set_mode(conversation.interaction_mode());
                            title.switch(chosen.summary.title.clone());
                            if let Some(saved) = title.current() {
                                presence_updates.title(&session_key, saved);
                            }
                            terminal_title.set(&mut repl, &session_display_name(chosen.summary));
                            turn_count = conversation
                                .entries()
                                .iter()
                                .filter(|e| e.is_user())
                                .count();
                            // Restore the running cost and last token usage from
                            // the chosen session so the status bar continues
                            // where that session left off (parity with startup
                            // `flashmind resume`).
                            usage = summary_totals(chosen.summary);
                            if let Some(u) = summary_usage(chosen.summary) {
                                repl.set_usage(u.prompt_tokens, u.completion_tokens);
                            }
                            refresh_status(&mut repl, &active, current_reasoning, &usage, agent);
                            repl.clear_transcript()?;
                            replay_history(&mut repl, store, &session_key)?;
                            let title = chosen
                                .summary
                                .title
                                .as_deref()
                                .unwrap_or(truncate_utf8(&session_key, 20));
                            repl.println(Line::from(Span::styled(
                                format!("  Switched to: {title}"),
                                S_AGENT,
                            )))?;
                            for line in always_skill_lines(always_skills) {
                                repl.println(line)?;
                            }
                        }
                    }
                    continue;
                }
                "rename" => {
                    let new_title = args.trim();
                    if new_title.is_empty() {
                        repl.println(Line::from("  Usage: /rename <new title>"))?;
                    } else {
                        store.update_title(&session_key, new_title).await?;
                        title.rename(new_title);
                        presence_updates.title(&session_key, new_title);
                        terminal_title.set(&mut repl, new_title);
                        repl.println(Line::from(Span::styled(
                            format!("  Session renamed to: {new_title}"),
                            S_AGENT,
                        )))?;
                    }
                    continue;
                }
                "system" => {
                    let input = args.trim();
                    if input.is_empty() {
                        let current = conversation
                            .entries()
                            .first()
                            .filter(|e| e.is_system())
                            .map(|e| e.content())
                            .unwrap_or("(none)");
                        repl.println(Line::default())?;
                        for line in current.lines() {
                            repl.println(Line::from(format!("  {line}")))?;
                        }
                        repl.println(Line::default())?;
                    } else {
                        system_prompt = format!("{input}{skill_context}");
                        conversation.set_system(&system_prompt);
                        repl.println(Line::from(Span::styled("  System prompt updated", S_AGENT)))?;
                    }
                    continue;
                }
                "export" => {
                    let path = if args.trim().is_empty() {
                        let ts = chrono::Utc::now().format("%Y%m%d-%H%M%S");
                        format!("flsh-export-{ts}.md")
                    } else {
                        args.trim().to_string()
                    };
                    append_unsaved(store, &session_key, conversation).await?;
                    let written = match crate::session::export_transcript(store, &session_key).await
                    {
                        Ok(output) => std::fs::write(cwd.join(&path), &output).map_err(Into::into),
                        Err(error) => Err(error),
                    };
                    if let Err(e) = written {
                        repl.println(Line::from(Span::styled(
                            format!("  Export failed: {e}"),
                            S_TOOL_FAIL,
                        )))?;
                    } else {
                        repl.println(Line::from(Span::styled(
                            format!("  Exported to {path}"),
                            S_AGENT,
                        )))?;
                    }
                    continue;
                }
                "fork" => {
                    append_unsaved(store, &session_key, conversation).await?;
                    let new_key = new_session_key();
                    let new_writer = store.claim_writer(&new_key)?;
                    let count = store.branch(&session_key, &new_key).await?;
                    // Copy metadata with a "(fork)" suffix
                    let sessions = store.list_sessions().await?;
                    let old_title = sessions
                        .iter()
                        .find(|s| s.chat_key == session_key)
                        .and_then(|s| s.title.as_deref())
                        .unwrap_or("untitled");
                    let fork_title = format!("{old_title} (fork)");
                    let cwd = agent
                        .working_dir()
                        .and_then(Path::to_str)
                        .map(str::to_owned);
                    store
                        .save_meta(
                            &new_key,
                            Some(&fork_title),
                            Some(&active.model.to_string()),
                            cwd.as_deref(),
                        )
                        .await?;
                    config.session_auto_compact = None;
                    crate::autocompact::apply_settings(agent, config);
                    session_key = new_key;
                    children.follow(store, &session_key);
                    drop(std::mem::replace(&mut writer, new_writer));
                    presence.switch(&session_key, agent.working_dir().unwrap_or(Path::new(".")));
                    title.switch(Some(fork_title.clone()));
                    presence_updates.title(&session_key, &fork_title);
                    terminal_title.set(&mut repl, &fork_title);
                    repl.println(Line::from(Span::styled(
                        format!("  Forked session ({count} entries) — {fork_title}"),
                        S_AGENT,
                    )))?;
                    continue;
                }
                "skills" => {
                    display::skills(&mut repl, skill_provider).await?;
                    continue;
                }
                "status" => {
                    repl.println(Line::default())?;
                    let mut rows: Vec<(&str, String)> = Vec::new();
                    rows.push(("model", active.model.name().to_string()));
                    rows.push(("thinking", format!("{current_reasoning}")));
                    if let Some(cw) = active.context_window {
                        let used = repl.last_usage().map(|u| u.prompt_tokens).unwrap_or(0);
                        let pct = context_pct(used, cw);
                        rows.push(("context", format!("{used}/{cw} ({pct}%)")));
                    } else {
                        rows.push(("context", "unknown".to_string()));
                    }
                    rows.push(("mode", repl.mode().to_string()));
                    rows.push(("cost", format!("${}", usage.total_cost)));
                    rows.push(("session", session_key.clone()));
                    rows.push(("turns", format!("{turn_count}")));
                    if let Some(branch) = current_git_branch(agent.working_dir()) {
                        rows.push(("branch", branch));
                    }
                    for (label, value) in rows {
                        repl.println(Line::from(vec![
                            Span::styled(format!("  {label:<10}"), S_DIM),
                            Span::raw(value),
                        ]))?;
                    }
                    repl.println(Line::default())?;
                    continue;
                }
                "context" => {
                    display::context(&mut repl, conversation, active.context_window)?;
                    continue;
                }
                "quit" => break,
                "help" => {
                    display::help(&mut repl)?;
                    continue;
                }
                _ => {
                    // Custom agent: `/{name} [message]` switches the active
                    // agent persistently. With a message, the switch happens and
                    // the message is sent this turn; without one, it just switches.
                    if let Some(def) = agent_store.get(cmd) {
                        let result = repl
                            .run_cancellable_task(
                                "switching agent",
                                tokio::time::timeout(
                                    MODEL_COMMAND_TIMEOUT,
                                    crate::agents::apply_agent(agent, config, &def, &mut tui),
                                ),
                            )
                            .await?;
                        let applied = match result {
                            Some(Ok(result)) => result?,
                            Some(Err(_)) => {
                                repl.println(Line::from(
                                    "  Agent switch timed out; current agent unchanged.",
                                ))?;
                                continue;
                            }
                            None => continue,
                        };
                        system_prompt = format!("{}{skill_context}", def.system_prompt);
                        conversation.set_system(&system_prompt);
                        if let Some(choice) = applied.model {
                            active = choice;
                            store.update_model(&session_key, &active.model).await?;
                        }
                        if let Some(r) = applied.reasoning {
                            current_reasoning = r;
                        }
                        refresh_status(&mut repl, &active, current_reasoning, &usage, agent);
                        if args.trim().is_empty() {
                            continue;
                        }
                        text = args.trim().to_string();
                    } else if let Some(skill) = skill_provider.read().await.get(cmd).cloned() {
                        conversation.add(skill_message(cmd, &skill.body));
                        text = skill_prompt(cmd, args);
                        invoked_skill = Some(skill);
                    }
                }
            }
        }

        metadata.discard_if_changed(agent);
        if metadata.is_pending() {
            let Some(result) = repl
                .run_cancellable_task("loading model", metadata.ready())
                .await?
            else {
                continue;
            };
            if let Some(result) = result {
                apply_metadata(result, agent, &mut active, &mut current_reasoning);
            }
        }

        if !background {
            if title.current().is_none() {
                terminal_title.set(&mut repl, &text);
            }
            title.start(
                state.titles.titler(agent),
                &text,
                crate::session_title::Destination {
                    key: &session_key,
                    store: Some(store),
                    presence: &presence_updates,
                },
            );

            // Add user message to conversation
            if let Some(skill) = invoked_skill {
                repl.show_skill(&skill.meta.name, &skill.body)?;
            }
            // Resolve @mentions: attach referenced file contents as a context
            // developer entry placed immediately before the user message.
            let mentions = crate::mention::extract_mentions(&text);
            if let Some(ctx) = crate::mention::build_context_block(&cwd, &mentions) {
                conversation.add(ConversationEntry::system_message(ctx));
            }
            if let Some(ctx) = crate::mention::search_context(&cwd, &text).await {
                conversation.add(ConversationEntry::system_message(ctx));
            }
            if pasted_images.is_empty() || agent.capabilities().images {
                conversation.add(user_entry(&text, pasted_images));
            } else {
                // Only this user can read a new temporary directory.
                let saved = tempfile::Builder::new()
                    .prefix("flsh-images-")
                    .tempdir()
                    .context("no temporary directory")
                    .and_then(|dir| Ok((save_pasted_images(&pasted_images, dir.path())?, dir)));
                let saved = match saved {
                    Ok((saved, dir)) => {
                        if state.ephemeral {
                            ephemeral_images.push(dir);
                        } else {
                            // The transcript names these files.
                            let _ = dir.keep();
                        }
                        saved
                    }
                    Err(error) => {
                        repl.println(Line::from(Span::styled(
                            format!("  Could not save the pasted images: {error:#}"),
                            S_TOOL_FAIL,
                        )))?;
                        Vec::new()
                    }
                };
                conversation.add(ConversationEntry::user(with_saved_images(&text, &saved)));
            }
            // The prompt is saved now, so the screen can read it back after
            // it has dropped it.
            if let Some(offset) = append_unsaved(store, &session_key, conversation).await? {
                repl.mark_prompt_offset(offset);
            }
        }

        // Fold any messages queued during the previous turn into this same
        // turn, so the agent responds to everything typed at once instead of
        // surfacing each queued message as its own sequential follow-up turn.
        // Each is echoed (it was only shown dimmed while queued) and appended
        // as its own user entry, preserving message boundaries.
        steer(&mut repl, conversation)?;

        conversation.mark_turn_start();

        run_turn_loop(
            agent,
            conversation,
            &mut repl,
            UsageAccounting {
                total: &mut usage,
                active: &active,
                catalog: &model_completion,
                store,
                session_key: &session_key,
                presence: &presence_updates,
                ask: &mut ask,
            },
            &mut notifications,
        )
        .await?;
        if let Some(path) = agent.working_dir() {
            store.update_working_dir(&session_key, path).await?;
        }
        startup.tool_sync.sync(agent.tools_mut()).await;
        repl.set_available_commands(build_available_commands(skill_provider, &agent_store).await);
        turn_count += 1;
        if !repl.has_pending_input() {
            let reply = conversation
                .entries()
                .last()
                .filter(|entry| entry.is_assistant());
            let text = reply.map_or("The turn has ended.", |entry| entry.content());
            repl.notify_if_unfocused(&format!("flsh: {text}"))?;
        }

        refresh_status(&mut repl, &active, current_reasoning, &usage, agent);

        conversation.set_interaction_mode(repl.mode());
        append_unsaved(store, &session_key, conversation).await?;

        // Metadata for a session the first turn created. The title is left
        // alone: it may already be written.
        if turn_count == 1 {
            store.update_model(&session_key, &active.model).await?;
            if let Some(dir) = agent.working_dir().filter(|dir| dir.to_str().is_some()) {
                store.update_working_dir(&session_key, dir).await?;
            }
        }
        if let Some(new) = title.poll() {
            terminal_title.set(&mut repl, new);
        }

        persist_cost_usage(store, &session_key, &usage, repl.last_usage()).await?;
    }

    // Final save on exit
    if turn_count > 0
        || conversation
            .entries()
            .iter()
            .any(|entry| entry.is_user() || entry.is_summary())
    {
        conversation.set_interaction_mode(repl.mode());
        append_unsaved(store, &session_key, conversation).await?;
    }
    persist_cost_usage(store, &session_key, &usage, repl.last_usage()).await?;

    drop(repl);
    tui.suspend()?;
    println!("{}", UsageSummary(&usage));
    if !state.ephemeral {
        println!("Resume: flsh resume {session_key}");
    }

    presence.shutdown().await;

    Ok(())
}

// ---------------------------------------------------------------------------
// Turn-based agent loop
// ---------------------------------------------------------------------------

/// Removes the last user message and what follows it. The files, searches and
/// skill that came with the message stay.
fn undo_conversation(conversation: &mut Conversation) -> bool {
    let Some((_, prompt)) = last_prompt(conversation.entries()) else {
        return false;
    };
    conversation.truncate(prompt);
    conversation.mark_turn_start();
    true
}

/// Removes the last user message with all that came with it and follows it.
/// Returns what the user typed.
fn undo_prompt(conversation: &mut Conversation) -> Option<(String, Vec<PastedImage>)> {
    let entries = conversation.entries();
    let (start, prompt) = last_prompt(entries)?;
    let mut text = entries[prompt].content().to_owned();
    let images = prompt_images(&entries[prompt]);
    let mut first = prompt;
    while let Some(entry) = entries[start..first].last() {
        let skill = skill_entry(entry.content());
        if !entry.is_system_message()
            || skill.is_none() && !crate::mention::is_context_block(entry.content())
        {
            break;
        }
        first -= 1;
        if let Some((name, _)) = skill {
            text = typed_skill(&name, &text);
            break;
        }
    }
    conversation.truncate(first);
    conversation.mark_turn_start();
    Some((text, images))
}

/// Where the entries since the last compaction start, and the last user
/// message in them.
fn last_prompt(entries: &[ConversationEntry]) -> Option<(usize, usize)> {
    let start = entries
        .iter()
        .rposition(ConversationEntry::is_summary)
        .map_or(0, |index| index + 1);
    let prompt = entries[start..].iter().rposition(|entry| entry.is_user())?;
    Some((start, start + prompt))
}

/// A run whose retries wait for the network, or until the user adds something.
fn attended_run(conversation: &mut Conversation, repl: &Repl<'_>) -> AgentRun {
    AgentRun::new(conversation, AgentInput::Resume, None)
        .waiting_for_network(std::time::Duration::MAX)
        .woken_by(repl.message_waiting())
}

/// Run the agent turn loop: stream one LLM turn, execute tool calls, repeat.
async fn run_turn_loop(
    agent: &mut Agent,
    conversation: &mut Conversation,
    repl: &mut Repl<'_>,
    mut accounting: UsageAccounting<'_>,
    notifications: &mut Notifications,
) -> Result<()> {
    let mut cancel = CancellationToken::new();
    if let Some(path) = agent.working_dir() {
        run_checkpoint(
            repl,
            &cancel,
            accounting
                .store
                .update_working_dir(accounting.session_key, path),
        )
        .await?;
    }
    let mut run = attended_run(conversation, repl);
    repl.mark_turn_start();

    loop {
        let (rendered, boundary) = {
            let mut step = run.advance(agent, conversation, &cancel);
            let mut rendered = {
                let tapped = &mut step;
                tokio::pin!(tapped);
                stream_accounted_events(repl, &cancel, tapped, &mut accounting).await
            };
            // Finish the step even if rendering stopped early.
            if rendered.is_err() {
                cancel.cancel();
            }
            while let Some(event) = step.next().await {
                if rendered.is_ok()
                    && let Err(error) = repl.emit_event(&event)
                {
                    rendered = Err(error);
                    cancel.cancel();
                }
            }
            let boundary = step
                .take_result()
                .unwrap_or_else(|| Err(anyhow::anyhow!("Agent step ended without a result")));
            (rendered, boundary)
        };

        if matches!(boundary, Ok(RunBoundary::Checkpoint(_))) || rendered.is_err() {
            save_turn(repl, &cancel, &accounting, conversation).await?;
            save_accounted_usage(repl, &cancel, &accounting).await?;
        }
        let cancelled = rendered?;
        if cancelled || cancel.is_cancelled() {
            run.finish(conversation);
            answer_open_tool_calls(conversation, "Cancelled by user.");
            mark_cancelled_turn(conversation);
            save_turn(repl, &cancel, &accounting, conversation).await?;
            finish_cancelled_turn(repl)?;
            if resume_queued_turn(repl, conversation, &mut cancel)? {
                run = attended_run(conversation, repl);
                continue;
            }
            break;
        }

        match boundary {
            Ok(RunBoundary::BeforeModel) => {
                conversation.set_interaction_mode(repl.mode());
                sync_workspace_context(agent, conversation);
                notifications.deliver(conversation);
                steer(repl, conversation)?;
                save_turn(repl, &cancel, &accounting, conversation).await?;
                while steer(repl, conversation)? {
                    save_turn(repl, &cancel, &accounting, conversation).await?;
                }
            }
            Ok(RunBoundary::Checkpoint(_)) => {}
            Ok(RunBoundary::Tools(tool_calls)) => {
                let interrupted = execute_tools(
                    agent,
                    conversation,
                    repl,
                    &tool_calls,
                    &cancel,
                    &mut accounting,
                )
                .await?;
                if interrupted {
                    run.finish(conversation);
                    if cancel.is_cancelled() {
                        mark_cancelled_turn(conversation);
                    }
                    save_turn(repl, &cancel, &accounting, conversation).await?;
                    if cancel.is_cancelled() {
                        finish_cancelled_turn(repl)?;
                        if resume_queued_turn(repl, conversation, &mut cancel)? {
                            run = attended_run(conversation, repl);
                            continue;
                        }
                    } else {
                        repl.finish_turn()?;
                    }
                    break;
                }
                if steer(repl, conversation)? {
                    save_turn(repl, &cancel, &accounting, conversation).await?;
                }
            }
            Ok(RunBoundary::Settling) => {
                let delivered = notifications.deliver(conversation);
                if steer(repl, conversation)? || delivered {
                    save_turn(repl, &cancel, &accounting, conversation).await?;
                    run.continue_turn();
                }
            }
            Ok(RunBoundary::Done(_)) => {
                save_turn(repl, &cancel, &accounting, conversation).await?;
                repl.finish_turn()?;
                if let Some(balance) = crate::credits::fetch(agent.provider()).await {
                    let summary = crate::credits::CreditSummary {
                        provider: agent.provider().name(),
                        balance: &balance,
                        consumed: (agent.provider().name() == "openrouter"
                            && !accounting.total.cost_unknown)
                            .then_some(accounting.total.total_cost),
                    }
                    .to_string();
                    repl.emit_event(&AgentEvent::Status(summary))?;
                }
                break;
            }
            Err(error) => {
                run.finish(conversation);
                answer_open_tool_calls(conversation, "The turn ended before this tool completed.");
                save_turn(repl, &cancel, &accounting, conversation).await?;
                save_accounted_usage(repl, &cancel, &accounting).await?;
                repl.emit_event(&AgentEvent::Error(error.to_string()))?;
                repl.finish_turn()?;
                break;
            }
        }
    }

    run.finish(conversation);
    Ok(())
}

// ---------------------------------------------------------------------------
// Turn-loop helpers
// ---------------------------------------------------------------------------

/// [`sync_workspace_context`] for a session whose system prompt was written
/// for `start`: adds nothing while the agent has not left that directory.
pub(crate) fn sync_changed_workspace(agent: &Agent, conversation: &mut Conversation, start: &Path) {
    let noted = |entry: &ConversationEntry| matches!(&entry.kind, EntryKind::Developer { tag, .. } if tag.as_deref() == Some("workspace"));
    if agent.working_dir() != Some(start) || conversation.entries().iter().any(noted) {
        sync_workspace_context(agent, conversation);
    }
}

fn sync_workspace_context(agent: &Agent, conversation: &mut Conversation) {
    let Some(path) = agent.working_dir() else {
        return;
    };
    let system = conversation
        .entries()
        .first()
        .filter(|entry| entry.is_system())
        .map_or("", ConversationEntry::content);
    // Kept with the entry, so a prompt that `/system` or a persona replaced
    // gets the instructions again.
    let in_prompt = system.contains(crate::instructions::HEADING);
    let metadata = serde_json::json!({"working_dir": path, "claude": crate::is_claude_model(&agent.llm().model), "in_prompt": in_prompt});
    let previous = restore_conversation_entries(conversation)
        .iter()
        .rev()
        .find_map(|entry| match &entry.kind {
            EntryKind::Developer { tag, metadata, .. } if tag.as_deref() == Some("workspace") => {
                metadata.as_ref()
            }
            _ => None,
        });
    if previous == Some(&metadata) {
        return;
    }
    let instructions = crate::instructions::project_instructions(
        path,
        crate::instructions::global_level(),
        crate::is_claude_model(&agent.llm().model),
    );
    let earlier = in_prompt || previous.is_some();
    let project = if instructions.is_empty() {
        let mut note = String::from("This directory has no project instructions.");
        if earlier {
            note.push_str(" Earlier project instructions no longer apply.");
        }
        note
    } else if system.contains(&instructions) {
        "The project instructions in the system prompt apply here.".into()
    } else if earlier {
        format!(
            "The project instructions below replace all earlier project instructions.\n{instructions}"
        )
    } else {
        format!("Project instructions for this directory follow.\n{instructions}")
    };
    let mut entry = ConversationEntry::system_message(format!(
        "Current session working directory: {}. Commands and file tools resolve paths here. {project}",
        path.display(),
    ));
    if let EntryKind::Developer {
        tag,
        metadata: data,
        ..
    } = &mut entry.kind
    {
        *tag = Some("workspace".into());
        *data = Some(metadata);
    }
    conversation.add(entry);
}

fn notify_question(repl: &Repl<'_>, question: &Question) -> io::Result<()> {
    if question.is_stale() {
        return Ok(());
    }
    repl.notify_if_unfocused("flsh: A command waits for your answer.")
}

struct UsageAccounting<'a> {
    total: &'a mut SessionUsage,
    active: &'a ModelChoice,
    catalog: &'a crate::model_completion::ModelCompletion,
    store: &'a SessionStore,
    session_key: &'a str,
    presence: &'a crate::presence::Updates,
    ask: &'a mut ask::AskUser,
}

async fn stream_accounted_events(
    repl: &mut Repl<'_>,
    cancel: &CancellationToken,
    mut stream: impl Stream<Item = AgentEvent> + Unpin,
    accounting: &mut UsageAccounting<'_>,
) -> io::Result<bool> {
    loop {
        // A question ends the display of this part of the stream, so the
        // picker can take the terminal. The stream goes on after the answer.
        let mut question = None;
        let part = futures_util::stream::poll_fn(|cx| {
            if let Poll::Ready(asked) = accounting.ask.poll(cx) {
                question = Some(asked);
                return Poll::Ready(None);
            }
            stream.poll_next_unpin(cx)
        });
        let cancelled = repl
            .stream_events_with(cancel, part, |repl, event| {
                if let Some(usage) = event_usage(event) {
                    let pricing = event_pricing(
                        event,
                        &accounting.active.model,
                        &accounting.active.pricing,
                        accounting.catalog,
                    );
                    accounting.store.record_request(
                        accounting.session_key,
                        RequestUsage::new(event_model(event, &accounting.active.model), usage),
                    );
                    accrue_cost(repl, accounting.total, &pricing, usage.clone());
                }
            })
            .await?;
        match question {
            Some(question) if !cancelled && !cancel.is_cancelled() => {
                notify_question(repl, &question)?;
                if accounting.ask.ask(question)? {
                    cancel.cancel();
                }
            }
            _ => return Ok(cancelled),
        }
    }
}

async fn save_accounted_usage(
    repl: &mut Repl<'_>,
    cancel: &CancellationToken,
    accounting: &UsageAccounting<'_>,
) -> Result<()> {
    let last_usage = repl.last_usage().cloned();
    let persist = persist_cost_usage(
        accounting.store,
        accounting.session_key,
        accounting.total,
        last_usage.as_ref(),
    );
    run_checkpoint(repl, cancel, persist).await
}

fn event_usage(event: &AgentEvent) -> Option<&TokenUsage> {
    match event {
        AgentEvent::Usage(usage) | AgentEvent::CompactionUsage { usage, .. } => Some(usage),
        AgentEvent::SpawnedEvent { event, .. } => event_usage(event),
        _ => None,
    }
}

/// The model that made the request `event` reports: a delegated agent's or
/// the compaction model when it says, otherwise `parent`.
fn event_model<'a>(event: &'a AgentEvent, parent: &'a Model) -> &'a Model {
    match event {
        AgentEvent::SpawnedEvent { model, event, .. } => {
            event_model(event, model.as_ref().unwrap_or(parent))
        }
        AgentEvent::CompactionUsage { model, .. } => model,
        _ => parent,
    }
}

fn event_pricing(
    event: &AgentEvent,
    parent: &Model,
    pricing: &ModelPricing,
    catalog: &crate::model_completion::ModelCompletion,
) -> ModelPricing {
    if let AgentEvent::SpawnedEvent {
        model: Some(model), ..
    }
    | AgentEvent::CompactionUsage { model, .. } = event
        && model != parent
    {
        return catalog.pricing(model).unwrap_or_default();
    }
    pricing.clone()
}

/// Add a request's cost to the session total and its tokens to the turn
/// summary.
fn accrue_cost(
    repl: &mut Repl<'_>,
    total: &mut SessionUsage,
    pricing: &ModelPricing,
    usage: TokenUsage,
) {
    repl.add_usage(&usage, Some(pricing));
    total.add(&usage, pricing);
    if !total.cost_unknown {
        repl.set_cost(total.total_cost);
    }
}

/// A user entry carrying any pasted images as image parts.
pub(crate) fn user_entry(text: &str, images: Vec<PastedImage>) -> ConversationEntry {
    if images.is_empty() {
        return ConversationEntry::user(text);
    }
    let parts: Vec<ContentPart> = images
        .into_iter()
        .map(|img| ContentPart::Image {
            media_type: img.media_type,
            data: img.data,
        })
        .collect();
    ConversationEntry::user_with_parts(text, parts)
}

/// The images of a [`user_entry`].
fn prompt_images(entry: &ConversationEntry) -> Vec<PastedImage> {
    let EntryKind::User { parts, .. } = &entry.kind else {
        return Vec::new();
    };
    let images = parts.iter().flatten().filter_map(|part| match part {
        ContentPart::Image { media_type, data } => Some(PastedImage {
            media_type: media_type.clone(),
            data: data.clone(),
        }),
        _ => None,
    });
    images.collect()
}

/// Keep accepting input during persistence without dropping an unfinished write.
async fn run_checkpoint<T>(
    repl: &mut Repl<'_>,
    cancel: &CancellationToken,
    work: impl Future<Output = Result<T>>,
) -> Result<T> {
    tokio::pin!(work);
    let mut result = None;
    let ui = repl
        .run_tool_ui(cancel, async {
            result = Some(work.as_mut().await);
        })
        .await;
    let value = match result {
        Some(result) => result?,
        None => work.await?,
    };
    ui?;
    Ok(value)
}

/// Save what the turn added to the conversation.
async fn save_turn(
    repl: &mut Repl<'_>,
    cancel: &CancellationToken,
    accounting: &UsageAccounting<'_>,
    conversation: &mut Conversation,
) -> Result<()> {
    let save = append_unsaved(accounting.store, accounting.session_key, conversation);
    run_checkpoint(repl, cancel, save).await.map(drop)
}

/// Save the running cost and last token usage so a resumed session restores
/// them.
async fn persist_cost_usage(
    store: &SessionStore,
    session_key: &str,
    usage: &SessionUsage,
    last_usage: Option<&TokenUsage>,
) -> Result<()> {
    store
        .update_session_usage(session_key, usage, last_usage)
        .await
        .context("Could not save session cost and usage")?;
    Ok(())
}

/// Add messages typed during the running turn to the conversation, so the
/// model reads them on its next request instead of after the turn ends.
/// Commands remain queued for the main input loop. Returns whether messages
/// were added, so commands alone do not start another model request.
fn steer(repl: &mut Repl<'_>, conversation: &mut Conversation) -> Result<bool> {
    let mut added = false;
    while let Some((text, images)) = repl.take_pending_message() {
        repl.replay_user_input(&text)?;
        conversation.add(user_entry(&text, images));
        added = true;
    }
    Ok(added)
}

fn mark_cancelled_turn(conversation: &mut Conversation) {
    conversation.add(ConversationEntry::system_message(INTERRUPTED_TURN));
}

fn finish_cancelled_turn(repl: &mut Repl<'_>) -> io::Result<()> {
    repl.emit_event(&AgentEvent::Cancelled)?;
    repl.finish_turn()
}

fn resume_queued_turn(
    repl: &mut Repl<'_>,
    conversation: &mut Conversation,
    cancel: &mut CancellationToken,
) -> Result<bool> {
    if !repl.has_pending_input() {
        return Ok(false);
    }
    conversation.strip_agent_progress();
    conversation.strip_memories();
    if !steer(repl, conversation)? {
        return Ok(false);
    }
    conversation.mark_turn_start();
    repl.mark_turn_start();
    *cancel = CancellationToken::new();
    Ok(true)
}

/// Execute tool calls. Returns `true` if a tool interrupted (caller should break).
async fn execute_tools(
    agent: &mut Agent,
    conversation: &mut Conversation,
    repl: &mut Repl<'_>,
    tool_calls: &[flashmind_types::ToolCall],
    cancel: &CancellationToken,
    accounting: &mut UsageAccounting<'_>,
) -> Result<bool, io::Error> {
    for batch in agent.tool_batches(tool_calls) {
        let before = agent.working_dir().map(Path::to_path_buf);
        let interrupted =
            run_tool_batch(agent, &batch, conversation, repl, cancel, accounting).await?;
        if let Some(path) = agent.working_dir()
            && before.as_deref() != Some(path)
        {
            accounting.presence.cwd(path);
            run_checkpoint(
                repl,
                cancel,
                accounting
                    .store
                    .update_working_dir(accounting.session_key, path),
            )
            .await
            .map_err(io::Error::other)?;
            repl.set_git_branch(current_git_branch(Some(path)));
            repl.set_working_dir(path);
            repl.set_mention_provider(Arc::new(crate::mention::CwdMentionProvider::new(
                path.to_path_buf(),
            )));
        }
        if interrupted || cancel.is_cancelled() {
            let reason = if cancel.is_cancelled() {
                "Cancelled by user."
            } else {
                "Tool execution was interrupted."
            };
            answer_open_tool_calls(conversation, reason);
            return Ok(true);
        }
    }
    Ok(false)
}

/// Stream tool progress and checkpoint each result before rendering it.
async fn run_tool_batch(
    agent: &mut Agent,
    batch: &ToolBatch<'_>,
    conversation: &mut Conversation,
    repl: &mut Repl<'_>,
    cancel: &CancellationToken,
    accounting: &mut UsageAccounting<'_>,
) -> io::Result<bool> {
    let mut interrupted = false;
    let mut saved = Ok(());
    let store = accounting.store;
    let key = accounting.session_key;
    {
        let mut execution = agent.stream_tool_batch(batch, cancel);
        let interrupted = &mut interrupted;
        let saved = &mut saved;
        let stream = async_stream::stream! {
            while let Some(event) = execution.next().await {
                match event {
                    ToolBatchEvent::Event(event) => yield event,
                    ToolBatchEvent::Completed { tool, .. } => {
                        *interrupted |= tool.result.is_interrupt();
                        let events = record_tool(tool, conversation);
                        *saved = append_unsaved(store, key, conversation).await.map(drop);
                        if saved.is_err() {
                            return;
                        }
                        for event in events {
                            yield event;
                        }
                    }
                }
            }
        };
        let tapped = stream;
        tokio::pin!(tapped);
        let rendered = stream_accounted_events(repl, cancel, &mut tapped, accounting).await;
        if rendered.is_err() {
            cancel.cancel();
            while tapped.next().await.is_some() {}
        }
        rendered?;
    }
    saved.map_err(io::Error::other)?;
    save_accounted_usage(repl, cancel, accounting)
        .await
        .map_err(io::Error::other)?;
    Ok(interrupted)
}

// ---------------------------------------------------------------------------
// Banner
// ---------------------------------------------------------------------------

fn banner_lines(tool_count: usize, always_skills: &AlwaysOnSkills) -> Vec<Line<'static>> {
    let mut summary = format!("v{}", env!("CARGO_PKG_VERSION"));
    if tool_count > 0 {
        summary.push_str(&format!("   {tool_count} tools"));
    }
    summary.push_str("   /help for commands");
    let mut lines = vec![Line::from(Span::styled(summary, S_DIM))];
    if !always_skills.loaded.is_empty() || !always_skills.missing.is_empty() {
        lines.extend(always_skill_lines(always_skills));
    }
    // The first prompt brings its own blank line above it.
    lines
}

fn always_skill_lines(skills: &AlwaysOnSkills) -> Vec<Line<'static>> {
    let loaded = if skills.loaded.is_empty() {
        "none".into()
    } else {
        skills.loaded.join(", ")
    };
    let mut lines = vec![Line::from(Span::styled(
        format!("  Always-on skills: {loaded}"),
        S_AGENT,
    ))];
    if !skills.missing.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("  Missing always-on skills: {}", skills.missing.join(", ")),
            S_TOOL_FAIL,
        )));
    }
    lines
}

struct FlatSession<'a> {
    store: &'a SessionStore,
    summary: &'a SessionSummary,
}

fn flatten_sessions(
    store_sessions: &[(SessionStore, Vec<SessionSummary>)],
) -> Vec<FlatSession<'_>> {
    let mut flat = Vec::new();
    for (store, sessions) in store_sessions {
        for summary in sessions {
            flat.push(FlatSession { store, summary });
        }
    }
    flat.sort_by_key(|e| std::cmp::Reverse(e.summary.last_updated));
    flat
}

async fn choose_session(
    tui: &mut Tui,
    sessions: &mut Vec<FlatSession<'_>>,
    title: &str,
    current: Option<&str>,
    force_all: bool,
    cwd: Option<&Path>,
) -> Result<Option<usize>> {
    let mut picker = session_picker(sessions, title, current, force_all, cwd);
    while !sessions.is_empty() {
        match run_choice_action(tui, &mut picker)? {
            ChoicePickerAction::Select(choice) => return Ok(Some(choice.selected)),
            ChoicePickerAction::Cancel | ChoicePickerAction::Quit => break,
            ChoicePickerAction::Delete(index) => {
                let entry = &sessions[index];
                let key = entry.summary.chat_key.as_str();
                if current == Some(key) {
                    continue;
                }
                entry.store.delete_session(key).await?;
                sessions.remove(index);
                picker.remove(index);
            }
        }
    }
    Ok(None)
}

/// Session picker with This dir / All / Recent tabs. `current` marks the
/// active session. The picker opens on This dir when it has sessions, else
/// Recent; `force_all` opens it on All.
fn session_picker(
    flat: &[FlatSession<'_>],
    title: &str,
    current: Option<&str>,
    force_all: bool,
    cwd: Option<&Path>,
) -> ChoicePicker {
    let cwd = cwd.and_then(Path::to_str);
    let options: Vec<ChoiceOption> = flat
        .iter()
        .map(|e| {
            let mut opt = session_choice_option(e.summary);
            if current == Some(e.summary.chat_key.as_str()) {
                opt.label.push_str(" ◀");
            }
            opt
        })
        .collect();
    let previews: Vec<String> = flat
        .iter()
        .map(|e| session_preview(e.summary, true))
        .collect();
    let this_dir: Vec<usize> = flat
        .iter()
        .enumerate()
        .filter(|(_, e)| e.summary.working_dir.as_deref() == cwd)
        .map(|(i, _)| i)
        .collect();
    let all_indices: Vec<usize> = (0..flat.len()).collect();
    let recent: Vec<usize> = (0..flat.len()).take(20).collect();
    let default_tab = if force_all {
        1
    } else if this_dir.is_empty() {
        2
    } else {
        0
    };
    let mut picker = ChoicePicker::new(title.into(), options)
        .with_previews(previews)
        .with_tabs(vec![
            ("This dir".into(), this_dir),
            ("All".into(), all_indices),
            ("Recent".into(), recent),
        ])
        .searchable(true);
    for _ in 0..default_tab {
        picker.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
    }
    picker
}

/// Width the session title is padded to in the picker row so the trailing
/// `N msgs · age` column lines up across rows.
const SESSION_TITLE_COL: usize = 36;

/// Collapse a path's home-directory prefix to `~` for compact display.
fn shorten_dir(d: &str) -> String {
    let home = dirs::home_dir()
        .map(|h| h.to_string_lossy().to_string())
        .unwrap_or_default();
    d.strip_prefix(&home)
        .map(|rest| format!("~{rest}"))
        .unwrap_or_else(|| d.to_string())
}

/// One-line label for a session row: padded title followed by message count
/// and age. Richer metadata (model, dir, cost, message previews) lives in the
/// preview pane built by [`session_preview`].
fn session_choice_option(s: &SessionSummary) -> ChoiceOption {
    let age = format_session_age(s.last_updated);
    let full_title = session_display_name(s);
    let title: String = full_title.chars().take(SESSION_TITLE_COL).collect();
    let pad = SESSION_TITLE_COL.saturating_sub(title.chars().count());
    ChoiceOption {
        label: format!(
            "{title}{:pad$}  {} msgs · {age}",
            "",
            s.entry_count,
            pad = pad
        ),
        accepts_input: false,
    }
}

/// Multi-line preview shown for the highlighted session: model, working dir
/// (when `show_dir`), cost/token usage, and the first + last messages.
fn session_preview(s: &SessionSummary, show_dir: bool) -> String {
    let mut lines: Vec<String> = Vec::new();

    if let Some(model) = s.model.as_deref() {
        lines.push(format!("model: {model}"));
    }
    if show_dir && let Some(dir) = s.working_dir.as_deref() {
        lines.push(format!("dir: {}", shorten_dir(dir)));
    }

    // Cost + token usage on one line when available.
    let mut usage = Vec::new();
    if let Some(cost) = summary_cost(s).filter(|c| !c.is_zero()) {
        usage.push(format!("${cost:.4}"));
    }
    if let Some(u) = summary_usage(s) {
        usage.push(format!("{} tokens", u.total_tokens));
    }
    if !usage.is_empty() {
        lines.push(usage.join(" · "));
    }

    let one_line = |t: &str| t.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some(first) = s.first_message.as_deref().filter(|t| !t.trim().is_empty()) {
        lines.push(format!("first: {}", one_line(first)));
    }
    if let Some(last) = s.last_message.as_deref().filter(|t| !t.trim().is_empty()) {
        // Avoid repeating the same text when first == last (single-message sessions).
        let first = s.first_message.as_deref().unwrap_or("");
        if last.trim() != first.trim() {
            lines.push(format!("last: {}", one_line(last)));
        }
    }

    lines.join("\n")
}

/// Human-readable name for a session row. Prefers the generated title; falls
/// back to a cleaned snippet of the first user message; finally a dated label.
/// Never returns the raw chat key.
fn session_display_name(s: &SessionSummary) -> String {
    const MAX_WORDS: usize = 6;
    const MAX_CHARS: usize = 40;

    if let Some(t) = s.title.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
        return t.to_string();
    }

    if let Some(first) = s.first_message.as_deref() {
        let collapsed = first.split_whitespace().collect::<Vec<_>>();
        if !collapsed.is_empty() {
            let snippet = collapsed
                .iter()
                .take(MAX_WORDS)
                .copied()
                .collect::<Vec<_>>()
                .join(" ");
            let snippet: String = snippet.chars().take(MAX_CHARS).collect();
            let snippet = snippet.trim_end_matches(['.', ',', '!', '?', ':', ';']);
            if !snippet.is_empty() {
                return snippet.to_string();
            }
        }
    }

    use chrono::TimeZone;
    let date = chrono::Local
        .timestamp_opt(s.last_updated, 0)
        .single()
        .map(|d| d.format("%b %-d").to_string())
        .unwrap_or_default();
    if date.is_empty() {
        "session".to_string()
    } else {
        format!("session · {date}")
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    fn poll_once<F: Future>(future: Pin<&mut F>) -> Poll<F::Output> {
        future.poll(&mut Context::from_waker(Waker::noop()))
    }

    struct StalledProvider;

    #[async_trait::async_trait]
    impl LlmProvider for StalledProvider {
        fn name(&self) -> &str {
            "stalled"
        }
        fn provider(&self) -> Provider {
            Provider::Ollama
        }
        async fn list_models(&self) -> Option<Vec<flashmind_types::ModelInfo>> {
            std::future::pending().await
        }
        fn complete(&self, _: CompletionRequest) -> flashmind_types::CompletionStream {
            Box::pin(futures_util::stream::pending())
        }
    }

    fn workspace_notes(conversation: &Conversation) -> Vec<&str> {
        conversation
            .entries()
            .iter()
            .filter(|entry| matches!(&entry.kind, EntryKind::Developer { tag, .. } if tag.as_deref() == Some("workspace")))
            .map(ConversationEntry::content)
            .collect()
    }

    #[test]
    fn project_instructions_are_sent_once_and_again_only_when_they_change() {
        let root = tempfile::tempdir().unwrap();
        let dir = |name: &str| {
            let dir = root.path().join(name);
            std::fs::create_dir(&dir).unwrap();
            std::fs::write(dir.join("AGENTS.md"), format!("Rules of {name}.")).unwrap();
            dir
        };
        let (first, second) = (dir("first"), dir("second"));
        let mut agent = Agent::builder(Arc::new(StalledProvider))
            .working_dir(first.clone())
            .build_sync();
        let instructions = crate::instructions::project_instructions(
            &first,
            crate::instructions::global_level(),
            crate::is_claude_model(&agent.llm().model),
        );
        let system = format!("Example prompt.{instructions}\n\n# Environment");
        let mut conversation = Conversation::with_system(&system);

        sync_workspace_context(&agent, &mut conversation);
        sync_workspace_context(&agent, &mut conversation);
        let notes = workspace_notes(&conversation);
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains(&first.display().to_string()));
        assert!(!notes[0].contains("Rules of first."));

        // A compaction drops the note. The system prompt still has the text.
        conversation.add(ConversationEntry::summary("Example summary."));
        sync_workspace_context(&agent, &mut conversation);
        let notes = workspace_notes(&conversation);
        assert_eq!(notes.len(), 2);
        assert!(!notes[1].contains("Rules of first."));

        agent.set_working_dir(second);
        sync_workspace_context(&agent, &mut conversation);
        let notes = workspace_notes(&conversation);
        assert_eq!(notes.len(), 3);
        assert!(notes[2].contains("Rules of second."));
        assert!(notes[2].contains("replace"));

        // `/system` and a persona replace the prompt that held the text.
        agent.set_working_dir(first);
        sync_workspace_context(&agent, &mut conversation);
        conversation.set_system("Custom prompt.");
        sync_workspace_context(&agent, &mut conversation);
        let notes = workspace_notes(&conversation);
        assert_eq!(notes.len(), 5);
        assert!(!notes[3].contains("Rules of first."));
        assert!(notes[4].contains("Rules of first."));
    }

    #[test]
    fn a_session_without_a_directory_switch_gets_no_workspace_note() {
        let root = tempfile::tempdir().unwrap();
        let start = root.path().join("start");
        let worktree = root.path().join("worktree");
        std::fs::create_dir_all(&start).unwrap();
        std::fs::create_dir_all(&worktree).unwrap();
        std::fs::write(worktree.join("AGENTS.md"), "Rules of the worktree.").unwrap();
        let mut agent = Agent::builder(Arc::new(StalledProvider))
            .working_dir(start.clone())
            .build_sync();
        let mut conversation = Conversation::with_system("Example prompt.");
        sync_changed_workspace(&agent, &mut conversation, &start);
        assert!(workspace_notes(&conversation).is_empty());

        agent.set_working_dir(worktree);
        sync_changed_workspace(&agent, &mut conversation, &start);
        sync_changed_workspace(&agent, &mut conversation, &start);
        let notes = workspace_notes(&conversation);
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("Rules of the worktree."));

        // Back at the start, the instructions of the worktree are withdrawn.
        agent.set_working_dir(start.clone());
        sync_changed_workspace(&agent, &mut conversation, &start);
        assert_eq!(workspace_notes(&conversation).len(), 2);
    }

    #[test]
    fn a_stopped_turn_warns_about_work_that_may_be_half_done() {
        let mut conversation = Conversation::new();
        mark_cancelled_turn(&mut conversation);
        let note = conversation.entries()[0].content();
        assert!(note.starts_with("The user interrupted the previous turn."));
        assert!(note.contains("partly run"), "{note}");
        assert!(note.contains("Background processes"), "{note}");
    }

    #[tokio::test]
    async fn manual_compaction_can_be_cancelled_while_the_provider_is_stalled() {
        let mut conversation = Conversation::with_system("system prompt");
        conversation.add(ConversationEntry::user("question"));
        conversation.add(ConversationEntry::assistant("answer"));
        let before = serde_json::to_value(&conversation).unwrap();
        let cancel = CancellationToken::new();
        let model = "ollama:example".parse().unwrap();
        {
            let stream =
                cancellable_compaction(&mut conversation, &StalledProvider, &model, &cancel);
            tokio::pin!(stream);
            assert!(poll_once(std::pin::pin!(stream.next())).is_pending());
            cancel.cancel();
            assert!(matches!(
                poll_once(std::pin::pin!(stream.next())),
                std::task::Poll::Ready(None)
            ));
        }
        assert_eq!(serde_json::to_value(&conversation).unwrap(), before);
    }

    #[tokio::test]
    async fn cancelling_a_model_switch_preserves_the_active_model() {
        let provider: Arc<dyn LlmProvider> = Arc::new(StalledProvider);
        let mut agent = Agent::builder(provider.clone()).build_sync();
        agent.llm_mut().model = "ollama:original".parse().unwrap();
        let model = agent.llm().model.clone();
        let config = Config::default();
        {
            let switch = apply_model(&mut agent, "ollama:replacement", &config);
            tokio::pin!(switch);
            assert!(poll_once(switch.as_mut()).is_pending());
        }
        assert_eq!(agent.llm().model, model);
        assert!(Arc::ptr_eq(agent.provider_arc(), &provider));
    }

    #[test]
    fn model_picker_includes_named_compatible_providers() {
        let config: Config = toml::from_str(
            r#"
            [openrouter.openai_compat.example]
            url = "https://provider.example/v1"
            api_key = "example-key"
        "#,
        )
        .unwrap();
        assert!(
            configured_providers(&config)
                .iter()
                .any(|(label, provider)| {
                    *label == "example" && *provider == Provider::Custom("example".into())
                })
        );
    }

    #[test]
    fn model_picker_includes_chatgpt_auth_without_an_api_key() {
        let config: Config =
            toml::from_str("[providers.openai.chat_auth]\nfile = '/path/to/auth.json'\n").unwrap();
        let providers = configured_providers(&config);
        assert_eq!(
            providers
                .iter()
                .filter(|(_, provider)| *provider == Provider::OpenAi)
                .count(),
            1
        );
        assert!(config.api_key_for(&Provider::OpenAi).is_none());
    }

    #[test]
    fn resume_uses_an_explicit_model_then_the_saved_model_then_the_default() {
        use clap::Parser;
        let config = Config {
            model: Some("ollama:default".into()),
            ..Default::default()
        };
        let mut session = sample_summary();
        session.model = Some("ollama:saved".into());
        let cli =
            crate::Cli::try_parse_from(["flsh", "resume", "--model", "ollama:selected"]).unwrap();
        assert_eq!(
            resume_model(&cli, &config, &session).unwrap().name(),
            "selected"
        );
        let cli = crate::Cli::try_parse_from(["flsh", "resume"]).unwrap();
        assert_eq!(
            resume_model(&cli, &config, &session).unwrap().name(),
            "saved"
        );
        session.model = None;
        assert_eq!(
            resume_model(&cli, &config, &session).unwrap().name(),
            "default"
        );
    }

    #[test]
    fn built_in_commands_come_before_skills_and_agents() {
        let names = |commands: Vec<CommandInfo>| -> Vec<String> {
            commands.into_iter().map(|command| command.name).collect()
        };
        let ordered = order_commands(
            vec![
                CommandInfo::new("/quit", "Exit"),
                CommandInfo::new("/clear", "Clear"),
            ],
            vec![
                CommandInfo::new("/review", "A skill"),
                CommandInfo::new("/clear", "A skill with a taken name"),
                CommandInfo::new("/agents-helper", "Custom agent"),
            ],
        );
        assert_eq!(
            names(ordered),
            ["/clear", "/quit", "/agents-helper", "/review"]
        );
    }

    #[test]
    fn banner_is_one_line_and_leaves_session_state_to_the_status_bar() {
        let text = |lines: Vec<Line<'static>>| -> Vec<String> {
            lines.iter().map(Line::to_string).collect()
        };
        let lines = text(banner_lines(15, &AlwaysOnSkills::default()));
        assert_eq!(lines.len(), 1, "{lines:#?}");
        assert!(lines[0].starts_with('v'));
        assert!(lines[0].contains("15 tools"));
        assert!(lines[0].contains("/help"));

        let skills = AlwaysOnSkills {
            loaded: vec!["terse".into()],
            ..Default::default()
        };
        let lines = text(banner_lines(15, &skills));
        assert_eq!(lines[1], "  Always-on skills: terse");
    }

    #[test]
    fn startup_distinguishes_loaded_and_missing_always_on_skills() {
        let skills = AlwaysOnSkills {
            loaded: vec!["terse".into()],
            missing: vec!["missing".into()],
            ..Default::default()
        };
        let lines = always_skill_lines(&skills);
        assert_eq!(lines[0].to_string(), "  Always-on skills: terse");
        assert_eq!(lines[1].to_string(), "  Missing always-on skills: missing");
        let lines = always_skill_lines(&AlwaysOnSkills::default());
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].to_string(), "  Always-on skills: none");
    }

    #[test]
    fn shell_note_keeps_the_command_and_marks_a_cut_tail() {
        let short = shell_note("ls", "exit status: 0", VecDeque::from(["a".to_string()]));
        assert!(short.contains("$ ls\na\n"));
        assert!(!short.contains("omitted"));

        let full = (0..SHELL_CONTEXT_LINES).map(|i| i.to_string()).collect();
        assert!(shell_note("seq", "exit status: 0", full).contains("earlier output omitted"));
    }

    use super::*;
    use flashmind_types::CompletionRequest;
    use rust_decimal::Decimal;

    #[test]
    fn requests_are_logged_under_the_model_that_made_them() {
        let parent: Model = "openrouter:example/parent".parse().unwrap();
        let child: Model = "openrouter:example/child".parse().unwrap();
        let usage = TokenUsage::default();
        assert_eq!(
            event_model(&AgentEvent::Usage(usage.clone()), &parent),
            &parent
        );
        let spawned = AgentEvent::SpawnedEvent {
            id: "worker".into(),
            task: "work".into(),
            model: Some(child.clone()),
            event: Box::new(AgentEvent::Usage(usage.clone())),
        };
        assert_eq!(event_model(&spawned, &parent), &child);
        let compaction = AgentEvent::CompactionUsage {
            model: child.clone(),
            usage,
        };
        assert_eq!(event_model(&compaction, &parent), &child);
    }

    #[tokio::test]
    async fn checkpoint_finishes_persistence_before_returning_after_cancellation() {
        let store = SessionStore::in_memory();
        let mut conversation = Conversation::new();
        conversation.track_saves();
        conversation.add(ConversationEntry::user("Example task"));
        let mut repl = Repl::new(Default::default());
        let cancel = CancellationToken::new();
        cancel.cancel();
        // A headless test may return a terminal error. The write must still finish.
        let _ = run_checkpoint(&mut repl, &cancel, async {
            tokio::task::yield_now().await;
            append_unsaved(&store, "example", &mut conversation).await
        })
        .await;
        let entries = store.load("example").await.unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].content, "Example task");
    }

    #[test]
    fn parent_and_subagent_usage_include_cache_discounts_in_session_cost() {
        let pricing = ModelPricing {
            prompt: Some(Decimal::new(2, 6)),
            completion: Some(Decimal::new(10, 6)),
            cache_read: Some(Decimal::new(2, 7)),
            cache_write: Some(Decimal::new(25, 7)),
            ..Default::default()
        };
        let usage = TokenUsage {
            prompt_tokens: 1000,
            completion_tokens: 20,
            total_tokens: 1020,
            cache_read_tokens: 800,
            cache_creation_tokens: 100,
            cache_creation_1h_tokens: 0,
            billed_usd: None,
            response_model: None,
            provider: None,
            reasoning_tokens: 0,
        };
        let events = [
            AgentEvent::Usage(usage.clone()),
            AgentEvent::SpawnedEvent {
                id: "worker".into(),
                task: "Example task".into(),
                model: None,
                event: Box::new(AgentEvent::Usage(usage)),
            },
            AgentEvent::Done("Done.".into()),
        ];
        let mut repl = Repl::new(Default::default());
        let mut total = SessionUsage {
            total_cost: Decimal::ONE,
            ..Default::default()
        };
        for event in events {
            if let Some(usage) = event_usage(&event) {
                accrue_cost(&mut repl, &mut total, &pricing, usage.clone());
            }
        }
        // Each request: 100 fresh + 800 cached + 100 written + 20 output.
        assert_eq!(total.total_cost, Decimal::new(100162, 5));
        assert_eq!(total.input_tokens, 2000);
        assert_eq!(total.cached_input_tokens, Some(1600));
        assert_eq!(total.output_tokens, 40);
    }

    #[test]
    fn overridden_models_do_not_use_the_parent_price_when_their_price_is_unknown() {
        let parent = "openrouter:example/parent".parse().unwrap();
        let parent_pricing = ModelPricing {
            prompt: Some(Decimal::ONE),
            completion: Some(Decimal::ONE),
            ..Default::default()
        };
        let catalog = crate::model_completion::ModelCompletion::default();
        let usage = TokenUsage {
            prompt_tokens: 10,
            completion_tokens: 2,
            ..Default::default()
        };
        let event = AgentEvent::SpawnedEvent {
            id: "worker".into(),
            task: "Example task".into(),
            model: Some("openrouter:example/worker".parse().unwrap()),
            event: Box::new(AgentEvent::Usage(usage.clone())),
        };
        let pricing = event_pricing(&event, &parent, &parent_pricing, &catalog);
        let mut total = SessionUsage::default();
        total.add(&usage, &pricing);
        assert!(total.cost_unknown);
        assert_eq!(total.input_tokens, 10);
        assert_eq!(
            event_pricing(
                &AgentEvent::Usage(usage),
                &parent,
                &parent_pricing,
                &catalog
            )
            .prompt,
            Some(Decimal::ONE)
        );
    }

    #[test]
    fn legacy_sessions_keep_cost_without_inventing_token_totals() {
        let mut summary = sample_summary();
        summary.total_cost = Some("0.1234".into());
        summary.last_usage = Some(
            serde_json::to_string(&TokenUsage {
                prompt_tokens: 100,
                completion_tokens: 10,
                ..Default::default()
            })
            .unwrap(),
        );
        let usage = summary_totals(&summary);
        assert!(usage.tokens_unknown);
        assert!(!usage.cost_unknown);
        assert_eq!(usage.total_cost, Decimal::new(1234, 4));
    }

    #[tokio::test]
    async fn session_cost_survives_metadata_updates_and_reopening() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("sessions");
        let store = crate::session::open_session_directory(path.clone())
            .await
            .unwrap();
        let key = "example-session";
        let mut conversation = Conversation::new();
        conversation.track_saves();
        conversation.add(ConversationEntry::user("Example question"));
        append_unsaved(&store, key, &mut conversation)
            .await
            .unwrap();

        let request = TokenUsage {
            prompt_tokens: 1000,
            completion_tokens: 20,
            ..Default::default()
        };
        let pricing = ModelPricing {
            prompt: Some(Decimal::new(123456789, 12)),
            completion: Some(Decimal::new(10, 6)),
            ..Default::default()
        };
        let mut repl = Repl::new(Default::default());
        repl.set_usage(request.prompt_tokens, request.completion_tokens);
        let mut usage = SessionUsage::default();
        accrue_cost(&mut repl, &mut usage, &pricing, request.clone());
        persist_cost_usage(&store, key, &usage, repl.last_usage())
            .await
            .unwrap();
        store
            .save_meta(key, Some("Example"), Some("openai:example"), None)
            .await
            .unwrap();
        drop(store);

        let store = crate::session::open_session_directory(path.clone())
            .await
            .unwrap();
        let sessions = store.list_sessions().await.unwrap();
        let summary = &sessions[0];
        assert_eq!(summary_totals(summary), usage);
        assert_eq!(summary_cost(summary), Some(usage.total_cost));
        assert_eq!(summary_usage(summary).unwrap().prompt_tokens, 1000);

        let mut resumed = summary_totals(summary);
        accrue_cost(&mut repl, &mut resumed, &pricing, request);
        persist_cost_usage(&store, key, &resumed, repl.last_usage())
            .await
            .unwrap();
        store
            .save_meta(key, Some("Renamed"), Some("openai:other-example"), None)
            .await
            .unwrap();
        drop(store);

        let store = crate::session::open_session_directory(path).await.unwrap();
        let sessions = store.list_sessions().await.unwrap();
        assert_eq!(summary_totals(&sessions[0]), resumed);
        assert_eq!(resumed.total_cost, usage.total_cost * Decimal::from(2));
    }

    #[test]
    fn cancelled_tools_do_not_duplicate_completed_results() {
        let calls: Vec<_> = ["first", "second", "third"]
            .into_iter()
            .map(|id| flashmind_types::ToolCall {
                id: id.into(),
                name: "read".into(),
                arguments: serde_json::json!({}),
            })
            .collect();
        let mut conversation = Conversation::new();
        conversation.track_saves();
        conversation.add(ConversationEntry::assistant_with_tool_calls(
            "", calls, None,
        ));
        conversation.add(ConversationEntry::tool("first", "completed"));
        answer_open_tool_calls(&mut conversation, "Cancelled by user.");
        let entries = conversation.entries();
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[1].content(), "completed");
        assert!(
            entries[2..]
                .iter()
                .all(|entry| entry.content() == "Cancelled by user.")
        );
    }

    fn sample_summary() -> SessionSummary {
        SessionSummary {
            chat_key: "session_abcdef0123456789".into(),
            entry_count: 4,
            last_updated: 1_700_000_000,
            title: None,
            model: None,
            first_message: None,
            last_message: None,
            working_dir: None,
            total_cost: None,
            last_usage: None,
            total_usage: None,
        }
    }

    #[test]
    fn restore_without_a_log_replays_the_latest_summary_and_subsequent_entries() {
        let mut conversation = Conversation::new();
        assert!(restore_conversation_entries(&conversation).is_empty());
        conversation.add(ConversationEntry::system("Example instructions."));
        conversation.add(ConversationEntry::user("Old question."));
        conversation.add(ConversationEntry::assistant("Old answer."));
        assert_eq!(restore_conversation_entries(&conversation).len(), 3);
        conversation.add(ConversationEntry::summary("Old summary."));
        conversation.add(ConversationEntry::summary("Latest summary."));
        conversation.add(ConversationEntry::user("Latest question."));
        conversation.add(ConversationEntry::tool("example", "Tool output."));
        conversation.add(ConversationEntry::assistant("First reply."));
        conversation.add(ConversationEntry::user("Follow-up question."));
        conversation.add(ConversationEntry::assistant("Latest reply."));
        let contents: Vec<_> = restore_conversation_entries(&conversation)
            .iter()
            .map(ConversationEntry::content)
            .collect();
        assert_eq!(
            contents,
            [
                "Latest summary.",
                "Latest question.",
                "Tool output.",
                "First reply.",
                "Follow-up question.",
                "Latest reply."
            ]
        );
    }

    #[test]
    fn display_name_prefers_title() {
        let mut s = sample_summary();
        s.title = Some("Fix the parser bug".into());
        assert_eq!(session_display_name(&s), "Fix the parser bug");
    }

    #[test]
    fn display_name_derives_from_first_message() {
        let mut s = sample_summary();
        s.title = None;
        s.first_message = Some("  how do   I add a new tab\nto the picker widget please  ".into());
        // collapsed, first 6 words, trailing punctuation trimmed
        assert_eq!(session_display_name(&s), "how do I add a new");
    }

    #[test]
    fn display_name_caps_length() {
        let mut s = sample_summary();
        s.title = None;
        s.first_message =
            Some("supercalifragilistic expialidocious antidisestablishmentarian".into());
        let name = session_display_name(&s);
        assert!(name.chars().count() <= 40, "got {name:?}");
    }

    #[test]
    fn display_name_falls_back_to_dated_label() {
        let mut s = sample_summary();
        s.title = None;
        s.first_message = None;
        let name = session_display_name(&s);
        assert!(name.starts_with("session"), "got {name:?}");
        assert!(
            !name.contains(&s.chat_key),
            "must not leak chat_key: {name:?}"
        );
    }
    #[tokio::test]
    async fn a_new_turn_saves_its_directory_before_streaming() {
        struct CheckedProvider {
            file: PathBuf,
            cwd: PathBuf,
            requested: Arc<tokio::sync::Notify>,
        }

        #[async_trait::async_trait]
        impl LlmProvider for CheckedProvider {
            fn name(&self) -> &str {
                "checked"
            }
            fn provider(&self) -> Provider {
                Provider::Ollama
            }
            fn complete(&self, _: CompletionRequest) -> flashmind_types::CompletionStream {
                let text = std::fs::read_to_string(&self.file).unwrap();
                let header: serde_json::Value =
                    serde_json::from_str(text.lines().next().unwrap()).unwrap();
                assert_eq!(
                    header["metadata"]["working_dir"],
                    self.cwd.to_str().unwrap()
                );
                self.requested.notify_one();
                Box::pin(futures_util::stream::pending())
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("sessions");
        let store = crate::session::open_session_directory(path.clone())
            .await
            .unwrap();
        let key = "example-session";
        let presence = crate::presence::Presence::with_locator(
            key,
            directory.path(),
            Some(directory.path().join("absent-presence.json")),
        );
        let presence_updates = presence.updates();
        use sha2::{Digest, Sha256};
        let name: String = Sha256::digest(key)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        let file = path.join(format!("{name}.jsonl"));
        let requested = Arc::new(tokio::sync::Notify::new());
        let mut agent = Agent::builder(Arc::new(CheckedProvider {
            file: file.clone(),
            cwd: directory.path().to_path_buf(),
            requested: requested.clone(),
        }))
        .working_dir(directory.path().to_path_buf())
        .build_sync();
        let mut conversation = Conversation::new();
        conversation.track_saves();
        conversation.add(ConversationEntry::user("Example task"));
        let mut repl = Repl::new(Default::default());
        let mut total = SessionUsage::default();
        let active = ModelChoice {
            pricing: ModelPricing::default(),
            model: agent.llm().model.clone(),
            context_window: None,
        };
        let catalog = crate::model_completion::ModelCompletion::default();
        let mut notifications =
            Notifications::new(Arc::new(flashmind_core::subagent::AgentManager::new(1, 1)));
        let mut ask = ask::AskUser {
            questions: None,
            tui: Tui::default(),
        };
        let turn = run_turn_loop(
            &mut agent,
            &mut conversation,
            &mut repl,
            UsageAccounting {
                total: &mut total,
                active: &active,
                catalog: &catalog,
                store: &store,
                session_key: key,
                presence: &presence_updates,
                ask: &mut ask,
            },
            &mut notifications,
        );
        tokio::pin!(turn);
        tokio::select! {
            // Without a terminal the renderer may fail before polling the model.
            result = &mut turn => assert!(result.is_err()),
            () = requested.notified() => {}
        }
        let text = std::fs::read_to_string(file).unwrap();
        let header: serde_json::Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(
            header["metadata"]["working_dir"],
            directory.path().to_str().unwrap()
        );
    }

    #[tokio::test]
    async fn a_manual_compaction_counts_in_the_session_total() {
        struct Summarizer;

        #[async_trait::async_trait]
        impl LlmProvider for Summarizer {
            fn name(&self) -> &str {
                "summarizer"
            }
            fn provider(&self) -> Provider {
                Provider::Ollama
            }
            fn complete(&self, _: CompletionRequest) -> flashmind_types::CompletionStream {
                use flashmind_types::{FinishReason, StreamEvent};
                Box::pin(futures_util::stream::iter([
                    Ok(StreamEvent::ContentDelta("Example summary.".into())),
                    Ok(StreamEvent::Usage(TokenUsage {
                        prompt_tokens: 200,
                        completion_tokens: 10,
                        total_tokens: 210,
                        ..Default::default()
                    })),
                    Ok(StreamEvent::Finished(FinishReason::Stop)),
                ]))
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let store = crate::session::open_session_directory(directory.path().join("sessions"))
            .await
            .unwrap();
        let presence = crate::presence::Presence::with_locator(
            "example-session",
            directory.path(),
            Some(directory.path().join("absent-presence.json")),
        );
        let agent = Agent::builder(Arc::new(Summarizer)).build_sync();
        let mut conversation = Conversation::with_system("Example prompt.");
        conversation.add(ConversationEntry::user("Example question"));
        conversation.add(ConversationEntry::assistant("Example answer"));
        let mut total = SessionUsage::default();
        let active = ModelChoice {
            pricing: ModelPricing::default(),
            model: agent.llm().model.clone(),
            context_window: None,
        };
        let accounting = UsageAccounting {
            total: &mut total,
            active: &active,
            catalog: &crate::model_completion::ModelCompletion::default(),
            store: &store,
            session_key: "example-session",
            presence: &presence.updates(),
            ask: &mut ask::AskUser {
                questions: None,
                tui: Tui::default(),
            },
        };
        let mut repl = Repl::new(Default::default());
        let compacted =
            compact_conversation(&agent, &mut conversation, &mut repl, accounting).await;
        if compacted.is_err() {
            // Without a terminal the renderer fails before it polls the model.
            return;
        }
        assert_eq!((total.input_tokens, total.output_tokens), (200, 10));
        let header = store.header("example-session").await.unwrap().unwrap();
        assert_eq!(header.total_usage.unwrap().input_tokens, 200);
    }

    #[test]
    fn pasted_images_are_saved_for_the_attach_tool_or_reported() {
        let image = |data: &str| PastedImage {
            media_type: "image/png".into(),
            data: data.into(),
        };
        let dir = tempfile::tempdir().unwrap();
        let images = [image("aGk="), image("eW8=")];
        let saved = save_pasted_images(&images, dir.path()).unwrap();
        assert_eq!(std::fs::read(&saved[0]).unwrap(), b"hi");
        assert_eq!(std::fs::read(&saved[1]).unwrap(), b"yo");
        let prompt = with_saved_images("Look.", &saved);
        for path in &saved {
            assert!(prompt.contains(path.to_str().unwrap()), "{prompt}");
        }

        assert!(save_pasted_images(&images, &dir.path().join("missing")).is_err());
        assert!(save_pasted_images(&[image("?")], dir.path()).is_err());
        let prompt = with_saved_images("Look.", &[]);
        assert!(prompt.contains("could not be saved"), "{prompt}");
    }

    #[test]
    fn an_undone_prompt_returns_with_its_images() {
        let image = PastedImage {
            media_type: "image/png".into(),
            data: "aW1hZ2U=".into(),
        };
        let mut conversation = Conversation::with_system("instructions");
        conversation.add(user_entry("Look.\n[image #1]", vec![image]));
        conversation.add(ConversationEntry::assistant("A reply."));
        let (text, images) = undo_prompt(&mut conversation).unwrap();
        assert_eq!(conversation.entries().len(), 1);
        assert_eq!(text, "Look.\n[image #1]");
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].data, "aW1hZ2U=");
        assert!(undo_prompt(&mut conversation).is_none());
    }

    #[test]
    fn undo_takes_back_what_came_with_the_prompt() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.txt"), "needle").unwrap();
        let files = crate::mention::extract_mentions("@a.txt");
        let files = crate::mention::build_context_block(dir.path(), &files).unwrap();
        let found = crate::mention::build_search_context_block(dir.path(), &["needle".into()]);
        let mut conversation = Conversation::with_system("instructions");
        conversation.add(ConversationEntry::system_message("A shell note."));
        for (args, typed) in [
            ("fix @a.txt #needle", "/tidy fix @a.txt #needle"),
            ("", "/tidy"),
        ] {
            conversation.add(skill_message("tidy", "Read the code."));
            conversation.add(ConversationEntry::system_message(files.clone()));
            conversation.add(ConversationEntry::system_message(found.clone().unwrap()));
            conversation.add(ConversationEntry::user(skill_prompt("tidy", args)));
            conversation.add(ConversationEntry::assistant("A reply."));
            // A retry sends the prompt again, so it keeps what came with it.
            let mut retried = conversation.clone();
            assert!(undo_conversation(&mut retried));
            assert_eq!(retried.entries().len(), 5);

            assert_eq!(undo_prompt(&mut conversation).unwrap().0, typed);
            assert_eq!(conversation.entries().len(), 2);
        }
    }

    #[test]
    fn conversation_undo_handles_partial_turns_and_compaction() {
        let mut conversation = Conversation::with_system("instructions");
        conversation.add(ConversationEntry::user("before compaction"));
        conversation.add(ConversationEntry::assistant("old reply"));
        conversation.add(ConversationEntry::summary("earlier conversation"));
        assert!(!undo_conversation(&mut conversation));
        conversation.add(ConversationEntry::user("unfinished"));
        conversation.mark_turn_start();
        conversation.add(ConversationEntry::assistant("partial reply"));
        assert!(undo_conversation(&mut conversation));
        assert_eq!(conversation.entries().len(), 4);
        assert_eq!(conversation.entries()[1].content(), "before compaction");
        assert!(conversation.entries()[3].is_summary());
        assert!(conversation.last_turn().is_empty());
        assert!(!undo_conversation(&mut conversation));
    }

    #[test]
    fn conversation_undo_works_after_resume() {
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("example.txt");
        std::fs::write(&file, "keep edits").unwrap();
        let mut conversation = Conversation::with_system("instructions");
        conversation.add(ConversationEntry::user("first"));
        conversation.add(ConversationEntry::assistant("one"));
        conversation.add(ConversationEntry::user("second"));
        conversation.add(ConversationEntry::tool("call", "output"));
        conversation.add(ConversationEntry::assistant("two"));
        let saved = serde_json::to_vec(&conversation).unwrap();
        let mut conversation: Conversation = serde_json::from_slice(&saved).unwrap();

        assert!(undo_conversation(&mut conversation));
        assert_eq!(conversation.entries().len(), 3);
        assert_eq!(conversation.last_assistant_content(), Some("one"));
        assert_eq!(std::fs::read_to_string(file).unwrap(), "keep edits");

        assert!(undo_conversation(&mut conversation));
        assert_eq!(conversation.entries().len(), 1);
        assert_eq!(conversation.entries()[0].content(), "instructions");
        assert!(!undo_conversation(&mut conversation));
    }

    #[test]
    fn a_skill_entry_is_shown_after_the_message_it_ran_with() {
        let entries = [
            ConversationEntry::system_message("<skill name=\"example\">\nRead the code.\n</skill>"),
            ConversationEntry::user("Run the /example skill."),
            ConversationEntry::assistant("Done."),
        ];
        let events = conversation_display_events(&entries);
        assert!(matches!(
            &events[..],
            [
                HistoryEvent::User(_),
                HistoryEvent::Skill { name, body },
                ..
            ] if name == "example" && body == "Read the code."
        ));
    }
}
