//! The ACP agent: answers the client's requests, and runs each session's
//! prompts one at a time in a task of its own.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::schema::Meta;
use agent_client_protocol::v1::schema::{
    AgentCapabilities, AvailableCommand, AvailableCommandInput, AvailableCommandsUpdate,
    CancelNotification, ConfigOptionUpdate, ContentBlock, ContentChunk, Error as SchemaError,
    Implementation, InitializeRequest, InitializeResponse, LoadSessionRequest, LoadSessionResponse,
    McpServer, NewSessionRequest, NewSessionResponse, PromptCapabilities, PromptRequest,
    PromptResponse, ResumeSessionRequest, ResumeSessionResponse, SessionCapabilities,
    SessionConfigOption, SessionConfigOptionValue, SessionId, SessionInfoUpdate,
    SessionNotification, SessionResumeCapabilities, SessionUpdate, SetSessionConfigOptionRequest,
    SetSessionConfigOptionResponse, StopReason, TextContent, UnstructuredCommandInput, UsageUpdate,
};
use agent_client_protocol::v1::{ConnectionTo, Responder};
use agent_client_protocol::{
    Agent, Client, ConnectTo, Error, on_receive_notification, on_receive_request,
};
use flashmind_core::compaction::compact_manually;
use flashmind_core::subagent::Notifications;
use flashmind_core::{
    AgentRun, CancellationToken, Checkpoint, Conversation, ConversationEntry, EntryKind,
    RunBoundary, ToolBatchEvent,
};
use flashmind_memory::session::SessionStore;
use flashmind_skills::Skill;
use flashmind_tools::ToolSync;
use flashmind_tools::background::Jobs;
use flashmind_tools::mcp::session::{SessionMcp, SessionServerConfig};
use flashmind_types::{AgentEvent, AgentInput, ContentPart};
use futures_util::{Stream, StreamExt};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

use super::background::{
    self, BackgroundResponse, BackgroundTaskRequest, Foreground, StopRequest, StopResponse,
    TaskNotification, TaskState, TaskUpdate, Tasks,
};
use super::open::{Opened, Opener, Saved};
use super::settings::{Settings, parse_level};
use super::steering::{self, SteeringRequest, SteeringResponse};
use super::system::SystemInstructions;
use super::updates::{Held, Updates};
use super::usage::Meter;
use crate::interactive::{context_pct, current_git_branch, export_markdown, prompt_input};
use crate::presence::{Presence, Updates as PresenceUpdates};
use crate::session::{answer_open_tool_calls, record_tool};

/// The most prompts waiting behind a session's running turn.
const MAX_QUEUED: usize = 8;

/// The prompt that compacts the conversation instead of starting a turn.
const COMPACT: &str = "/compact";
/// The commands flsh answers itself, without the model.
const LOCAL: &[&str] = &[
    "/status",
    "/session",
    "/context",
    "/export",
    "/rename",
    "/name",
    "/autocompact",
    "/skills",
    "/tools",
    "/help",
];

/// A prompt waiting for its session's task.
struct Prompt {
    request: PromptRequest,
    owner: Owner,
    /// Cancelled by `session/cancel`, also while the prompt still waits.
    cancel: CancellationToken,
}

enum Owner {
    Prompt(Responder<PromptResponse>),
    /// Idle steering starts a turn owned by the session task. Its request
    /// answers at startup; completion and errors are sent as session updates.
    Steering(Option<Responder<SteeringResponse>>),
    /// A turn the session starts for finished subagent results. It has no
    /// request to answer, and errors are sent as session updates.
    Wake,
}

struct CancelTurnOnDrop(CancellationToken);

impl Drop for CancelTurnOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// What the handlers keep of an open session.
struct Handle {
    mcp: SessionMcp,
    mcp_servers: Vec<McpServer>,
    /// The model may start flsh subagents.
    subagents: bool,
    presence: Presence,
    settings: Arc<Settings>,
    /// Where the transcript is saved, read again to replay it.
    store: Option<SessionStore>,
    prompts: mpsc::Sender<Prompt>,
    /// The tokens of the prompts sent and not yet answered.
    pending: Arc<Mutex<VecDeque<CancellationToken>>>,
    tool_sync: Option<Arc<ToolSync>>,
    /// The session's background jobs, to stop one on request.
    jobs: Option<Jobs>,
    /// The running foreground commands that can move to the background.
    foreground: Foreground,
    steering: Arc<Mutex<steering::State>>,
    /// The session's title, once it has one.
    title: Arc<Mutex<Option<String>>>,
    /// What a prompt can start with.
    commands: Vec<AvailableCommand>,
    stop: CancellationToken,
    closed: oneshot::Receiver<()>,
}

/// The state the handlers share.
#[derive(Clone)]
pub(crate) struct Server {
    pub(super) presence_file: Option<PathBuf>,
    opener: Arc<dyn Opener>,
    sessions: Arc<Mutex<HashMap<SessionId, Handle>>>,
    /// The client declared the `asyncTasks` extension, so sessions report
    /// background commands to it.
    async_tasks: Arc<AtomicBool>,
}

impl Server {
    pub(crate) fn new(opener: impl Opener) -> Self {
        Self {
            presence_file: None,
            opener: Arc::new(opener),
            sessions: Arc::default(),
            async_tasks: Arc::default(),
        }
    }

    /// The agent side of the connection, ready to connect to a client.
    pub(crate) fn agent(&self) -> impl ConnectTo<Client> + 'static {
        let sessions = self.clone();
        let resumes = self.clone();
        let loads = self.clone();
        let configs = self.clone();
        let prompts = self.clone();
        let cancels = self.clone();
        let initializes = self.clone();
        let stops = self.clone();
        let backgrounds = self.clone();
        let steers = self.clone();
        Agent
            .v1()
            .name("flsh")
            .on_receive_request(
                async move |request: InitializeRequest, responder, _cx| {
                    tracing::info!(client = ?request.client_info, "ACP client connected");
                    let tasks = background::client_supports(&request.client_capabilities);
                    initializes.async_tasks.store(tasks, Ordering::Relaxed);
                    responder.respond(initialized(tasks))
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |request: NewSessionRequest, responder, cx| {
                    sessions.new_session(request, responder, cx)
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |request: ResumeSessionRequest, responder, cx| {
                    resumes.resume_session(request, responder, cx)
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |request: LoadSessionRequest, responder, cx| {
                    loads.load_session(request, responder, cx)
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |request: SetSessionConfigOptionRequest, responder, cx| {
                    configs.configure(request, responder, cx)
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |request: PromptRequest, responder, _cx| {
                    prompts.prompt(request, responder)
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |request: SteeringRequest, responder, cx| {
                    steers.steer(request, responder, &cx)
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |request: StopRequest, responder, _cx| {
                    responder.respond(stops.stop(&request)?)
                },
                on_receive_request!(),
            )
            .on_receive_request(
                async move |request: BackgroundTaskRequest, responder, _cx| {
                    responder.respond(backgrounds.background(&request))
                },
                on_receive_request!(),
            )
            .on_receive_notification(
                async move |cancel: CancelNotification, _cx| {
                    cancels.cancel(&cancel.session_id);
                    Ok(())
                },
                on_receive_notification!(),
            )
    }

    fn new_session(
        &self,
        request: NewSessionRequest,
        responder: Responder<NewSessionResponse>,
        cx: ConnectionTo<Client>,
    ) -> Result<(), Error> {
        let server = self.clone();
        let opening = cx.clone();
        cx.spawn(async move {
            match server
                .open(
                    &opening,
                    &request.cwd,
                    None,
                    &request.mcp_servers,
                    subagents(request.meta.as_ref()),
                )
                .await
            {
                Ok(id) => {
                    responder.respond(
                        NewSessionResponse::new(id.clone())
                            .config_options(server.config_options(&id).await?),
                    )?;
                    server.advertise(&opening, id)
                }
                Err(error) => responder.respond_with_error(error),
            }
        })
    }

    fn resume_session(
        &self,
        request: ResumeSessionRequest,
        responder: Responder<ResumeSessionResponse>,
        cx: ConnectionTo<Client>,
    ) -> Result<(), Error> {
        let server = self.clone();
        let opening = cx.clone();
        cx.spawn(async move {
            match server
                .open(
                    &opening,
                    &request.cwd,
                    Some(request.session_id.0.as_ref()),
                    &request.mcp_servers,
                    subagents(request.meta.as_ref()),
                )
                .await
            {
                Ok(id) => {
                    responder.respond(
                        ResumeSessionResponse::new()
                            .config_options(server.config_options(&id).await?),
                    )?;
                    server.advertise(&opening, id)
                }
                Err(error) => responder.respond_with_error(error),
            }
        })
    }

    fn load_session(
        &self,
        request: LoadSessionRequest,
        responder: Responder<LoadSessionResponse>,
        cx: ConnectionTo<Client>,
    ) -> Result<(), Error> {
        let server = self.clone();
        let opening = cx.clone();
        cx.spawn(async move {
            let loaded = async {
                let id = server
                    .open(
                        &opening,
                        &request.cwd,
                        Some(request.session_id.0.as_ref()),
                        &request.mcp_servers,
                        subagents(request.meta.as_ref()),
                    )
                    .await?;
                let store = {
                    let sessions = server.lock();
                    let handle = sessions
                        .get(&id)
                        .ok_or_else(|| Error::from(SchemaError::session_not_found(id.clone())))?;
                    handle.store.clone()
                };
                if let Some(store) = store {
                    super::history::replay(&opening, &id, &store).await?;
                }
                let options = server.config_options(&id).await?;
                Ok::<_, Error>((id, options))
            }
            .await;
            match loaded {
                Ok((id, options)) => {
                    responder.respond(LoadSessionResponse::new().config_options(options))?;
                    server.advertise(&opening, id)
                }
                Err(error) => responder.respond_with_error(error),
            }
        })
    }

    fn configure(
        &self,
        request: SetSessionConfigOptionRequest,
        responder: Responder<SetSessionConfigOptionResponse>,
        cx: ConnectionTo<Client>,
    ) -> Result<(), Error> {
        let server = self.clone();
        cx.spawn(async move {
            match server.set_config(&request).await {
                Ok(options) => responder.respond(SetSessionConfigOptionResponse::new(options)),
                Err(error) => responder.respond_with_error(error),
            }
        })
    }

    /// Opens a session working in `cwd`, or the saved session `resume`,
    /// and starts its task. A session open already is used as it is.
    async fn open(
        &self,
        cx: &ConnectionTo<Client>,
        cwd: &Path,
        resume: Option<&str>,
        mcp_servers: &[McpServer],
        subagents: bool,
    ) -> Result<SessionId, Error> {
        if !cwd.is_absolute() {
            return Err(Error::invalid_params().data(format!(
                "the session directory must be absolute: {}",
                cwd.display()
            )));
        }
        let servers = stdio_servers(mcp_servers)?;
        if let Some(key) = resume
            && let Some(handle) = self.lock().get(&SessionId::new(key))
        {
            if handle.mcp_servers != mcp_servers {
                return Err(
                    Error::invalid_params().data("cannot change MCP servers of an active session")
                );
            }
            if handle.subagents != subagents {
                return Err(
                    Error::invalid_params().data("cannot change subagents of an active session")
                );
            }
            return Ok(SessionId::new(key));
        }
        let mut opened = self
            .opener
            .open(cwd, resume, subagents)
            .await
            .map_err(|error| failed("could not open the session", &error))?;
        let mcp = SessionMcp::connect(&servers, cwd, None, opened.agent.tools_mut())
            .await
            .map_err(|error| failed("could not connect session MCP servers", &error))?;
        if let Some(sync) = &opened.tool_sync {
            sync.sync(opened.agent.tools_mut()).await;
        }
        let working_dir = match resume {
            Some(_) => super::resume::restore(&mut opened, cwd)
                .await
                .map_err(|error| failed("could not restore the session directory", &error))?,
            None => cwd.to_path_buf(),
        };
        if let Some(saved) = &opened.saved {
            saved
                .store
                .update_working_dir(&opened.key, &working_dir)
                .await
                .map_err(|error| failed("could not save the session directory", &error))?;
        }
        let id = SessionId::new(opened.key.as_str());
        let (prompts, queue) = mpsc::channel(MAX_QUEUED);
        let pending = Arc::new(Mutex::new(VecDeque::new()));
        let foreground = Foreground::default();
        let steering = Arc::new(Mutex::new(steering::State::default()));
        let jobs = opened.jobs.clone();
        let events = jobs
            .as_ref()
            .filter(|_| self.async_tasks.load(Ordering::Relaxed))
            .map(Jobs::subscribe);
        let settings = Arc::new(Settings::new(&opened, self.opener.clone()).await);
        settings.set(opened.agent.llm().reasoning).await?;
        settings
            .save_model()
            .await
            .map_err(|error| failed("could not save the model", &error))?;
        let store = opened.saved.as_ref().map(|saved| saved.store.clone());
        let presence = Presence::with_locator(&opened.key, cwd, self.presence_file.clone());
        if let Some(saved) = &opened.title {
            presence.updates().title(&opened.key, saved);
        }
        let title = Arc::new(Mutex::new(opened.title.clone()));
        let commands = commands(&opened.skills);
        let stop = CancellationToken::new();
        let (closed, wait_for_close) = oneshot::channel();
        let task = Session {
            title: title.clone(),
            title_attempted: false,
            presence: presence.updates(),
            settings: settings.clone(),
            cx: cx.clone(),
            id: id.clone(),
            cwd: cwd.to_path_buf(),
            notifications: opened.subagents.clone().map(Notifications::new),
            pending: pending.clone(),
            tasks: Tasks::new(events),
            async_tasks: self.async_tasks.load(Ordering::Relaxed),
            foreground: foreground.clone(),
            steering: steering.clone(),
            opened,
            updates: Updates::default(),
            held: Held::default(),
            inbox: Inbox::new(queue),
            _closed: closed,
        };
        let stop_task = stop.clone();
        let tool_sync = task.opened.tool_sync.clone();
        cx.spawn(async move {
            tokio::select! {
                biased;
                () = stop_task.cancelled() => Ok(()),
                result = task.run() => result,
            }
        })?;
        self.lock().insert(
            id.clone(),
            Handle {
                mcp,
                mcp_servers: mcp_servers.to_vec(),
                subagents,
                presence,
                settings,
                store,
                prompts,
                pending,
                tool_sync,
                jobs,
                foreground,
                steering,
                title,
                commands,
                stop,
                closed: wait_for_close,
            },
        );
        tracing::info!(session = %id, cwd = %cwd.display(), "ACP session opened");
        Ok(id)
    }

    fn settings(&self, id: &SessionId) -> Result<Arc<Settings>, Error> {
        self.lock()
            .get(id)
            .map(|handle| handle.settings.clone())
            .ok_or_else(|| Error::from(SchemaError::session_not_found(id.clone())))
    }

    async fn config_options(&self, id: &SessionId) -> Result<Vec<SessionConfigOption>, Error> {
        Ok(self.settings(id)?.options().await)
    }

    async fn set_config(
        &self,
        request: &SetSessionConfigOptionRequest,
    ) -> Result<Vec<SessionConfigOption>, Error> {
        let SessionConfigOptionValue::ValueId { value } = &request.value else {
            return Err(Error::invalid_params().data("expected a selection"));
        };
        let settings = self.settings(&request.session_id)?;
        match request.config_id.0.as_ref() {
            "thought_level" => settings.set(parse_level(value.0.as_ref())?).await?,
            "model" => settings.select_model(value.0.as_ref()).await?,
            _ => return Err(Error::invalid_params().data("unknown configId")),
        }
        Ok(settings.options().await)
    }

    /// Hands `request` to its session's task, which answers it.
    fn prompt(
        &self,
        request: PromptRequest,
        responder: Responder<PromptResponse>,
    ) -> Result<(), Error> {
        let sessions = self.lock();
        let Some(handle) = sessions.get(&request.session_id) else {
            return responder.respond_with_error(Error::from(SchemaError::session_not_found(
                request.session_id,
            )));
        };
        let cancel = CancellationToken::new();
        let prompt = Prompt {
            request,
            owner: Owner::Prompt(responder),
            cancel: cancel.clone(),
        };
        Self::enqueue(handle, prompt)
    }

    fn steer(
        &self,
        request: SteeringRequest,
        responder: Responder<SteeringResponse>,
        cx: &ConnectionTo<Client>,
    ) -> Result<(), Error> {
        let prompt_required = request.prompt_required()?;
        let sessions = self.lock();
        let handle = sessions.get(&request.session_id).ok_or_else(|| {
            Error::from(SchemaError::session_not_found(request.session_id.clone()))
        })?;
        let bytes = request.validate(handle.settings.images())?;
        let cancellation = responder.cancellation();
        let (waiting, settled) = oneshot::channel();
        let pending = steering::Pending {
            prompt: request.prompt,
            responder,
            prompt_required,
            bytes,
            _waiting: waiting,
        };
        let Some(pending) = lock(&handle.steering).enqueue(pending)? else {
            let steering = handle.steering.clone();
            return cx.spawn(async move {
                tokio::select! {
                    () = cancellation.cancelled() => lock(&steering).give_back_cancelled(),
                    _ = settled => {}
                }
                Ok(())
            });
        };
        if prompt_required {
            return pending.responder.respond(SteeringResponse::idle());
        }
        Self::enqueue(
            handle,
            Prompt {
                request: PromptRequest::new(request.session_id, pending.prompt),
                owner: Owner::Steering(Some(pending.responder)),
                cancel: CancellationToken::new(),
            },
        )
    }

    fn enqueue(handle: &Handle, prompt: Prompt) -> Result<(), Error> {
        // Pushed first, so the task always finds it: the task takes tokens
        // from the front, in the order the prompts were queued.
        lock(&handle.pending).push_back(prompt.cancel.clone());
        let (prompt, error) = match handle.prompts.try_send(prompt) {
            Ok(()) => return Ok(()),
            Err(mpsc::error::TrySendError::Full(prompt)) => (
                prompt,
                Error::invalid_request()
                    .data(format!("{MAX_QUEUED} prompts already wait in this session")),
            ),
            Err(mpsc::error::TrySendError::Closed(prompt)) => (
                prompt,
                Error::internal_error().data("the session has ended"),
            ),
        };
        lock(&handle.pending).pop_back();
        match prompt.owner {
            Owner::Prompt(responder) => responder.respond_with_error(error),
            Owner::Steering(Some(responder)) => responder.respond_with_error(error),
            Owner::Steering(None) | Owner::Wake => Ok(()),
        }
    }

    /// Stops the running turn of `session` and every prompt waiting.
    fn cancel(&self, session: &SessionId) {
        let sessions = self.lock();
        let Some(handle) = sessions.get(session) else {
            tracing::debug!(%session, "cancel for an unknown session");
            return;
        };
        for token in lock(&handle.pending).iter() {
            token.cancel();
        }
    }

    /// Stops a background job without touching the session's turn.
    fn stop(&self, request: &StopRequest) -> Result<StopResponse, Error> {
        if request.async_task_id.trim().is_empty() {
            return Err(Error::invalid_params().data("asyncTaskId must not be empty"));
        }
        let sessions = self.lock();
        let stopped = sessions
            .get(&request.session_id)
            .and_then(|handle| handle.jobs.as_ref())
            .zip(background::job_id(&request.async_task_id))
            .is_some_and(|(jobs, id)| jobs.stop(id));
        Ok(StopResponse { stopped })
    }

    /// Moves running foreground commands to the background.
    fn background(&self, request: &BackgroundTaskRequest) -> BackgroundResponse {
        let sessions = self.lock();
        let backgrounded = sessions.get(&request.session_id).is_some_and(|handle| {
            background::background(&handle.foreground, request.tool_call_id.as_deref())
        });
        BackgroundResponse { backgrounded }
    }

    /// Closes what the sessions hold open, such as MCP servers.
    pub(crate) async fn shutdown(&self) {
        let handles: Vec<Handle> = self.lock().drain().map(|(_, handle)| handle).collect();
        for handle in &handles {
            handle.stop.cancel();
        }
        for mut handle in handles {
            let _ = handle.closed.await;
            handle.mcp.shutdown().await;
            handle.presence.shutdown().await;
            if let Some(sync) = handle.tool_sync {
                sync.shutdown().await;
            }
        }
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<SessionId, Handle>> {
        lock(&self.sessions)
    }

    /// Tells the client an opened session's title, if it has one, and its
    /// commands.
    fn advertise(&self, cx: &ConnectionTo<Client>, id: SessionId) -> Result<(), Error> {
        let (title, commands) = self
            .lock()
            .get(&id)
            .map(|handle| (lock(&handle.title).clone(), handle.commands.clone()))
            .unwrap_or_default();
        if let Some(title) = title {
            send_title(cx, id.clone(), title)?;
        }
        let update = SessionUpdate::AvailableCommandsUpdate(AvailableCommandsUpdate::new(commands));
        cx.send_notification(SessionNotification::new(id, update))
    }
}

/// Whether the session's model may start flsh subagents. A client turns
/// them off with `_meta: {"flsh": {"subagents": false}}`; any other value
/// keeps them.
fn subagents(meta: Option<&Meta>) -> bool {
    meta.and_then(|meta| meta.get("flsh"))
        .and_then(|flsh| flsh.get("subagents"))
        .and_then(Value::as_bool)
        .unwrap_or(true)
}

fn send_title(cx: &ConnectionTo<Client>, id: SessionId, title: String) -> Result<(), Error> {
    let update = SessionUpdate::SessionInfoUpdate(SessionInfoUpdate::new().title(title));
    cx.send_notification(SessionNotification::new(id, update))
}

fn stdio_servers(servers: &[McpServer]) -> Result<Vec<SessionServerConfig>, Error> {
    servers
        .iter()
        .map(|server| match server {
            McpServer::Stdio(server) => Ok(SessionServerConfig {
                name: server.name.clone(),
                command: Some(server.command.clone()),
                args: server.args.clone(),
                env: server
                    .env
                    .iter()
                    .map(|entry| (entry.name.clone(), entry.value.clone()))
                    .collect(),
                ..Default::default()
            }),
            _ => Err(Error::invalid_params().data("flsh supports only stdio MCP servers")),
        })
        .collect()
}

/// Locks `mutex`, also after a panic elsewhere: its data is a plain list
/// that no half-done change can leave inconsistent.
pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The answer to `initialize`: protocol 1, sessions that resume, and
/// prompts that carry images. flsh reads and writes files and runs commands
/// itself, so it asks the client for none of that.
fn initialized(async_tasks: bool) -> InitializeResponse {
    let sessions = SessionCapabilities::new().resume(SessionResumeCapabilities::new());
    let capabilities = AgentCapabilities::new()
        .load_session(true)
        .session_capabilities(sessions)
        .prompt_capabilities(PromptCapabilities::new().image(true));
    let response = InitializeResponse::new(ProtocolVersion::V1)
        .agent_capabilities(capabilities)
        .agent_info(Implementation::new("flsh", env!("CARGO_PKG_VERSION")));
    let mut meta = if async_tasks {
        background::agent_meta()
    } else {
        Default::default()
    };
    meta.insert(
        "steering".to_owned(),
        serde_json::json!({"supported": true, "cancel": true}),
    );
    response.meta(meta)
}

/// The commands a prompt can start with: the built-in ones, then each skill
/// whose name none of them takes.
fn commands(skills: &[Skill]) -> Vec<AvailableCommand> {
    let hinted = |name: &str, description: &str, hint: &str| {
        AvailableCommand::new(name, description).input(AvailableCommandInput::Unstructured(
            UnstructuredCommandInput::new(hint),
        ))
    };
    let mut commands = vec![
        AvailableCommand::new(
            COMPACT.trim_start_matches('/'),
            "Summarize the conversation so far to free up context",
        ),
        AvailableCommand::new(
            "thinking",
            "Set reasoning level: off, minimal, low, medium, high, xhigh or max",
        ),
        AvailableCommand::new(
            "system",
            "View the system prompt or append instructions: /system [text]",
        ),
        AvailableCommand::new("status", "Show model, thinking, context, cost and session"),
        AvailableCommand::new("session", "Show model, thinking, context, cost and session"),
        AvailableCommand::new("context", "Show what the context holds"),
        hinted("export", "Export the conversation to Markdown", "[path]"),
        hinted("rename", "Rename the session", "<title>"),
        hinted("name", "Rename the session", "<title>"),
        hinted(
            "autocompact",
            "Show or set when to compact automatically",
            "[on|off|<tokens>]",
        ),
        AvailableCommand::new("skills", "List installed skills"),
        AvailableCommand::new("tools", "List the session's tools"),
        AvailableCommand::new("help", "List the commands"),
    ];
    for skill in skills {
        if !commands
            .iter()
            .any(|command| command.name == skill.meta.name)
        {
            let description = skill.meta.description.clone().unwrap_or_default();
            commands.push(AvailableCommand::new(skill.meta.name.clone(), description));
        }
    }

    commands
}

/// `rows` as lines of a name and its value.
fn table(rows: &[(&str, String)]) -> String {
    rows.iter()
        .map(|(name, value)| format!("{name}: {value}"))
        .collect::<Vec<_>>()
        .join("\n")
}

pub(super) fn failed(what: &str, error: &anyhow::Error) -> Error {
    Error::internal_error().data(format!("{what}: {error:#}"))
}

/// One session's task: it owns the flsh session and runs its prompts.
struct Session {
    /// Shared with the handle, which tells clients that open the session.
    title: Arc<Mutex<Option<String>>>,
    /// The title was asked for once; a model that cannot title is not asked again.
    title_attempted: bool,
    presence: PresenceUpdates,
    settings: Arc<Settings>,
    cx: ConnectionTo<Client>,
    id: SessionId,
    cwd: PathBuf,
    opened: Opened,
    notifications: Option<Notifications>,
    pending: Arc<Mutex<VecDeque<CancellationToken>>>,
    tasks: Tasks,
    /// The client declared `asyncTasks`, so wake turns are reported as tasks.
    async_tasks: bool,
    foreground: Foreground,
    steering: Arc<Mutex<steering::State>>,
    /// The session's update state. Spawned agents report between turns, and
    /// their cards are sent once, so it outlives each turn.
    updates: Updates,
    held: Held,
    inbox: Inbox,
    /// Dropped after session state and its writer reservation.
    _closed: oneshot::Sender<()>,
}

impl Session {
    /// Sends the updates of a spawned agent's event between turns.
    fn publish_idle(&mut self, event: &AgentEvent) -> Result<(), Error> {
        let mut output = TurnUpdates {
            cx: &self.cx,
            id: &self.id,
            tasks: &mut self.tasks,
            foreground: &self.foreground,
            meter: &mut self.opened.meter,
            size: self.opened.agent.context_window(),
            updates: &mut self.updates,
            held: &mut self.held,
        };
        output.publish(event)
    }

    /// Sends the output held since the last event.
    fn release_idle(&mut self) -> Result<(), Error> {
        let mut output = TurnUpdates {
            cx: &self.cx,
            id: &self.id,
            tasks: &mut self.tasks,
            foreground: &self.foreground,
            meter: &mut self.opened.meter,
            size: self.opened.agent.context_window(),
            updates: &mut self.updates,
            held: &mut self.held,
        };
        output.release()
    }

    async fn run(mut self) -> Result<(), Error> {
        loop {
            // A job that ends between turns is reported as it ends.
            // A spawned agent's events are forwarded as they come, without
            // starting a turn.
            let due = self.held.due();
            let prompt = tokio::select! {
                biased;
                prompt = self.inbox.next() => prompt,
                Some(event) = self.tasks.next() => {
                    self.tasks.publish(&self.cx, &self.id, event)?;
                    continue;
                }
                Some(event) = self.opened.agent.next_background_event() => {
                    self.publish_idle(&event)?;
                    continue;
                }
                () = until(due) => {
                    self.release_idle()?;
                    continue;
                }
                () = finished(self.notifications.as_ref()) => {
                    self.wake().await?;
                    continue;
                }
            };
            let Some(mut prompt) = prompt else {
                break;
            };
            let text = prompt_text(&prompt.request.prompt);
            let mut words = text.split_whitespace();
            let command = words.next();
            let command_prompt = is_command(&text);
            let steering = matches!(prompt.owner, Owner::Steering(_));
            let answer = if prompt.cancel.is_cancelled() && (command_prompt || steering) {
                Ok(StopReason::Cancelled)
            } else if steering {
                self.turn(&prompt.request, &text, &prompt.cancel, &mut prompt.owner)
                    .await
            } else if command == Some("/system") {
                self.system(
                    text.trim()
                        .strip_prefix("/system")
                        .unwrap_or_default()
                        .trim(),
                )
                .await
            } else if command == Some("/thinking") {
                match words.next().map(parse_level).transpose() {
                    Ok(level) if words.next().is_none() => {
                        if let Some(level) = level {
                            self.settings.set(level).await?;
                            self.cx.send_notification(SessionNotification::new(
                                self.id.clone(),
                                SessionUpdate::ConfigOptionUpdate(ConfigOptionUpdate::new(
                                    self.settings.options().await,
                                )),
                            ))?;
                        }
                        Ok(StopReason::EndTurn)
                    }
                    _ => Err(Error::invalid_params()
                        .data("usage: /thinking [off|minimal|low|medium|high|xhigh|max]")),
                }
            } else if text.trim() == COMPACT {
                self.compact(&prompt.cancel).await
            } else if let Some(command) = command.filter(|command| LOCAL.contains(command)) {
                let args = text.trim()[command.len()..].trim();
                match self.local(command, args).await {
                    Ok(said) => self.say(said).map(|()| StopReason::EndTurn),
                    Err(error) => Err(error),
                }
            } else if let Some(skill) = skill(&self.opened.skills, &text) {
                let name = skill.meta.name.clone();
                let body = format!("<skill name=\"{name}\">\n{}\n</skill>", skill.body);
                self.opened
                    .conversation
                    .add(ConversationEntry::system_message(body));
                let args = text.trim()[name.len() + 1..].trim();
                let text = if args.is_empty() {
                    format!("Run the /{name} skill.")
                } else {
                    args.to_owned()
                };
                self.turn(&prompt.request, &text, &prompt.cancel, &mut prompt.owner)
                    .await
            } else {
                self.turn(&prompt.request, &text, &prompt.cancel, &mut prompt.owner)
                    .await
            };
            lock(&self.pending).pop_front();
            match prompt.owner {
                Owner::Prompt(responder) => match answer {
                    Ok(stop) => responder.respond(PromptResponse::new(stop))?,
                    Err(error) => responder.respond_with_error(error)?,
                },
                Owner::Steering(Some(responder)) => {
                    responder.respond_with_error(answer.err().unwrap_or_else(|| {
                        Error::invalid_request().data("the turn was cancelled before startup")
                    }))?
                }
                Owner::Steering(None) | Owner::Wake => self.report_failure(answer)?,
            }
        }
        Ok(())
    }

    /// Tells the client about a turn nobody awaits when it failed.
    fn report_failure(&self, answer: Result<StopReason, Error>) -> Result<(), Error> {
        if let Err(error) = answer {
            self.cx.send_notification(SessionNotification::new(
                self.id.clone(),
                SessionUpdate::AgentMessageChunk(ContentChunk::new(ContentBlock::Text(
                    TextContent::new(format!("Turn failed: {error}")),
                ))),
            ))?;
        }
        Ok(())
    }

    /// Runs a turn for subagent results that finished while the session was
    /// idle. The client sees it as a `turn` task, and `session/cancel` reaches it.
    async fn wake(&mut self) -> Result<(), Error> {
        if !self
            .notifications
            .as_ref()
            .is_some_and(Notifications::has_finished)
        {
            return Ok(());
        }
        let token = CancellationToken::new();
        lock(&self.pending).push_front(token.clone());
        let task = Uuid::new_v4().to_string();
        if self.async_tasks {
            self.cx.send_notification(TaskNotification {
                session_id: self.id.clone(),
                update: TaskUpdate::AsyncTaskSpawned {
                    async_task_id: task.clone(),
                    name: "Subagent results".to_owned(),
                    task_type: "turn".to_owned(),
                    description: String::new(),
                    show_in_transcript: false,
                    can_stop: false,
                    tool_call_id: None,
                },
            })?;
        }
        let request = PromptRequest::new(self.id.clone(), vec![]);
        let answer = self.turn(&request, "", &token, &mut Owner::Wake).await;
        lock(&self.pending).pop_front();
        // The prompts that joined the turn end with it.
        let joined = std::mem::take(&mut self.inbox.joined);
        lock(&self.pending).drain(..std::mem::take(&mut self.inbox.taken));
        self.inbox.fresh = false;
        let awaited = !joined.is_empty();
        let mut answered = Ok(());
        for responder in joined {
            answered = answered.and(match &answer {
                Ok(stop) => responder.respond(PromptResponse::new(*stop)),
                Err(error) => responder.respond_with_error(error.clone()),
            });
        }
        answered?;
        if let Some(text) = self.inbox.first.take() {
            self.start_title(&text)?;
        }
        if self.async_tasks {
            let state = match &answer {
                Ok(StopReason::Cancelled) => TaskState::Stopped,
                Ok(_) => TaskState::Completed,
                Err(_) => TaskState::Failed,
            };
            self.cx.send_notification(TaskNotification {
                session_id: self.id.clone(),
                update: TaskUpdate::AsyncTaskStateUpdate {
                    async_task_id: task,
                    state,
                    summary: None,
                },
            })?;
        }
        if awaited {
            return Ok(());
        }
        self.report_failure(answer)
    }

    /// Answers a command flsh runs itself, without the model.
    async fn local(&mut self, command: &str, args: &str) -> Result<String, Error> {
        self.settings.apply(&mut self.opened).await;
        let agent = &mut self.opened.agent;
        Ok(match command {
            "/status" | "/session" => {
                let window = agent.context_window();
                let used = self
                    .opened
                    .meter
                    .last()
                    .map_or(0, |last| last.prompt_tokens);
                let mut rows = vec![
                    ("model", agent.llm().model.to_string()),
                    ("thinking", agent.llm().reasoning.to_string()),
                    (
                        "context",
                        format!("{used}/{window} ({}%)", context_pct(used, window)),
                    ),
                    ("cost", format!("${}", self.opened.meter.total().total_cost)),
                    ("session", self.opened.key.clone()),
                ];
                if let Some(branch) = current_git_branch(Some(&self.cwd)) {
                    rows.push(("branch", branch));
                }
                table(&rows)
            }
            "/context" => {
                let mut counts = [0usize; 5];
                for entry in self.opened.conversation.entries() {
                    counts[match &entry.kind {
                        EntryKind::SystemPrompt(_) => 0,
                        EntryKind::User { .. } => 1,
                        EntryKind::Assistant { .. } => 2,
                        EntryKind::Tool { .. } => 3,
                        EntryKind::Developer { .. } => 4,
                    }] += 1;
                }
                let names = ["system", "user", "assistant", "tool", "developer"];
                let mut rows = vec![("entries", counts.iter().sum::<usize>().to_string())];
                rows.extend(names.into_iter().zip(counts.map(|count| count.to_string())));
                table(&rows)
            }
            "/export" => {
                let path = if args.is_empty() {
                    let at = chrono::Utc::now().format("%Y%m%d-%H%M%S");
                    format!("flsh-export-{at}.md")
                } else {
                    args.to_owned()
                };
                self.save_transcript().await?;
                let markdown = match &self.opened.saved {
                    Some(saved) => {
                        crate::session::export_transcript(&saved.store, &self.opened.key)
                            .await
                            .map_err(|error| failed("could not read the transcript", &error))?
                    }
                    None => export_markdown(&self.opened.conversation),
                };
                tokio::fs::write(self.cwd.join(&path), markdown)
                    .await
                    .map_err(|error| {
                        Error::internal_error().data(format!("export failed: {error}"))
                    })?;
                format!("Exported to {path}")
            }
            "/rename" | "/name" => {
                if args.is_empty() {
                    return Err(Error::invalid_params().data(format!("usage: {command} <title>")));
                }
                if let Some(saved) = &self.opened.saved {
                    saved
                        .store
                        .update_title(&self.opened.key, args)
                        .await
                        .map_err(|error| failed("could not save the title", &error))?;
                }
                self.title_attempted = true;
                *lock(&self.title) = Some(args.to_owned());
                self.presence.title(&self.opened.key, args);
                send_title(&self.cx, self.id.clone(), args.to_owned())?;
                format!("Renamed the session to {args}")
            }
            "/autocompact" => {
                match args {
                    "" => {}
                    "on" => agent.set_auto_compact(true),
                    "off" => agent.set_auto_compact(false),
                    tokens => {
                        let tokens = tokens.parse().map_err(|_| {
                            Error::invalid_params().data("usage: /autocompact [on|off|<tokens>]")
                        })?;
                        agent.set_auto_compact(true);
                        agent.set_compact_at_tokens(Some(tokens));
                    }
                }
                if agent.auto_compact() {
                    format!(
                        "Auto-compact: at {} of {} tokens",
                        agent.compaction_trigger_tokens(),
                        agent.context_window()
                    )
                } else {
                    "Auto-compact: off".to_owned()
                }
            }
            "/skills" => {
                let skills = &self.opened.skills;
                if skills.is_empty() {
                    "No skills installed.".to_owned()
                } else {
                    skills
                        .iter()
                        .map(|skill| {
                            let description = skill.meta.description.as_deref().unwrap_or_default();
                            format!("- /{}: {description}", skill.meta.name)
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                }
            }
            "/tools" => {
                let names = agent.tools().list();
                let mut said = format!("{} tools:", names.len());
                for name in names {
                    said.push_str(&format!("\n- {name}"));
                }
                said
            }
            _ => commands(&self.opened.skills)
                .iter()
                .map(|command| format!("- /{}: {}", command.name, command.description))
                .collect::<Vec<_>>()
                .join("\n"),
        })
    }

    /// Answers the prompt with `said`, as the agent.
    fn say(&self, said: String) -> Result<(), Error> {
        self.cx.send_notification(SessionNotification::new(
            self.id.clone(),
            SessionUpdate::AgentMessageChunk(ContentChunk::new(ContentBlock::Text(
                TextContent::new(said),
            ))),
        ))
    }

    async fn system(&mut self, instructions: &str) -> Result<StopReason, Error> {
        let said = if instructions.is_empty() {
            SystemInstructions::current(&self.opened.conversation)
        } else {
            self.opened
                .system_instructions
                .append(&mut self.opened.conversation, instructions);
            self.save_transcript().await?;
            "Added system instructions."
        };
        self.cx.send_notification(SessionNotification::new(
            self.id.clone(),
            SessionUpdate::AgentMessageChunk(ContentChunk::new(ContentBlock::Text(
                TextContent::new(said),
            ))),
        ))?;
        Ok(StopReason::EndTurn)
    }

    /// Drives a single run through safe boundaries, keeping ownership of every
    /// model call, tool, steer, and usage update until this prompt completes.
    async fn turn(
        &mut self,
        request: &PromptRequest,
        text: &str,
        cancel: &CancellationToken,
        owner: &mut Owner,
    ) -> Result<StopReason, Error> {
        let cancel = cancel.child_token();
        let _cancel_guard = CancelTurnOnDrop(cancel.clone());
        let cancel = &cancel;
        self.settings.apply(&mut self.opened).await;
        let conversation = &mut self.opened.conversation;
        let steering = matches!(owner, Owner::Steering(_));
        let wake = matches!(owner, Owner::Wake);
        if let Some(notifications) = &mut self.notifications {
            notifications.deliver(conversation);
        }
        let entries_before = conversation.entries().len();
        let input = if wake {
            AgentInput::Resume
        } else if steering {
            conversation.add(steering::entry(&request.prompt));
            AgentInput::Resume
        } else {
            let mut input = prompt_input(&self.cwd, text.to_owned());
            if let AgentInput::User { parts, .. } = &mut input {
                *parts = prompt_images(&request.prompt);
            }
            input
        };
        let mut run = AgentRun::new(conversation, input, None);
        if let Err(error) = self.save_transcript().await {
            let conversation = &mut self.opened.conversation;
            conversation.truncate(entries_before);
            run.finish(conversation);
            return Err(error);
        }
        if !steering && !wake && !cancel.is_cancelled() {
            self.start_title(text)?;
        }
        let Opened {
            agent,
            conversation,
            subagents,
            tool_sync,
            meter,
            key,
            saved,
            system_instructions,
            skills,
            ..
        } = &mut self.opened;
        let checkpoint = Transcript {
            key,
            saved: saved.as_ref(),
            system_instructions,
        };
        let working_dir_before = agent.working_dir().map(Path::to_path_buf);
        if let Some(sync) = tool_sync
            && !cancel.is_cancelled()
        {
            sync.sync(agent.tools_mut()).await;
        }
        let cost_before = meter.total().clone();
        // Only a turn nobody asked for takes over queued prompts.
        let mut joining = wake.then(|| Joining {
            inbox: &mut self.inbox,
            cancel,
            skills,
            cwd: &self.cwd,
        });
        let turn = steering::Turn::begin(self.steering.clone(), cancel.clone());
        self.updates.begin_turn();
        let mut output = TurnUpdates {
            cx: &self.cx,
            id: &self.id,
            tasks: &mut self.tasks,
            foreground: &self.foreground,
            meter,
            size: agent.context_window(),
            updates: &mut self.updates,
            held: &mut self.held,
        };
        let result = async {
            if cancel.is_cancelled() {
                return Ok(StopReason::Cancelled);
            }
            if let Owner::Steering(responder) = owner
                && let Some(responder) = responder.take()
            {
                responder.respond(SteeringResponse::StartedNewTurn)?;
            }
            loop {
                let (boundary, streamed) = {
                    let mut step = run.advance(agent, conversation, cancel);
                    let streamed = output.stream(&mut step).await;
                    let boundary = step.take_result().unwrap_or_else(|| {
                        Err(anyhow::anyhow!("Agent step ended without a result"))
                    });
                    (boundary, streamed)
                };
                if matches!(boundary, Ok(RunBoundary::Checkpoint(_))) {
                    checkpoint.save(conversation).await?;
                }
                streamed?;
                if cancel.is_cancelled() {
                    return Ok(StopReason::Cancelled);
                }
                match boundary {
                    Ok(RunBoundary::BeforeModel) => {
                        if let Some(notifications) = &mut self.notifications
                            && notifications.deliver(conversation)
                        {
                            checkpoint.save(conversation).await?;
                        }
                        checkpoint
                            .deliver(&turn, joining.as_mut(), conversation, false)
                            .await?;
                        // An input that joined may follow a model pick.
                        if joining
                            .as_mut()
                            .is_some_and(|joining| std::mem::take(&mut joining.inbox.fresh))
                            && self
                                .settings
                                .apply_to(agent, output.meter, subagents.as_deref())
                                .await
                        {
                            output.size = agent.context_window();
                        }
                    }
                    Ok(RunBoundary::Checkpoint(Checkpoint::Recovery)) => {
                        // A model picked during the turn takes over the retry.
                        if self
                            .settings
                            .apply_to(agent, output.meter, subagents.as_deref())
                            .await
                        {
                            output.size = agent.context_window();
                            let model = &agent.llm().model;
                            output
                                .publish(&AgentEvent::Status(format!("Retrying with {model}.")))?;
                        }
                    }
                    Ok(RunBoundary::Checkpoint(_)) => {}
                    Ok(RunBoundary::Tools(calls)) => {
                        let mut interrupted = false;
                        for batch in agent.tool_batches(&calls) {
                            let mut execution = agent.stream_tool_batch(&batch, cancel);
                            while let Some(event) = output.next(&mut execution).await? {
                                match event {
                                    ToolBatchEvent::Event(event) => output.publish(&event)?,
                                    ToolBatchEvent::Completed { tool, .. } => {
                                        interrupted |= tool.result.is_interrupt();
                                        let events = record_tool(tool, conversation);
                                        checkpoint.save(conversation).await?;
                                        for event in events {
                                            output.publish(&event)?;
                                        }
                                    }
                                }
                            }
                            if interrupted || cancel.is_cancelled() {
                                break;
                            }
                        }
                        if cancel.is_cancelled() {
                            return Ok(StopReason::Cancelled);
                        }
                        if interrupted {
                            answer_open_tool_calls(conversation, "Tool execution was interrupted.");
                            return Ok(StopReason::EndTurn);
                        }
                    }
                    Ok(RunBoundary::Settling) => {
                        let delivered = self
                            .notifications
                            .as_mut()
                            .is_some_and(|notifications| notifications.deliver(conversation));
                        if delivered {
                            checkpoint.save(conversation).await?;
                        }
                        // Keep acceptance open when delegated results require another
                        // model request. Otherwise delivery and closure share a lock.
                        if checkpoint
                            .deliver(&turn, joining.as_mut(), conversation, !delivered)
                            .await?
                            || delivered
                        {
                            run.continue_turn();
                        }
                    }
                    Ok(RunBoundary::Done(_)) => return Ok(StopReason::EndTurn),
                    Err(error) => return Err(Error::internal_error().data(error.to_string())),
                }
            }
        }
        .await;
        // A turn that fails mid-batch still shows the tool output it held.
        let released = output.release();
        let result = result.and_then(|reason| released.map(|()| reason));
        run.finish(conversation);
        drop(turn);
        if let Some(cwd) = agent.working_dir() {
            self.presence.cwd(cwd);
        }
        lock(&self.foreground).clear();
        let result = if cancel.is_cancelled() {
            answer_open_tool_calls(conversation, "Cancelled by user.");
            conversation.add(ConversationEntry::system_message(
                "The user interrupted the previous turn.",
            ));
            result.map(|_| StopReason::Cancelled)
        } else {
            if result.is_err() {
                answer_open_tool_calls(conversation, "The turn ended before this tool completed.");
            }
            result
        };
        // A result that finished during a stopped or failed turn is recorded
        // now, so the next prompt sees it instead of an idle wake.
        if (cancel.is_cancelled() || result.is_err())
            && let Some(notifications) = &mut self.notifications
        {
            notifications.deliver(conversation);
        }
        checkpoint.save(conversation).await?;
        if let Some(saved) = saved
            && let Some(dir) = agent.working_dir()
            && working_dir_before.as_deref() != Some(dir)
        {
            // A worktree switch lasts across a resume.
            saved
                .store
                .update_working_dir(key, dir)
                .await
                .map_err(|error| failed("could not save the session directory", &error))?;
        }
        if let Some(saved) = saved {
            for request in meter.requests.drain(..) {
                saved.store.record_request(key, request);
            }
            saved
                .store
                .update_session_usage_by_model(key, meter.total(), meter.last(), &meter.unsaved)
                .await
                .map_err(|error| failed("could not save session usage", &error))?;
            meter.unsaved.clear();
        }
        if matches!(result, Ok(StopReason::EndTurn))
            && let Some(balance) = crate::credits::fetch(agent.provider()).await
        {
            let reported_tokens = meter.total().input_tokens > cost_before.input_tokens
                || meter.total().output_tokens > cost_before.output_tokens;
            let consumed =
                (reported_tokens && !cost_before.cost_unknown && !meter.total().cost_unknown)
                    .then(|| meter.total().total_cost.checked_sub(cost_before.total_cost))
                    .flatten();
            let (mut update, context_available) = match meter.update(agent.context_window()) {
                Some(SessionUpdate::UsageUpdate(update)) => (update, true),
                _ => (
                    UsageUpdate::new(0, u64::from(agent.context_window())),
                    false,
                ),
            };
            update.meta.get_or_insert_default().extend([
                (
                    "flsh/credits".to_owned(),
                    serde_json::json!({
                        "provider": agent.provider().name(), "balance": balance,
                        "consumed": consumed.map(|amount| amount.normalize().to_string()),
                    }),
                ),
                (
                    "flsh/contextUsageAvailable".to_owned(),
                    context_available.into(),
                ),
            ]);
            self.cx.send_notification(SessionNotification::new(
                self.id.clone(),
                SessionUpdate::UsageUpdate(update),
            ))?;
        }
        result
    }

    /// Writes the session's title from its first prompt while the turn runs.
    fn start_title(&mut self, prompt: &str) -> Result<(), Error> {
        if self.title_attempted || lock(&self.title).is_some() || prompt.trim().is_empty() {
            return Ok(());
        }
        let Some(titler) = self.opened.titles.titler(&self.opened.agent) else {
            return Ok(());
        };
        self.title_attempted = true;
        let prompt = prompt.to_owned();
        let key = self.opened.key.clone();
        let store = self.opened.saved.as_ref().map(|saved| saved.store.clone());
        let (presence, shared, cx, id) = (
            self.presence.clone(),
            self.title.clone(),
            self.cx.clone(),
            self.id.clone(),
        );
        self.cx.spawn(async move {
            let to = crate::session_title::Destination {
                key: &key,
                store: store.as_ref(),
                presence: &presence,
            };
            if let Some(title) = crate::session_title::write(&titler, &prompt, to).await {
                *lock(&shared) = Some(title.clone());
                send_title(&cx, id, title)?;
            }
            Ok(())
        })
    }

    /// Summarizes the conversation in place of a turn, for `/compact`.
    async fn compact(&mut self, cancel: &CancellationToken) -> Result<StopReason, Error> {
        self.settings.apply(&mut self.opened).await;
        let result = self.compact_stream(cancel).await;
        self.save_transcript().await?;
        result
    }

    async fn compact_stream(&mut self, cancel: &CancellationToken) -> Result<StopReason, Error> {
        let Opened {
            agent,
            conversation,
            ..
        } = &mut self.opened;
        let model = agent.llm().model.clone();
        conversation.set_compaction_context(agent.llm(), agent.tools().definitions());
        let stream =
            compact_manually(conversation, agent.provider(), &model).take_until(cancel.cancelled());
        futures_util::pin_mut!(stream);
        while let Some(event) = stream.next().await {
            let said = match event {
                AgentEvent::Compacted(_) => "Compacted the conversation.".to_owned(),
                AgentEvent::Status(status) => status,
                AgentEvent::Error(error) => return Err(Error::internal_error().data(error)),
                _ => continue,
            };
            let chunk = ContentChunk::new(ContentBlock::Text(TextContent::new(said)));
            self.cx.send_notification(SessionNotification::new(
                self.id.clone(),
                SessionUpdate::AgentMessageChunk(chunk),
            ))?;
        }
        if cancel.is_cancelled() {
            return Ok(StopReason::Cancelled);
        }
        Ok(StopReason::EndTurn)
    }

    async fn save_transcript(&mut self) -> Result<(), Error> {
        let Opened {
            conversation,
            key,
            saved,
            system_instructions,
            ..
        } = &mut self.opened;
        Transcript {
            key,
            saved: saved.as_ref(),
            system_instructions,
        }
        .save(conversation)
        .await
    }
}

struct Transcript<'a> {
    key: &'a str,
    saved: Option<&'a Saved>,
    system_instructions: &'a SystemInstructions,
}

impl Transcript<'_> {
    async fn save(&self, conversation: &mut Conversation) -> Result<(), Error> {
        if let Some(saved) = self.saved {
            self.system_instructions
                .save(saved, self.key, conversation)
                .await
                .map_err(|error| failed("could not save the transcript", &error))?;
        }
        Ok(())
    }

    /// Adds the input that arrived for the turn: the queued prompts it takes
    /// over, then the steers. True when there was any.
    async fn deliver(
        &self,
        turn: &steering::Turn,
        mut joining: Option<&mut Joining<'_>>,
        conversation: &mut Conversation,
        settling: bool,
    ) -> Result<bool, Error> {
        let mut queued = Vec::new();
        if let Some(joining) = joining.as_deref_mut() {
            joining.take(&mut queued);
        }
        let pending = turn.take_pending(settling && queued.is_empty());
        // A prompt sent before one of these steers is queued by now, and
        // goes ahead of it.
        if !pending.is_empty()
            && let Some(joining) = joining
        {
            joining.take(&mut queued);
        }
        if queued.is_empty() && pending.is_empty() {
            return Ok(false);
        }
        let entries_before = conversation.entries().len();
        for joined in &queued {
            joined.add(conversation);
        }
        for input in &pending {
            conversation.add(steering::entry(&input.prompt));
        }
        let saved = self.save(conversation).await;
        if saved.is_err() {
            conversation.truncate(entries_before);
        }
        let answer = |responder: Responder<SteeringResponse>| match &saved {
            Ok(()) => responder.respond(SteeringResponse::Injected),
            Err(error) => responder.respond_with_error(error.clone()),
        };
        let mut answered = Ok(());
        for responder in queued.into_iter().filter_map(Joined::steering) {
            answered = answered.and(answer(responder));
        }
        for input in pending {
            answered = answered.and(answer(input.responder));
        }
        saved?;
        answered?;
        Ok(true)
    }
}

/// The session's queued prompts, and those a wake turn took over.
struct Inbox {
    queue: mpsc::Receiver<Prompt>,
    /// Taken from the queue by a wake turn that could not take it over, so it
    /// runs next.
    held: Option<Prompt>,
    /// The prompts that joined the running wake turn, answered when it ends.
    joined: Vec<Responder<PromptResponse>>,
    /// The inputs it took from the queue, each with a token in `pending`.
    taken: usize,
    /// One joined since the last model request.
    fresh: bool,
    /// The first prompt that joined, which may title the session.
    first: Option<String>,
}

impl Inbox {
    fn new(queue: mpsc::Receiver<Prompt>) -> Self {
        Self {
            queue,
            held: None,
            joined: Vec::new(),
            taken: 0,
            fresh: false,
            first: None,
        }
    }

    async fn next(&mut self) -> Option<Prompt> {
        match self.held.take() {
            Some(prompt) => Some(prompt),
            None => self.queue.recv().await,
        }
    }
}

/// What a wake turn needs to take over queued prompts.
struct Joining<'a> {
    inbox: &'a mut Inbox,
    cancel: &'a CancellationToken,
    skills: &'a [Skill],
    cwd: &'a Path,
}

impl Joining<'_> {
    /// Moves the queued inputs the turn can take over into `taken`, up to the
    /// first it cannot, which keeps its place.
    fn take(&mut self, taken: &mut Vec<Joined>) {
        while self.inbox.held.is_none() {
            let Ok(prompt) = self.inbox.queue.try_recv() else {
                break;
            };
            let text = prompt_text(&prompt.request.prompt);
            // One sent after a `session/cancel` must not join the turn it
            // stopped, so this is read after the receive.
            if self.cancel.is_cancelled() || prompt.cancel.is_cancelled() {
                self.inbox.held = Some(prompt);
                break;
            }
            let joined = match prompt.owner {
                // A steer that arrived before the turn accepted any.
                Owner::Steering(responder) => Joined::Steer {
                    prompt: prompt.request.prompt,
                    responder,
                },
                Owner::Prompt(responder) if !self.runs_itself(&text) => {
                    self.inbox.joined.push(responder);
                    self.inbox.first.get_or_insert_with(|| text.clone());
                    let mut input = prompt_input(self.cwd, text);
                    if let AgentInput::User { parts, .. } = &mut input {
                        *parts = prompt_images(&prompt.request.prompt);
                    }
                    Joined::Prompt(input)
                }
                owner => {
                    self.inbox.held = Some(Prompt { owner, ..prompt });
                    break;
                }
            };
            self.inbox.taken += 1;
            self.inbox.fresh = true;
            taken.push(joined);
        }
    }

    /// Whether flsh answers `text` as a command or a skill, not as input.
    fn runs_itself(&self, text: &str) -> bool {
        is_command(text) || skill(self.skills, text).is_some()
    }
}

/// An input a wake turn took from the queue.
enum Joined {
    Prompt(AgentInput),
    Steer {
        prompt: Vec<ContentBlock>,
        responder: Option<Responder<SteeringResponse>>,
    },
}

impl Joined {
    /// Adds it to `conversation` as its own turn would have.
    fn add(&self, conversation: &mut Conversation) {
        match self {
            Self::Prompt(AgentInput::User {
                content,
                context,
                parts,
            }) => {
                if let Some(context) = context {
                    conversation.add(ConversationEntry::system_message(context.clone()));
                }
                conversation.add(match parts {
                    Some(parts) => {
                        ConversationEntry::user_with_parts(content.clone(), parts.clone())
                    }
                    None => ConversationEntry::user(content.clone()),
                });
            }
            Self::Prompt(AgentInput::Resume) => {}
            Self::Steer { prompt, .. } => conversation.add(steering::entry(prompt)),
        }
    }

    fn steering(self) -> Option<Responder<SteeringResponse>> {
        match self {
            Self::Steer { responder, .. } => responder,
            Self::Prompt(_) => None,
        }
    }
}

/// Whether `text` is a command flsh runs itself.
fn is_command(text: &str) -> bool {
    let command = text.split_whitespace().next();
    matches!(command, Some("/system" | "/thinking"))
        || text.trim() == COMPACT
        || command.is_some_and(|command| LOCAL.contains(&command))
}

/// The skill `text` starts with.
fn skill<'a>(skills: &'a [Skill], text: &str) -> Option<&'a Skill> {
    let name = text.split_whitespace().next()?.strip_prefix('/')?;
    skills.iter().find(|skill| skill.meta.name == name)
}

/// One prompt's update translator and accounting, shared by its model and tool streams.
struct TurnUpdates<'a> {
    cx: &'a ConnectionTo<Client>,
    id: &'a SessionId,
    tasks: &'a mut Tasks,
    foreground: &'a Foreground,
    meter: &'a mut Meter,
    size: u32,
    updates: &'a mut Updates,
    held: &'a mut Held,
}

impl TurnUpdates<'_> {
    async fn next<T>(
        &mut self,
        stream: &mut (impl Stream<Item = T> + Unpin),
    ) -> Result<Option<T>, Error> {
        loop {
            let due = self.held.due();
            tokio::select! {
                biased;
                Some(job) = self.tasks.next() => {
                    self.release()?;
                    self.tasks.publish(self.cx, self.id, job)?;
                }
                () = until(due) => self.release()?,
                event = stream.next() => {
                    if event.is_none() {
                        self.release()?;
                    }
                    return Ok(event);
                }
            }
        }
    }

    async fn stream(&mut self, stream: impl Stream<Item = AgentEvent>) -> Result<(), Error> {
        futures_util::pin_mut!(stream);
        let mut failure = None;
        while let Some(event) = self.next(&mut stream).await? {
            if let AgentEvent::Error(error) = &event {
                failure.get_or_insert_with(|| error.clone());
            }
            self.publish(&event)?;
        }
        // Finish the step before reporting errors so compaction releases history.
        match failure {
            Some(error) => Err(Error::internal_error().data(error)),
            None => Ok(()),
        }
    }

    fn publish(&mut self, event: &AgentEvent) -> Result<(), Error> {
        while let Some(job) = self.tasks.try_next() {
            self.release()?;
            self.tasks.publish(self.cx, self.id, job)?;
        }
        track_foreground(self.foreground, event);
        for update in self.updates.updates(event) {
            if let Some(update) = self.held.hold(update) {
                self.release()?;
                self.send(update)?;
            }
        }
        if self.meter.record(event)
            && let Some(update) = self.meter.update(self.size)
        {
            self.cx
                .send_notification(SessionNotification::new(self.id.clone(), update))?;
        }
        Ok(())
    }

    /// Sends the held tool output.
    fn release(&mut self) -> Result<(), Error> {
        for update in self.held.take() {
            self.send(update)?;
        }
        Ok(())
    }

    fn send(&self, mut update: SessionUpdate) -> Result<(), Error> {
        self.tasks.mark(&mut update);
        self.cx
            .send_notification(SessionNotification::new(self.id.clone(), update))
    }
}

/// Waits until a subagent response is waiting, or forever without subagents.
async fn finished(notifications: Option<&Notifications>) {
    match notifications {
        Some(notifications) => notifications.finished().await,
        None => std::future::pending().await,
    }
}

/// Waits until `due`, or forever when there is none.
async fn until(due: Option<tokio::time::Instant>) {
    match due {
        Some(due) => tokio::time::sleep_until(due).await,
        None => std::future::pending().await,
    }
}

/// The text of a prompt: its text blocks, and the URI of each resource
/// it links.
pub(super) fn prompt_text(blocks: &[ContentBlock]) -> String {
    blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text(text) => Some(text.text.as_str()),
            ContentBlock::ResourceLink(link) => Some(link.uri.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The images of a prompt, as attachments for the model, or `None` when it
/// has none.
fn prompt_images(blocks: &[ContentBlock]) -> Option<Vec<ContentPart>> {
    let images: Vec<ContentPart> = blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Image(image) => Some(ContentPart::Image {
                media_type: image.mime_type.clone(),
                data: image.data.clone(),
            }),
            _ => None,
        })
        .collect();
    (!images.is_empty()).then_some(images)
}

/// Keeps `foreground` to the commands running now that can move to the
/// background.
fn track_foreground(foreground: &Foreground, event: &AgentEvent) {
    match event {
        AgentEvent::ToolBackgroundReady {
            id,
            request: Some(request),
        } => {
            lock(foreground).insert(id.clone(), request.clone());
        }
        AgentEvent::ToolResult { id, .. }
        | AgentEvent::Interrupted {
            tool_call_id: id, ..
        } => {
            lock(foreground).remove(id);
        }
        _ => {}
    }
}
