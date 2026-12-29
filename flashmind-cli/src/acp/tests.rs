//! `flsh acp` driven by an ACP client over a scripted model.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex};

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::v1::schema::{
    CancelNotification, Content, ContentBlock, ContentChunk, ImageContent, InitializeRequest,
    NewSessionRequest, PromptRequest, ResourceLink, SessionNotification, SessionUpdate, StopReason,
    TextContent, ToolCallContent, ToolCallStatus, ToolCallUpdate, UsageUpdate,
};
use agent_client_protocol::{Agent as AcpAgent, Client, on_receive_notification};
use anyhow::Result;
use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use flashmind_core::Agent;
use flashmind_tools::attach::AttachTool;
use flashmind_tools::background::BackgroundExecTool;
use flashmind_tools::bash::BashTool;
use flashmind_tools::image_read::ImageReadTool;
use flashmind_tools::protected::ProtectedPaths;
use flashmind_types::tool::{Tool, ToolContext, ToolRegistry, ToolResult};
use flashmind_types::{
    AgentEvent, AgentLlmConfig, CompletionRequest, CompletionStream, ContentPart, CreditBalance,
    FinishReason, LlmProvider, ModelCapabilities, ModelPricing, Provider, Role, StreamEvent,
    TokenUsage,
};
use futures_util::{StreamExt, stream};
use rust_decimal::Decimal;
use serde_json::json;
use tokio::sync::mpsc;

use super::background;
use super::media::MAX_INLINE_IMAGE;
use super::open::{Opened, Opener};
use super::server::Server;
use super::steering::{SteeringRequest, SteeringResponse};
use super::system::SystemInstructions;
use super::usage::Meter;
use crate::session::new_session_key;
use crate::session_title::{TitleWriter, Titler};

/// What the scripted model answers to one request.
enum Reply {
    Mcp,
    Text(&'static str),
    /// Calls a tool that does not exist, so the call fails.
    MissingTool,
    ParallelTools,
    /// Sends the text, then nothing until the turn is cancelled.
    Hang(&'static str),
    /// Signals that a model call is running, then waits before completing it.
    Paused {
        release: Arc<tokio::sync::Notify>,
    },
    Fail,
    /// Sends text, waits for `release`, then breaks like a dropped stream.
    Broken {
        release: Arc<tokio::sync::Notify>,
    },
    /// Calls `attach` on the file at this path.
    Attach(&'static str),
    /// Calls `exec` with this command.
    Exec {
        command: &'static str,
        background: bool,
    },
    /// Replies with a PNG of these bytes.
    Picture(&'static [u8]),
    /// Sends the text and reports the tokens the call took.
    Counted {
        text: &'static str,
        prompt_tokens: u32,
        completion_tokens: u32,
    },
}

/// A model that answers each request with the next reply of its script,
/// and keeps the requests it got.
struct Script {
    provider: Provider,
    replies: Mutex<VecDeque<Reply>>,
    requests: Mutex<Vec<CompletionRequest>>,
    initial_reasoning: flashmind_types::ReasoningLevel,
    images: bool,
    called: tokio::sync::Notify,
    pending_tool: Option<Arc<PendingTool>>,
    balance: Option<CreditBalance>,
    balance_fails: bool,
    skills: Vec<flashmind_skills::Skill>,
    /// Where a test sends the events of a spawned agent.
    children: mpsc::UnboundedSender<AgentEvent>,
    child_events: Mutex<Option<mpsc::UnboundedReceiver<AgentEvent>>>,
}

impl Script {
    fn new(replies: impl IntoIterator<Item = Reply>) -> Arc<Self> {
        let (children, child_events) = mpsc::unbounded_channel();
        Arc::new(Self {
            children,
            child_events: Mutex::new(Some(child_events)),
            provider: Provider::Ollama,
            replies: Mutex::new(replies.into_iter().collect()),
            requests: Mutex::new(Vec::new()),
            initial_reasoning: flashmind_types::ReasoningLevel::Off,
            images: true,
            called: tokio::sync::Notify::new(),
            pending_tool: None,
            balance: None,
            balance_fails: false,
            skills: Vec::new(),
        })
    }
}

#[async_trait]
impl LlmProvider for Script {
    fn name(&self) -> &str {
        "script"
    }

    fn provider(&self) -> Provider {
        self.provider.clone()
    }

    async fn credit_balance(&self) -> Result<Option<CreditBalance>> {
        anyhow::ensure!(!self.balance_fails, "balance unavailable");
        Ok(self.balance.clone())
    }

    fn complete(&self, request: CompletionRequest) -> CompletionStream {
        crate::tool_pairs::assert_tool_pairs(&request.messages);
        self.requests.lock().unwrap().push(request);
        self.called.notify_one();
        let reply = self.replies.lock().unwrap().pop_front();
        let finished = || Ok(StreamEvent::Finished(FinishReason::Stop));
        match reply {
            Some(Reply::Text(text)) => Box::pin(stream::iter([
                Ok(StreamEvent::ContentDelta(text.into())),
                finished(),
            ])),
            Some(Reply::Mcp) => Box::pin(stream::iter([
                Ok(StreamEvent::ToolCallStart {
                    index: 0,
                    id: "mcp-call".into(),
                    name: "mcp__fixture__start_agent".into(),
                }),
                Ok(StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: json!({"task": "work"}).to_string(),
                }),
                Ok(StreamEvent::Finished(FinishReason::ToolCalls)),
            ])),
            Some(Reply::MissingTool) => Box::pin(stream::iter([
                Ok(StreamEvent::ToolCallStart {
                    index: 0,
                    id: "call-1".into(),
                    name: "no_such_tool".into(),
                }),
                Ok(StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{}".into(),
                }),
                Ok(StreamEvent::Finished(FinishReason::ToolCalls)),
            ])),
            Some(Reply::ParallelTools) => Box::pin(stream::iter([
                Ok(StreamEvent::ContentDelta("Starting tools.".into())),
                Ok(StreamEvent::ToolCallStart {
                    index: 0,
                    id: "pending-call".into(),
                    name: "wait_for_cancel".into(),
                }),
                Ok(StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{}".into(),
                }),
                Ok(StreamEvent::ToolCallStart {
                    index: 1,
                    id: "quick-call".into(),
                    name: "no_such_tool".into(),
                }),
                Ok(StreamEvent::ToolCallDelta {
                    index: 1,
                    arguments: "{}".into(),
                }),
                Ok(StreamEvent::Finished(FinishReason::ToolCalls)),
            ])),
            Some(Reply::Attach(path)) => Box::pin(stream::iter([
                Ok(StreamEvent::ToolCallStart {
                    index: 0,
                    id: "call-1".into(),
                    name: "attach".into(),
                }),
                Ok(StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: json!({ "path": path }).to_string(),
                }),
                Ok(StreamEvent::Finished(FinishReason::ToolCalls)),
            ])),
            Some(Reply::Exec {
                command,
                background,
            }) => Box::pin(stream::iter([
                Ok(StreamEvent::ToolCallStart {
                    index: 0,
                    id: "call-1".into(),
                    name: "exec".into(),
                }),
                Ok(StreamEvent::ToolCallDelta {
                    index: 0,
                    arguments: json!({ "command": command, "run_in_background": background })
                        .to_string(),
                }),
                Ok(StreamEvent::Finished(FinishReason::ToolCalls)),
            ])),
            Some(Reply::Picture(bytes)) => Box::pin(stream::iter([
                Ok(StreamEvent::FileAttachment {
                    filename: "picture.png".into(),
                    media_type: "image/png".into(),
                    data: bytes.to_vec(),
                }),
                finished(),
            ])),
            Some(Reply::Counted {
                text,
                prompt_tokens,
                completion_tokens,
            }) => Box::pin(stream::iter([
                Ok(StreamEvent::ContentDelta(text.into())),
                Ok(StreamEvent::Usage(TokenUsage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                    ..TokenUsage::default()
                })),
                finished(),
            ])),
            Some(Reply::Hang(text)) => Box::pin(
                stream::iter([Ok(StreamEvent::ContentDelta(text.into()))]).chain(stream::pending()),
            ),
            Some(Reply::Paused { release }) => Box::pin(
                stream::iter([Ok(StreamEvent::ContentDelta("Working.".into()))]).chain(
                    stream::once(async move {
                        release.notified().await;
                        Ok(StreamEvent::Finished(FinishReason::Stop))
                    }),
                ),
            ),
            Some(Reply::Broken { release }) => Box::pin(
                stream::iter([Ok(StreamEvent::ContentDelta("Working.".into()))]).chain(
                    stream::once(async move {
                        release.notified().await;
                        Err(flashmind_types::LlmError::new(
                            flashmind_types::LlmErrorKind::StreamError,
                            "Example connection lost.",
                        )
                        .into())
                    }),
                ),
            ),
            Some(Reply::Fail) => Box::pin(stream::iter([Err(flashmind_types::LlmError::new(
                flashmind_types::LlmErrorKind::Configuration,
                "Example model failure.",
            )
            .into())])),
            None => Box::pin(stream::iter([
                Ok(StreamEvent::ContentDelta("The script ran out.".into())),
                finished(),
            ])),
        }
    }
}

/// The context window of the scripted model, in tokens.
const WINDOW: u32 = 8_000;

#[derive(Default)]
struct PendingTool(tokio::sync::Notify);

#[async_trait]
impl Tool for PendingTool {
    fn name(&self) -> &str {
        "wait_for_cancel"
    }

    fn description(&self) -> &str {
        "Wait for cancellation."
    }

    fn parameters(&self) -> serde_json::Value {
        json!({"type": "object"})
    }

    async fn execute(&self, _ctx: ToolContext<'_>) -> Result<ToolResult> {
        self.0.notify_one();
        std::future::pending().await
    }
}

/// Opens sessions over the scripted model, priced at `pricing`, with the
/// `attach` tool and without saving.
struct Scripted {
    script: Arc<Script>,
    pricing: ModelPricing,
}

#[async_trait]
impl Opener for Scripted {
    async fn open(&self, cwd: &Path, _resume: Option<&str>, _subagents: bool) -> Result<Opened> {
        let model: flashmind_types::Model = "ollama:script".parse()?;
        let mut tools = ToolRegistry::default();
        tools.register(Arc::new(AttachTool {
            protected: Arc::new(ProtectedPaths::new(cwd)),
            image_reader: ImageReadTool {
                providers: Arc::default(),
                ocr_model: None,
            },
        }));
        let protected = Arc::new(ProtectedPaths::new(cwd));
        let exec = BackgroundExecTool::new(Arc::new(BashTool {
            protected,
            secrets: Vec::new(),
            forbidden_cmds: Vec::new(),
            allowlist: None,
            env: Default::default(),
        }));
        let jobs = exec.jobs();
        tools.register(Arc::new(exec.process_tool()));
        tools.register(Arc::new(exec));
        if let Some(tool) = &self.script.pending_tool {
            tools.register(tool.clone());
        }
        let mut builder = Agent::builder(self.script.clone());
        if let Some(events) = self.script.child_events.lock().unwrap().take() {
            builder = builder.background_events(events);
        }
        let mut agent = builder
            .llm(AgentLlmConfig::new(model.clone()))
            .tools(tools)
            .allow_parallel_tool_calls(self.script.pending_tool.is_some())
            .working_dir(cwd.to_path_buf())
            .keep_recent_tokens(0)
            .build_sync();
        agent.apply_features(
            ModelCapabilities {
                images: self.script.images,
                ..Default::default()
            },
            Some(WINDOW),
        );
        agent.llm_mut().reasoning = self.script.initial_reasoning;
        let key = new_session_key();
        let saved =
            super::open::Saved::new(flashmind_memory::session::SessionStore::in_memory(), &key)?;
        Ok(Opened {
            key,
            config_version: 0,
            agent,
            conversation: crate::session::new_conversation("You are a test."),
            system_instructions: SystemInstructions::default(),
            saved,
            subagents: None,
            tool_sync: None,
            jobs: Some(jobs),
            questions: None,
            meter: Meter::new(model, self.pricing.clone()),
            title: None,
            titles: TitleWriter::Off,
            skills: self.script.skills.clone(),
            notices: Vec::new(),
        })
    }
}

fn text(prompt: &str) -> Vec<ContentBlock> {
    vec![ContentBlock::Text(TextContent::new(prompt))]
}

fn steering(
    id: &agent_client_protocol::v1::schema::SessionId,
    prompt: Vec<ContentBlock>,
) -> SteeringRequest {
    SteeringRequest {
        session_id: id.clone(),
        prompt,
        meta: Some(
            serde_json::from_value(json!({"steering": {"idleBehavior": "promptRequired"}}))
                .unwrap(),
        ),
    }
}

/// A synchronous rejected request is a dispatch barrier for earlier steers.
async fn steering_barrier(
    cx: &ConnectionTo<AcpAgent>,
    id: &agent_client_protocol::v1::schema::SessionId,
) {
    let mut request = steering(id, text("Invalid metadata."));
    request.meta =
        Some(serde_json::from_value(json!({"steering": {"idleBehavior": "unknown"}})).unwrap());
    let error = cx.send_request(request).block_task().await.unwrap_err();
    assert_eq!(
        error.code,
        agent_client_protocol::Error::invalid_params().code
    );
}

#[tokio::test]
async fn steering_waits_for_tools_and_preserves_order_images_and_prompt_ownership() {
    use tokio::io::AsyncWriteExt;

    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let mut gate = gate(&cwd);
    let script = Script::new([
        Reply::Exec {
            command: "echo ready; read -r line < gate; echo released",
            background: false,
        },
        Reply::Counted {
            text: "Steered.",
            prompt_tokens: 100,
            completion_tokens: 20,
        },
        Reply::Text("Next turn."),
    ]);
    connect(script.clone(), async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx.send_request(NewSessionRequest::new(cwd)).block_task().await?;
        let id = session.session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Run the command.")));
        loop {
            if let Some(SessionUpdate::ToolCallUpdate(update)) = updates.recv().await
                && update.fields.status.is_none()
                && update.fields.content.as_ref().is_some_and(|content| !content.is_empty())
            { break; }
        }
        let mixed = vec![
            ContentBlock::Text(TextContent::new("Before.")),
            ContentBlock::Image(ImageContent::new("aW1hZ2Ux", "image/png")),
            ContentBlock::Text(TextContent::new("Between.")),
            ContentBlock::Image(ImageContent::new("aW1hZ2Uy", "image/jpeg")),
            ContentBlock::Text(TextContent::new("After.")),
        ];
        let mut pending = vec![cx.send_request(steering(&id, mixed))];
        for index in 1..8 {
            pending.push(cx.send_request(steering(&id, text(&format!("Steer {index}.")))));
        }
        let full = cx.send_request(steering(&id, text("Overflow."))).block_task().await.unwrap_err();
        assert_eq!(full.code, agent_client_protocol::Error::invalid_request().code);
        assert_eq!(script.requests.lock().unwrap().len(), 1, "the blocked tool was not cancelled or restarted");
        gate.write_all(b"go\n").await.unwrap();
        for response in pending {
            assert_eq!(response.block_task().await?, SteeringResponse::Injected);
        }
        assert_eq!(answer.block_task().await?.stop_reason, StopReason::EndTurn);
        let shown = drain(&mut updates);
        assert_eq!(message(&shown), "Steered.");
        assert_eq!(usage(&shown).last().unwrap().used, 120);
        assert!(shown.iter().any(|update| matches!(update,
            SessionUpdate::ToolCallUpdate(update) if update.fields.status == Some(ToolCallStatus::Completed)
        )));
        cx.send_request(PromptRequest::new(id, text("Next."))).block_task().await?;
        Ok(())
    }).await;
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    let messages = &requests[1].messages;
    let mixed = messages
        .iter()
        .position(|message| message.parts.is_some())
        .unwrap();
    assert!(
        messages[..mixed]
            .iter()
            .any(|message| message.role == Role::Tool && message.content.contains("released"))
    );
    assert!(
        messages[..mixed]
            .iter()
            .any(|message| message.content == "Run the command.")
    );
    assert_eq!(messages[mixed].content, "");
    assert_eq!(
        serde_json::to_value(&messages[mixed].parts).unwrap(),
        json!([
            {"type":"text","text":"Before."},
            {"type":"image","media_type":"image/png","data":"aW1hZ2Ux"},
            {"type":"text","text":"Between."},
            {"type":"image","media_type":"image/jpeg","data":"aW1hZ2Uy"},
            {"type":"text","text":"After."},
        ])
    );
    for index in 1..8 {
        assert_eq!(messages[mixed + index].content, format!("Steer {index}."));
    }
    assert!(requests.iter().all(|request| {
        request
            .messages
            .iter()
            .all(|message| message.content != "Overflow.")
    }));
    assert_eq!(
        requests[2]
            .messages
            .iter()
            .filter(|message| message.content == "Steer 1.")
            .count(),
        1
    );
}

#[tokio::test]
async fn steering_at_model_completion_continues_the_owning_prompt_then_becomes_idle() {
    let dir = tempfile::tempdir().unwrap();
    let release = Arc::new(tokio::sync::Notify::new());
    let script = Script::new([
        Reply::Paused {
            release: release.clone(),
        },
        Reply::Text("Adjusted."),
        Reply::Text("Next."),
    ]);
    connect(script.clone(), async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?
            .session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Work.")));
        while !matches!(
            updates.recv().await,
            Some(SessionUpdate::AgentMessageChunk(_))
        ) {}
        let steer = cx.send_request(steering(&id, text("Adjust.")));
        steering_barrier(&cx, &id).await;
        release.notify_one();
        assert_eq!(steer.block_task().await?, SteeringResponse::Injected);
        assert_eq!(answer.block_task().await?.stop_reason, StopReason::EndTurn);
        assert_eq!(message(&drain(&mut updates)), "Adjusted.");
        assert_eq!(
            cx.send_request(steering(&id, text("Keep with client.")))
                .block_task()
                .await?,
            SteeringResponse::idle()
        );
        assert_eq!(script.requests.lock().unwrap().len(), 2);
        cx.send_request(PromptRequest::new(id, text("Next.")))
            .block_task()
            .await?;
        Ok(())
    })
    .await;
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    assert!(
        requests[1]
            .messages
            .iter()
            .any(|message| message.content == "Adjust.")
    );
    assert!(
        requests[2]
            .messages
            .iter()
            .all(|message| message.content != "Keep with client.")
    );
}

#[tokio::test(start_paused = true)]
async fn steering_ends_the_wait_before_a_retry() {
    let dir = tempfile::tempdir().unwrap();
    let release = Arc::new(tokio::sync::Notify::new());
    let script = Script::new([
        Reply::Broken {
            release: release.clone(),
        },
        Reply::Text("Adjusted."),
    ]);
    connect(script.clone(), async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?
            .session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Work.")));
        while !matches!(
            updates.recv().await,
            Some(SessionUpdate::AgentMessageChunk(_))
        ) {}
        let steer = cx.send_request(steering(&id, text("Adjust.")));
        steering_barrier(&cx, &id).await;
        let broken = tokio::time::Instant::now();
        release.notify_one();
        assert_eq!(steer.block_task().await?, SteeringResponse::Injected);
        // The first retry waits two seconds when nobody steers.
        assert!(broken.elapsed().as_secs() < 1);
        assert_eq!(answer.block_task().await?.stop_reason, StopReason::EndTurn);
        Ok(())
    })
    .await;
    let requests = script.requests.lock().unwrap();
    assert!(
        requests[1]
            .messages
            .iter()
            .any(|message| message.content == "Adjust.")
    );
}

#[tokio::test]
async fn steering_racing_completion_is_either_injected_once_or_left_with_the_client() {
    for _ in 0..16 {
        let dir = tempfile::tempdir().unwrap();
        let release = Arc::new(tokio::sync::Notify::new());
        let script = Script::new([
            Reply::Paused {
                release: release.clone(),
            },
            Reply::Text("Adjusted."),
        ]);
        connect(script.clone(), async |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let id = cx
                .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
                .block_task()
                .await?
                .session_id;
            let answer = cx.send_request(PromptRequest::new(id.clone(), text("Work.")));
            while !matches!(
                updates.recv().await,
                Some(SessionUpdate::AgentMessageChunk(_))
            ) {}
            release.notify_one();
            let response = cx
                .send_request(steering(&id, text("Race.")))
                .block_task()
                .await?;
            assert_eq!(answer.block_task().await?.stop_reason, StopReason::EndTurn);
            match response {
                SteeringResponse::Injected => assert_eq!(script.requests.lock().unwrap().len(), 2),
                SteeringResponse::PromptRequired { .. } => {
                    assert_eq!(script.requests.lock().unwrap().len(), 1);
                    cx.send_request(PromptRequest::new(id, text("Race.")))
                        .block_task()
                        .await?;
                }
                SteeringResponse::StartedNewTurn => panic!("idle opt-in must retain input"),
            }
            Ok(())
        })
        .await;
        let requests = script.requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[1]
                .messages
                .iter()
                .filter(|message| message.content == "Race.")
                .count(),
            1
        );
    }
}

#[tokio::test]
async fn a_cancelled_steer_is_given_back_at_once_and_the_others_are_delivered() {
    use tokio::io::AsyncWriteExt;

    let dir = tempfile::tempdir().unwrap();
    let mut gate = gate(dir.path());
    let script = Script::new([
        Reply::Exec {
            command: "echo ready; read -r line < gate",
            background: false,
        },
        Reply::Text("Done."),
    ]);
    connect(script.clone(), async |cx, mut updates| {
        let started = cx
            .send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        assert_eq!(started.meta.unwrap()["steering"]["cancel"], true);
        let id = cx
            .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?
            .session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Work.")));
        loop {
            if let Some(SessionUpdate::ToolCallUpdate(update)) = updates.recv().await
                && update
                    .fields
                    .content
                    .as_ref()
                    .is_some_and(|content| !content.is_empty())
            {
                break;
            }
        }
        let taken = cx.send_request(steering(&id, text("Taken back.")));
        let kept = cx.send_request(steering(&id, text("Kept.")));
        steering_barrier(&cx, &id).await;

        taken.cancel()?;
        // The tool still runs: the answer does not wait for it.
        assert_eq!(taken.block_task().await?, SteeringResponse::idle());

        gate.write_all(b"go\n").await.unwrap();
        assert_eq!(kept.block_task().await?, SteeringResponse::Injected);
        answer.block_task().await?;
        Ok(())
    })
    .await;
    let requests = script.requests.lock().unwrap();
    let said = |text: &str| {
        requests
            .iter()
            .flat_map(|request| &request.messages)
            .any(|message| message.content.contains(text))
    };
    assert!(said("Kept."));
    assert!(!said("Taken back."));
}

#[tokio::test]
async fn cancellation_returns_undelivered_steering_without_leaking_into_the_next_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let _gate = gate(dir.path());
    let script = Script::new([
        Reply::Exec {
            command: "echo ready; read -r line < gate",
            background: false,
        },
        Reply::Text("Next."),
    ]);
    connect(script.clone(), async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?
            .session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Work.")));
        loop {
            if let Some(SessionUpdate::ToolCallUpdate(update)) = updates.recv().await
                && update.fields.status.is_none()
                && update
                    .fields
                    .content
                    .as_ref()
                    .is_some_and(|content| !content.is_empty())
            {
                break;
            }
        }
        let steer = cx.send_request(steering(&id, text("Undelivered.")));
        let mut default = steering(&id, text("Also undelivered."));
        default.meta = None;
        let default = cx.send_request(default);
        steering_barrier(&cx, &id).await;
        cx.send_notification(CancelNotification::new(id.clone()))?;
        assert_eq!(steer.block_task().await?, SteeringResponse::idle());
        assert!(default.block_task().await.is_err());
        assert_eq!(
            answer.block_task().await?.stop_reason,
            StopReason::Cancelled
        );
        cx.send_request(PromptRequest::new(id, text("Next.")))
            .block_task()
            .await?;
        Ok(())
    })
    .await;
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .messages
            .iter()
            .all(|message| !message.content.contains("undelivered.")
                && !message.content.contains("Undelivered."))
    );
    for call in requests[1]
        .messages
        .iter()
        .filter_map(|message| message.tool_calls.as_ref())
        .flatten()
    {
        assert_eq!(
            requests[1]
                .messages
                .iter()
                .filter(|message| message.tool_call_id.as_deref() == Some(call.id.as_str()))
                .count(),
            1
        );
    }
}

#[tokio::test]
async fn idle_steering_defaults_to_a_session_owned_turn_and_treats_commands_as_input() {
    let dir = tempfile::tempdir().unwrap();
    let script = Script::new([Reply::Hang("Started."), Reply::Text("Next.")]);
    connect(script.clone(), async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?
            .session_id;
        assert_eq!(
            cx.send_request(steering(&id, text("Not consumed.")))
                .block_task()
                .await?,
            SteeringResponse::idle()
        );
        let mut request = steering(&id, text("/system literal prompt"));
        request.meta = None;
        assert_eq!(
            cx.send_request(request).block_task().await?,
            SteeringResponse::StartedNewTurn
        );
        while !matches!(
            updates.recv().await,
            Some(SessionUpdate::AgentMessageChunk(_))
        ) {}
        cx.send_notification(CancelNotification::new(id.clone()))?;
        cx.send_request(PromptRequest::new(id, text("Next.")))
            .block_task()
            .await?;
        Ok(())
    })
    .await;
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[0].messages.iter().any(
            |message| message.role == Role::User && message.content == "/system literal prompt"
        )
    );
    assert!(
        requests[1]
            .messages
            .iter()
            .all(|message| message.content != "Not consumed.")
    );
}

#[derive(
    Debug, Clone, serde::Serialize, serde::Deserialize, agent_client_protocol::JsonRpcRequest,
)]
#[request(method = "_session/steering", response = SteeringResponse)]
#[serde(rename_all = "camelCase")]
struct WireSteering {
    session_id: serde_json::Value,
    prompt: serde_json::Value,
    #[serde(rename = "_meta")]
    meta: serde_json::Value,
}

#[derive(
    Debug, Clone, serde::Serialize, serde::Deserialize, agent_client_protocol::JsonRpcRequest,
)]
#[request(method = "_session/unknown_steering", response = SteeringResponse)]
struct UnknownSteering {}

#[tokio::test]
async fn steering_rejects_malformed_metadata_content_unknown_sessions_and_methods() {
    let dir = tempfile::tempdir().unwrap();
    let script = Script::new([]);
    connect(script.clone(), async |cx, _updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?
            .session_id;
        for (prompt, meta) in [
            (json!([]), json!(null)),
            (json!("invalid"), json!(null)),
            (json!([{"type":"unknown","text":"Invalid."}]), json!(null)),
            (json!([{"type":"text","text":""}]), json!(null)),
            (json!([{"type":"text","text":"Valid."}]), json!([])),
            (
                json!([{"type":"text","text":"Valid."}]),
                json!({"steering": null}),
            ),
            (
                json!([{"type":"text","text":"Valid."}]),
                json!({"steering": {"idleBehavior": null}}),
            ),
            (
                json!([{"type":"text","text":"Valid."}]),
                json!({"steering": {"idleBehavior": "unknown"}}),
            ),
        ] {
            let error = cx
                .send_request(WireSteering {
                    session_id: json!(id),
                    prompt,
                    meta,
                })
                .block_task()
                .await
                .unwrap_err();
            assert_eq!(
                error.code,
                agent_client_protocol::Error::invalid_params().code
            );
        }
        let unknown = cx
            .send_request(steering(
                &agent_client_protocol::v1::schema::SessionId::new("session_unknown"),
                text("Hi."),
            ))
            .block_task()
            .await
            .unwrap_err();
        assert_eq!(
            unknown.code,
            agent_client_protocol::Error::from(
                agent_client_protocol::v1::schema::Error::session_not_found("session_unknown")
            )
            .code
        );
        let unknown = cx
            .send_request(UnknownSteering {})
            .block_task()
            .await
            .unwrap_err();
        assert_eq!(
            unknown.code,
            agent_client_protocol::Error::method_not_found().code
        );
        let mut request = steering(&id, text("Unrelated metadata."));
        request
            .meta
            .as_mut()
            .unwrap()
            .insert("otherExtension".into(), json!({"version": 1}));
        let response = cx.send_request(request).block_task().await?;
        assert_eq!(
            serde_json::to_value(response).unwrap(),
            json!({"outcome":"promptRequired","reason":"noRunningTurn"})
        );
        assert!(script.requests.lock().unwrap().is_empty());
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn steering_rejects_images_for_a_text_model_and_bounds_payload_size() {
    let dir = tempfile::tempdir().unwrap();
    let mut script = Script::new([]);
    Arc::get_mut(&mut script).unwrap().images = false;
    connect(script.clone(), async |cx, _updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?
            .session_id;
        let image = vec![ContentBlock::Image(ImageContent::new(
            "aW1hZ2U=",
            "image/png",
        ))];
        let error = cx
            .send_request(steering(&id, image))
            .block_task()
            .await
            .unwrap_err();
        assert_eq!(
            error.code,
            agent_client_protocol::Error::invalid_request().code
        );
        let error = cx
            .send_request(steering(&id, text(&"x".repeat(16 * 1024 * 1024 + 1))))
            .block_task()
            .await
            .unwrap_err();
        assert_eq!(
            error.code,
            agent_client_protocol::Error::invalid_request().code
        );
        assert!(script.requests.lock().unwrap().is_empty());
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn null_steering_metadata_uses_the_default_idle_behavior() {
    let dir = tempfile::tempdir().unwrap();
    let script = Script::new([Reply::Hang("Started.")]);
    connect(script, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?
            .session_id;
        let response = cx
            .send_request(WireSteering {
                session_id: json!(id),
                prompt: json!([{"type":"text","text":"Work."}]),
                meta: json!(null),
            })
            .block_task()
            .await?;
        assert_eq!(response, SteeringResponse::StartedNewTurn);
        while !matches!(
            updates.recv().await,
            Some(SessionUpdate::AgentMessageChunk(_))
        ) {}
        cx.send_notification(CancelNotification::new(id))?;
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn a_model_failure_after_steering_belongs_to_the_original_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let release = Arc::new(tokio::sync::Notify::new());
    let script = Script::new([
        Reply::Paused {
            release: release.clone(),
        },
        Reply::Fail,
        Reply::Text("Next."),
    ]);
    connect(script.clone(), async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?
            .session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Work.")));
        while !matches!(
            updates.recv().await,
            Some(SessionUpdate::AgentMessageChunk(_))
        ) {}
        let steer = cx.send_request(steering(&id, text("Adjust.")));
        steering_barrier(&cx, &id).await;
        release.notify_one();
        assert_eq!(steer.block_task().await?, SteeringResponse::Injected);
        let failure = answer.block_task().await.unwrap_err();
        assert_eq!(
            failure.code,
            agent_client_protocol::Error::internal_error().code
        );
        assert!(
            failure
                .data
                .unwrap()
                .as_str()
                .unwrap()
                .contains("Example model failure.")
        );
        assert_eq!(
            cx.send_request(steering(&id, text("Not consumed.")))
                .block_task()
                .await?,
            SteeringResponse::idle()
        );
        cx.send_request(PromptRequest::new(id, text("Next.")))
            .block_task()
            .await?;
        Ok(())
    })
    .await;
    assert_eq!(script.requests.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn steering_waits_out_compaction_and_is_delivered_without_being_summarized() {
    let dir = tempfile::tempdir().unwrap();
    let release = Arc::new(tokio::sync::Notify::new());
    let script = Script::new([
        Reply::Counted {
            text: "Initial answer.",
            prompt_tokens: 7_000,
            completion_tokens: 10,
        },
        Reply::Paused {
            release: release.clone(),
        },
        Reply::Text("Adjusted."),
    ]);
    connect(script.clone(), async |cx, _updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?
            .session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Work.")));
        loop {
            let called = script.called.notified();
            if script.requests.lock().unwrap().len() >= 2 {
                break;
            }
            called.await;
        }
        let steer = cx.send_request(steering(
            &id,
            vec![
                ContentBlock::Text(TextContent::new("After compaction.")),
                ContentBlock::Image(ImageContent::new("aW1hZ2U=", "image/png")),
            ],
        ));
        steering_barrier(&cx, &id).await;
        release.notify_one();
        assert_eq!(steer.block_task().await?, SteeringResponse::Injected);
        assert_eq!(answer.block_task().await?.stop_reason, StopReason::EndTurn);
        Ok(())
    })
    .await;
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    assert!(
        requests[1]
            .messages
            .iter()
            .all(|message| message.parts.is_none())
    );
    let parts = requests[2]
        .messages
        .iter()
        .filter_map(|message| message.parts.as_ref())
        .flatten()
        .collect::<Vec<_>>();
    assert!(
        matches!(parts.as_slice(), [ContentPart::Text { text }, ContentPart::Image { data, .. }] if text == "After compaction." && data == "aW1hZ2U=")
    );
}

#[tokio::test]
async fn automatic_compaction_errors_fail_the_owning_prompt_without_losing_history() {
    for summary in [Reply::Fail, Reply::Text("")] {
        let dir = tempfile::tempdir().unwrap();
        let script = Script::new([
            Reply::Counted {
                text: "Original answer.",
                prompt_tokens: 7_000,
                completion_tokens: 10,
            },
            summary,
            Reply::Text("Next answer."),
        ]);
        connect(script.clone(), async |cx, _updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let id = cx
                .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
                .block_task()
                .await?
                .session_id;
            let failure = cx
                .send_request(PromptRequest::new(id.clone(), text("Original question.")))
                .block_task()
                .await
                .unwrap_err();
            assert_eq!(
                failure.code,
                agent_client_protocol::Error::internal_error().code
            );
            assert!(
                failure
                    .data
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .contains("Compaction")
            );
            assert_eq!(
                cx.send_request(steering(&id, text("Not consumed.")))
                    .block_task()
                    .await?,
                SteeringResponse::idle()
            );
            cx.send_request(PromptRequest::new(id, text("Next question.")))
                .block_task()
                .await?;
            Ok(())
        })
        .await;
        let requests = script.requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        for content in ["Original question.", "Original answer."] {
            assert!(
                requests[2]
                    .messages
                    .iter()
                    .any(|message| message.content == content)
            );
        }
        assert!(
            requests[2]
                .messages
                .iter()
                .all(|message| message.content != "Not consumed.")
        );
    }
}

/// The text of the message chunks among `updates`.
fn message(updates: &[SessionUpdate]) -> String {
    updates
        .iter()
        .filter_map(|update| match update {
            SessionUpdate::AgentMessageChunk(chunk) => match &chunk.content {
                ContentBlock::Text(text) => Some(text.text.as_str()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

fn drain(updates: &mut mpsc::UnboundedReceiver<SessionUpdate>) -> Vec<SessionUpdate> {
    let mut drained = Vec::new();
    while let Ok(update) = updates.try_recv() {
        drained.push(update);
    }
    drained
}

/// The usage updates among `updates`.
fn usage(updates: &[SessionUpdate]) -> Vec<&UsageUpdate> {
    updates
        .iter()
        .filter_map(|update| match update {
            SessionUpdate::UsageUpdate(usage) => Some(usage),
            _ => None,
        })
        .collect()
}

/// Connects a client to a server over `script` and runs `client` with the
/// connection and the updates it receives.
async fn connect(
    script: Arc<Script>,
    client: impl AsyncFnOnce(
        ConnectionTo<AcpAgent>,
        mpsc::UnboundedReceiver<SessionUpdate>,
    ) -> Result<(), agent_client_protocol::Error>,
) {
    connect_priced(script, ModelPricing::default(), client).await;
}

/// [`connect`], with the model priced at `pricing`.
async fn connect_priced(
    script: Arc<Script>,
    pricing: ModelPricing,
    client: impl AsyncFnOnce(
        ConnectionTo<AcpAgent>,
        mpsc::UnboundedReceiver<SessionUpdate>,
    ) -> Result<(), agent_client_protocol::Error>,
) {
    connect_opener(Scripted { script, pricing }, client).await;
}

async fn connect_opener(
    opener: impl Opener,
    client: impl AsyncFnOnce(
        ConnectionTo<AcpAgent>,
        mpsc::UnboundedReceiver<SessionUpdate>,
    ) -> Result<(), agent_client_protocol::Error>,
) {
    connect_server(Server::new(opener), client).await;
}

async fn connect_server(
    mut server: Server,
    client: impl AsyncFnOnce(
        ConnectionTo<AcpAgent>,
        mpsc::UnboundedReceiver<SessionUpdate>,
    ) -> Result<(), agent_client_protocol::Error>,
) {
    let isolated = tempfile::tempdir().unwrap();
    if server.presence_file.is_none() {
        server.presence_file = Some(isolated.path().join("absent-presence.json"));
    }
    let (updates_tx, updates) = mpsc::unbounded_channel();
    Client
        .v1()
        .on_receive_notification(
            async move |notification: SessionNotification, _cx| {
                updates_tx
                    .send(notification.update)
                    .expect("The test holds the receiver until the connection ends.");
                Ok(())
            },
            on_receive_notification!(),
        )
        .connect_with(server.agent(), async |cx| client(cx, updates).await)
        .await
        .expect("The ACP exchange should succeed.");
    server.shutdown().await;
}

#[cfg(unix)]
#[tokio::test]
async fn idle_acp_sessions_keep_separate_presence_until_shutdown() {
    use crate::presence::tests::{Receiver, eof};
    use agent_client_protocol::v1::schema::ResumeSessionRequest;

    let receiver = Receiver::new();
    let first_directory = tempfile::tempdir().unwrap();
    let second_directory = tempfile::tempdir().unwrap();
    let mut server = Server::new(Scripted {
        script: Script::new([]),
        pricing: ModelPricing::default(),
    });
    server.presence_file = Some(receiver.locator());
    let shutdown = server.clone();
    connect_server(server, async |cx, _updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let first = cx
            .send_request(NewSessionRequest::new(first_directory.path().to_path_buf()))
            .block_task()
            .await?;
        let (mut first_connection, first_registration) = receiver.accept().await;
        assert_eq!(
            first_registration["session_id"],
            first.session_id.0.as_ref()
        );
        assert_eq!(
            first_registration["cwd"],
            first_directory.path().to_str().unwrap()
        );

        let second = cx
            .send_request(NewSessionRequest::new(
                second_directory.path().to_path_buf(),
            ))
            .block_task()
            .await?;
        let (mut second_connection, second_registration) = receiver.accept().await;
        assert_eq!(
            second_registration["session_id"],
            second.session_id.0.as_ref()
        );
        assert_eq!(
            second_registration["cwd"],
            second_directory.path().to_str().unwrap()
        );
        assert_ne!(
            first_registration["session_id"],
            second_registration["session_id"]
        );

        cx.send_request(ResumeSessionRequest::new(
            first.session_id,
            first_directory.path().to_path_buf(),
        ))
        .block_task()
        .await?;
        shutdown.shutdown().await;
        eof(&mut first_connection).await;
        eof(&mut second_connection).await;
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn a_prompt_streams_the_reply_and_ends_the_turn() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([Reply::MissingTool, Reply::Text("Hello from flsh.")]);
    connect(script, async |cx, mut updates| {
        let initialized = cx
            .send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        assert_eq!(initialized.protocol_version, ProtocolVersion::V1);
        assert!(
            initialized
                .agent_capabilities
                .session_capabilities
                .resume
                .is_some()
        );
        assert!(initialized.agent_capabilities.prompt_capabilities.image);
        assert_eq!(initialized.agent_info.unwrap().name, "flsh");
        assert_eq!(
            initialized.meta.unwrap()["steering"],
            json!({"supported": true, "cancel": true})
        );
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        assert!(session.session_id.to_string().starts_with("session_"));
        let done = cx
            .send_request(PromptRequest::new(session.session_id, text("Say hello.")))
            .block_task()
            .await?;
        assert_eq!(done.stop_reason, StopReason::EndTurn);

        // Every update was handled before the answer to the prompt.
        let updates = drain(&mut updates);
        let Some(SessionUpdate::ToolCall(call)) = updates
            .iter()
            .find(|update| matches!(update, SessionUpdate::ToolCall(_)))
        else {
            panic!("expected a tool call among {updates:?}");
        };
        assert_eq!(call.title, "no_such_tool");
        assert_eq!(call.status, ToolCallStatus::InProgress);
        assert!(updates.iter().any(|update| matches!(
            update,
            SessionUpdate::ToolCallUpdate(update)
                if update.tool_call_id == call.tool_call_id
                    && update.fields.status == Some(ToolCallStatus::Failed)
        )));
        assert_eq!(message(&updates), "Hello from flsh.");
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn cancel_stops_the_turn_and_the_session_goes_on() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([Reply::Hang("Working"), Reply::Text("Still here.")]);
    connect(script, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let id = session.session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Work.")));
        // The turn is under way once its first chunk arrives.
        let first = loop {
            let update = updates.recv().await.expect("the turn sends a chunk");
            if matches!(update, SessionUpdate::AgentMessageChunk(_)) {
                break update;
            }
        };
        assert_eq!(message(&[first]), "Working");
        cx.send_notification(CancelNotification::new(id.clone()))?;
        let done = answer.block_task().await?;
        assert_eq!(done.stop_reason, StopReason::Cancelled);

        drain(&mut updates);
        let done = cx
            .send_request(PromptRequest::new(id, text("Are you there?")))
            .block_task()
            .await?;
        assert_eq!(done.stop_reason, StopReason::EndTurn);
        assert_eq!(message(&drain(&mut updates)), "Still here.");
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn a_prompt_for_an_unknown_session_fails() {
    connect(Script::new([]), async |cx, _updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let answer = cx
            .send_request(PromptRequest::new("session_unknown", text("Hi.")))
            .block_task()
            .await;
        assert!(answer.is_err(), "expected an error, got {answer:?}");
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn a_prompt_passes_its_images_to_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([Reply::Text("A red pixel.")]);
    connect(script.clone(), async |cx, _updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let mut prompt = text("What is in this picture?");
        prompt.push(ContentBlock::Image(ImageContent::new(
            "iVBORw0KGgo=",
            "image/png",
        )));
        let done = cx
            .send_request(PromptRequest::new(session.session_id, prompt))
            .block_task()
            .await?;
        assert_eq!(done.stop_reason, StopReason::EndTurn);
        Ok(())
    })
    .await;

    let requests = script.requests.lock().unwrap();
    let user = requests[0]
        .messages
        .iter()
        .rfind(|message| message.role == Role::User)
        .expect("the request carries the prompt");
    assert!(user.content.contains("What is in this picture?"));
    let parts = user.parts.as_deref().expect("the prompt has parts");
    assert!(
        parts.iter().any(|part| matches!(
            part,
            ContentPart::Image { media_type, data }
                if media_type == "image/png" && data == "iVBORw0KGgo="
        )),
        "expected the image among {parts:?}"
    );
}

/// Runs one turn in which the model attaches `name`, written to the session
/// directory with `bytes`, and returns the update that finished the call.
async fn attach_file(name: &'static str, bytes: &[u8]) -> ToolCallUpdate {
    let dir = tempfile::tempdir().unwrap();
    // A repository root, so a .gitignore above the temporary directory
    // cannot make the file protected.
    std::fs::create_dir(dir.path().join(".git")).unwrap();
    std::fs::write(dir.path().join(name), bytes).unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([Reply::Attach(name), Reply::Text("Seen.")]);
    let mut finished = None;
    let mut all = Vec::new();
    connect(script, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        cx.send_request(PromptRequest::new(session.session_id, text("Look.")))
            .block_task()
            .await?;
        all = drain(&mut updates);
        finished = all.clone().into_iter().find_map(|update| match update {
            SessionUpdate::ToolCallUpdate(update)
                if update.fields.status == Some(ToolCallStatus::Completed) =>
            {
                Some(update)
            }
            _ => None,
        });
        Ok(())
    })
    .await;
    let update = finished.unwrap_or_else(|| panic!("the attach call completes: {all:?}"));
    let locations = update.fields.locations.as_deref().unwrap_or_default();
    assert_eq!(locations.len(), 1, "{locations:?}");
    assert_eq!(locations[0].path, dir.path().join(name));
    update
}

/// The images and the links among a finished call's content.
fn shown(update: &ToolCallUpdate) -> (Vec<&ImageContent>, Vec<&ResourceLink>) {
    let mut images = Vec::new();
    let mut links = Vec::new();
    for content in update.fields.content.iter().flatten() {
        match content {
            ToolCallContent::Content(Content {
                content: ContentBlock::Image(image),
                ..
            }) => images.push(image),
            ToolCallContent::Content(Content {
                content: ContentBlock::ResourceLink(link),
                ..
            }) => links.push(link),
            _ => {}
        }
    }
    (images, links)
}

/// The first bytes of a PNG, enough for a file the tools take as one.
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

#[tokio::test]
async fn attaching_a_png_shows_the_image_and_links_its_file() {
    let update = attach_file("picture.png", PNG).await;
    let (images, links) = shown(&update);
    assert_eq!(images.len(), 1, "{update:?}");
    assert_eq!(images[0].mime_type, "image/png");
    assert_eq!(images[0].data, STANDARD.encode(PNG));
    assert_eq!(links.len(), 1, "{update:?}");
    assert!(links[0].uri.starts_with("file:///"), "{}", links[0].uri);
    assert!(links[0].uri.ends_with("/picture.png"), "{}", links[0].uri);
    assert_eq!(links[0].mime_type.as_deref(), Some("image/png"));
}

#[tokio::test]
async fn a_large_image_is_only_linked() {
    let mut bytes = PNG.to_vec();
    bytes.resize(MAX_INLINE_IMAGE + 1024, 0);
    let update = attach_file("large.png", &bytes).await;
    let (images, links) = shown(&update);
    assert!(images.is_empty(), "{update:?}");
    assert_eq!(links.len(), 1);
    assert!(links[0].uri.ends_with("/large.png"));
}

#[tokio::test]
async fn a_file_that_is_no_image_is_neither_shown_nor_linked() {
    let update = attach_file("notes.pdf", b"%PDF-1.7").await;
    let (images, links) = shown(&update);
    assert!(images.is_empty(), "{update:?}");
    assert!(links.is_empty(), "{update:?}");
}

#[tokio::test]
async fn an_image_in_the_reply_is_sent_as_a_message_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    connect(
        Script::new([Reply::Picture(PNG)]),
        async |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let session = cx
                .send_request(NewSessionRequest::new(cwd))
                .block_task()
                .await?;
            cx.send_request(PromptRequest::new(session.session_id, text("Draw.")))
                .block_task()
                .await?;
            let updates = drain(&mut updates);
            let image = updates.iter().find_map(|update| match update {
                SessionUpdate::AgentMessageChunk(ContentChunk {
                    content: ContentBlock::Image(image),
                    ..
                }) => Some(image),
                _ => None,
            });
            let image = image.expect("the reply's image is sent");
            assert_eq!(image.mime_type, "image/png");
            assert_eq!(image.data, STANDARD.encode(PNG));
            Ok(())
        },
    )
    .await;
}

/// Runs two counted turns in a new session over a model priced at
/// `pricing`, and returns the usage updates of each turn.
async fn two_counted_turns(pricing: ModelPricing) -> [Vec<UsageUpdate>; 2] {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([
        Reply::Counted {
            text: "One.",
            prompt_tokens: 1_000,
            completion_tokens: 100,
        },
        Reply::Counted {
            text: "Two.",
            prompt_tokens: 1_200,
            completion_tokens: 50,
        },
    ]);
    let mut turns = [Vec::new(), Vec::new()];
    connect_priced(script, pricing, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        for turn in &mut turns {
            let done = cx
                .send_request(PromptRequest::new(session.session_id.clone(), text("Go.")))
                .block_task()
                .await?;
            assert_eq!(done.stop_reason, StopReason::EndTurn);
            *turn = usage(&drain(&mut updates)).into_iter().cloned().collect();
        }
        Ok(())
    })
    .await;
    turns
}

#[tokio::test]
async fn each_model_call_reports_the_context_and_the_session_cost() {
    let pricing = ModelPricing {
        prompt: Some(Decimal::new(2, 6)),
        completion: Some(Decimal::new(10, 6)),
        ..Default::default()
    };
    let [first, second] = two_counted_turns(pricing).await;
    let [first] = first.as_slice() else {
        panic!("expected one usage update, got {first:?}");
    };
    assert_eq!(first.used, 1_100);
    assert_eq!(first.size, u64::from(WINDOW));
    let cost = first.cost.as_ref().expect("the model has a price");
    assert_eq!(cost.currency, "USD");
    // 1000 * $2/m + 100 * $10/m
    assert!((cost.amount - 0.003).abs() < 1e-12, "{}", cost.amount);

    let [second] = second.as_slice() else {
        panic!("expected one usage update, got {second:?}");
    };
    assert_eq!(second.used, 1_250);
    // The cost adds up over the session: + 1200 * $2/m + 50 * $10/m
    let cost = second.cost.as_ref().expect("the model has a price");
    assert!((cost.amount - 0.0059).abs() < 1e-12, "{}", cost.amount);
}

#[tokio::test]
async fn a_model_without_a_price_reports_no_cost() {
    let [first, second] = two_counted_turns(ModelPricing::default()).await;
    for update in first.iter().chain(&second) {
        assert_eq!(update.size, u64::from(WINDOW));
        assert!(update.cost.is_none(), "expected no cost in {update:?}");
    }
    assert_eq!(first.len(), 1);
    assert_eq!(second[0].used, 1_250);
}

#[tokio::test]
async fn compact_is_offered_and_summarizes_the_conversation() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let counted = |text, prompt_tokens| Reply::Counted {
        text,
        prompt_tokens,
        completion_tokens: 10,
    };
    let script = Script::new([counted("Hello.", 100), counted("The user said hi.", 200)]);
    let opener = PersistentScript {
        database: dir.path().join("sessions"),
        script: script.clone(),
    };
    let mut saved_id = None;
    connect_opener(opener, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let id = session.session_id;
        cx.send_request(PromptRequest::new(id.clone(), text("Hi.")))
            .block_task()
            .await?;
        let offered = drain(&mut updates);
        assert!(
            offered.iter().any(|update| matches!(
                update,
                SessionUpdate::AvailableCommandsUpdate(commands)
                    if commands.available_commands.iter().any(|command| command.name == "compact")
            )),
            "expected /compact among {offered:?}"
        );

        let done = cx
            .send_request(PromptRequest::new(id.clone(), text("/compact")))
            .block_task()
            .await?;
        assert_eq!(done.stop_reason, StopReason::EndTurn);
        let updates = drain(&mut updates);
        assert_eq!(message(&updates), "Compacted the conversation.");
        // The client hears what the summary took.
        let usage = usage(&updates);
        let total = &usage
            .last()
            .expect("usage is reported")
            .meta
            .as_ref()
            .unwrap();
        assert_eq!(total["flsh/sessionUsage"]["input_tokens"], 300);
        saved_id = Some(id);
        Ok(())
    })
    .await;
    let store = flashmind_memory::session::SessionStore::open(dir.path().join("sessions")).unwrap();
    let header = store.header(&saved_id.unwrap().to_string()).await.unwrap();
    let total = header.unwrap().total_usage.unwrap();
    assert_eq!((total.input_tokens, total.output_tokens), (300, 20));
    // The summary came from a second request, not from a turn on "/compact".
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .messages
            .iter()
            .all(|message| !message.content.contains("/compact"))
    );
}

#[tokio::test]
async fn load_session_replays_history_from_before_compaction() {
    use agent_client_protocol::v1::schema::LoadSessionRequest;

    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let database = dir.path().join("sessions");
    let first = Script::new([
        Reply::Text("First answer."),
        Reply::Text("Summary of first turn."),
        Reply::Text("Second answer."),
    ]);
    let saved_id = Arc::new(Mutex::new(None));
    let id_slot = saved_id.clone();
    connect_opener(
        PersistentScript {
            database: database.clone(),
            script: first.clone(),
        },
        async move |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let id = cx
                .send_request(NewSessionRequest::new(cwd.clone()))
                .block_task()
                .await?
                .session_id;
            *id_slot.lock().unwrap() = Some(id.clone());
            cx.send_request(PromptRequest::new(id.clone(), text("First question.")))
                .block_task()
                .await?;
            cx.send_request(PromptRequest::new(id.clone(), text("/compact")))
                .block_task()
                .await?;
            cx.send_request(PromptRequest::new(id, text("Second question.")))
                .block_task()
                .await?;
            let _ = drain(&mut updates);
            Ok(())
        },
    )
    .await;

    {
        let requests = first.requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        assert!(
            requests[2]
                .messages
                .iter()
                .any(|message| message.content.starts_with("Summary of first turn."))
        );
        assert!(
            requests[2]
                .messages
                .iter()
                .all(|message| message.content != "First question."
                    && message.content != "First answer.")
        );
    }

    let id = saved_id.lock().unwrap().clone().unwrap();
    let resumed = Script::new([Reply::Text("Third answer.")]);
    let cwd = dir.path().to_path_buf();
    connect_opener(
        PersistentScript {
            database,
            script: resumed.clone(),
        },
        async move |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            cx.send_request(LoadSessionRequest::new(id, cwd))
                .block_task()
                .await?;
            let replay = drain(&mut updates);
            let users: Vec<_> = replay
                .iter()
                .filter_map(|update| match update {
                    SessionUpdate::UserMessageChunk(chunk) => match &chunk.content {
                        ContentBlock::Text(text) => Some(text.text.as_str()),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();
            assert_eq!(users, ["First question.", "Second question."]);
            assert_eq!(message(&replay), "First answer.Second answer.");
            Ok(())
        },
    )
    .await;
}

#[tokio::test]
async fn a_skill_is_offered_and_runs_with_its_instructions() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let mut script = Script::new([Reply::Text("Reviewed.")]);
    Arc::get_mut(&mut script).unwrap().skills = vec![flashmind_skills::Skill {
        meta: flashmind_skills::SkillMeta {
            name: "review".into(),
            description: Some("Review the changes".into()),
            usage: None,
        },
        body: "Read the diff first.".into(),
        dir: cwd.clone(),
        source_path: cwd.join("SKILL.md"),
    }];
    connect(script.clone(), async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?
            .session_id;
        cx.send_request(PromptRequest::new(id, text("/review the parser")))
            .block_task()
            .await?;
        let offered = drain(&mut updates);
        assert!(
            offered.iter().any(|update| matches!(
                update,
                SessionUpdate::AvailableCommandsUpdate(commands)
                    if commands.available_commands.iter().any(|command| command.name == "review")
            )),
            "expected /review among {offered:?}"
        );
        Ok(())
    })
    .await;
    let requests = script.requests.lock().unwrap();
    let messages = &requests[0].messages;
    assert!(
        messages
            .iter()
            .any(|message| message.content.contains("Read the diff first."))
    );
    assert!(messages.iter().any(|message| message.role == Role::User
        && message.content.contains("the parser")
        && !message.content.contains("/review")));
}

#[tokio::test]
async fn local_commands_answer_without_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([]);
    connect(script.clone(), async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(cwd.clone()))
            .block_task()
            .await?
            .session_id;
        drain(&mut updates);
        for (prompt, expected) in [
            ("/status", "model: "),
            ("/context", "entries: 1"),
            ("/tools", " tools:"),
            ("/skills", "No skills installed."),
            ("/autocompact off", "Auto-compact: off"),
            ("/export out.md", "Exported to out.md"),
            ("/help", "- /status: "),
            ("/rename Parser work", "Renamed the session to Parser work"),
        ] {
            let done = cx
                .send_request(PromptRequest::new(id.clone(), text(prompt)))
                .block_task()
                .await?;
            assert_eq!(done.stop_reason, StopReason::EndTurn);
            let said = drain(&mut updates);
            assert!(message(&said).contains(expected), "{prompt}: {said:?}");
        }
        Ok(())
    })
    .await;
    assert!(script.requests.lock().unwrap().is_empty());
    let exported = std::fs::read_to_string(dir.path().join("out.md")).unwrap();
    assert!(exported.starts_with("## System Prompt"));
}

/// Every `session/update` a client gets, as the JSON on the wire: the
/// `async_task_*` updates are not in the ACP crate's `SessionUpdate`.
#[derive(
    Debug, Clone, serde::Serialize, serde::Deserialize, agent_client_protocol::JsonRpcNotification,
)]
#[notification(method = "session/update")]
#[serde(rename_all = "camelCase")]
struct RawUpdate {
    session_id: String,
    update: serde_json::Value,
}

type Raw = mpsc::UnboundedReceiver<serde_json::Value>;

/// [`connect`] for a client that sees the updates as JSON, and declares the
/// `asyncTasks` extension when `air` is set.
async fn connect_raw(
    script: Arc<Script>,
    air: bool,
    client: impl AsyncFnOnce(ConnectionTo<AcpAgent>, Raw) -> Result<(), agent_client_protocol::Error>,
) {
    connect_raw_opener(
        Scripted {
            script,
            pricing: ModelPricing::default(),
        },
        air,
        client,
    )
    .await;
}

/// [`connect_raw`] over any opener.
async fn connect_raw_opener(
    opener: impl Opener,
    air: bool,
    client: impl AsyncFnOnce(ConnectionTo<AcpAgent>, Raw) -> Result<(), agent_client_protocol::Error>,
) {
    let mut server = Server::new(opener);
    let isolated = tempfile::tempdir().unwrap();
    server.presence_file = Some(isolated.path().join("absent-presence.json"));
    let (updates_tx, updates) = mpsc::unbounded_channel();
    Client
        .v1()
        .on_receive_notification(
            async move |notification: RawUpdate, _cx| {
                updates_tx
                    .send(notification.update)
                    .expect("The test holds the receiver until the connection ends.");
                Ok(())
            },
            on_receive_notification!(),
        )
        .connect_with(server.agent(), async |cx| {
            let mut initialize = InitializeRequest::new(ProtocolVersion::V1);
            if air {
                let meta = json!({
                    "jetbrains": { "air": { "version": 1, "capabilities": ["asyncTasks"] } }
                });
                let serde_json::Value::Object(meta) = meta else {
                    return Err(agent_client_protocol::Error::internal_error());
                };
                initialize = initialize.client_capabilities(
                    agent_client_protocol::v1::schema::ClientCapabilities::new().meta(meta),
                );
            }
            let initialized = cx.send_request(initialize).block_task().await?;
            let meta = initialized.meta.unwrap();
            assert_eq!(meta["steering"], json!({"supported": true, "cancel": true}));
            assert_eq!(meta.contains_key("jetbrains"), air);
            client(cx, updates).await
        })
        .await
        .expect("The ACP exchange should succeed.");
    server.shutdown().await;
}

/// The next update with `kind` as its `sessionUpdate`, skipping the others.
async fn next_update(updates: &mut Raw, kind: &str) -> serde_json::Value {
    loop {
        let update = updates.recv().await.expect("the connection is open");
        if update["sessionUpdate"] == kind {
            return update;
        }
    }
}

/// A fifo named `gate` in `dir`, opened for reading and writing so that a
/// command blocked on it wakes when the test writes a line.
fn gate(dir: &Path) -> tokio::fs::File {
    let made = std::process::Command::new("mkfifo")
        .arg(dir.join("gate"))
        .status()
        .expect("mkfifo runs");
    assert!(made.success());
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(dir.join("gate"))
        .expect("the fifo opens");
    tokio::fs::File::from_std(file)
}

fn meta_marks_backgrounded(update: &serde_json::Value) -> bool {
    update["_meta"]["jetbrains"]["air"]["asyncTasks"]["backgrounded"] == true
}

#[tokio::test]
async fn a_background_command_is_reported_and_its_end_arrives_after_the_turn() {
    use tokio::io::AsyncWriteExt;

    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let mut gate = gate(&cwd);
    let script = Script::new([
        Reply::Exec {
            command: "read -r line < gate; echo released",
            background: true,
        },
        Reply::Text("Started it."),
    ]);
    connect_raw(script, true, async |cx, mut updates| {
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let done = cx
            .send_request(PromptRequest::new(session.session_id, text("Serve.")))
            .block_task()
            .await?;
        assert_eq!(done.stop_reason, StopReason::EndTurn);

        let call = next_update(&mut updates, "tool_call").await["toolCallId"].clone();
        let spawned = next_update(&mut updates, "async_task_spawned").await;
        assert_eq!(spawned["name"], "read -r line < gate; echo released");
        assert_eq!(spawned["taskType"], "shell");
        assert_eq!(spawned["canStop"], true);
        assert_eq!(spawned["showInTranscript"], true);
        assert_eq!(spawned["toolCallId"], call);
        let task = spawned["asyncTaskId"]
            .as_str()
            .expect("a task id")
            .to_owned();
        let finished = next_update(&mut updates, "tool_call_update").await;
        assert_eq!(finished["toolCallId"], call);
        assert!(meta_marks_backgrounded(&finished), "{finished}");

        // The turn is over; the command ends on its own and says so.
        gate.write_all(b"go\n")
            .await
            .expect("the fifo takes a line");
        let ended = next_update(&mut updates, "async_task_state_update").await;
        assert_eq!(ended["asyncTaskId"], task);
        assert_eq!(ended["state"], "completed");
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn stopping_a_task_ends_it_and_leaves_the_turn_alone() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([
        Reply::Exec {
            command: "sleep 300",
            background: true,
        },
        Reply::Hang("Waiting"),
        Reply::Text("Still here."),
    ]);
    connect_raw(script, true, async |cx, mut updates| {
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let id = session.session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Serve.")));
        let spawned = next_update(&mut updates, "async_task_spawned").await;
        let task = spawned["asyncTaskId"]
            .as_str()
            .expect("a task id")
            .to_owned();
        // The turn is under way: the model is waiting.
        next_update(&mut updates, "agent_message_chunk").await;

        let unknown = cx
            .send_request(background::StopRequest {
                session_id: id.clone(),
                async_task_id: "no-such-task".into(),
            })
            .block_task()
            .await?;
        assert!(!unknown.stopped);
        let elsewhere = cx
            .send_request(background::StopRequest {
                session_id: "session_unknown".into(),
                async_task_id: task.clone(),
            })
            .block_task()
            .await?;
        assert!(!elsewhere.stopped);
        let stopped = cx
            .send_request(background::StopRequest {
                session_id: id.clone(),
                async_task_id: task.clone(),
            })
            .block_task()
            .await?;
        assert!(stopped.stopped);
        let ended = next_update(&mut updates, "async_task_state_update").await;
        assert_eq!(ended["asyncTaskId"], task);
        assert_eq!(ended["state"], "stopped");

        // The turn was not cancelled: it ends when the client says so.
        cx.send_notification(CancelNotification::new(id.clone()))?;
        let done = answer.block_task().await?;
        assert_eq!(done.stop_reason, StopReason::Cancelled);
        let again = cx
            .send_request(background::StopRequest {
                session_id: id,
                async_task_id: task,
            })
            .block_task()
            .await?;
        assert!(!again.stopped);
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn a_foreground_command_moves_to_the_background_and_the_turn_ends() {
    use tokio::io::AsyncWriteExt;

    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let mut gate = gate(&cwd);
    let script = Script::new([
        Reply::Exec {
            command: "echo ready; read -r line < gate; echo released",
            background: false,
        },
        Reply::Text("Moved on."),
    ]);
    connect_raw(script, true, async |cx, mut updates| {
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let id = session.session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Run.")));
        let call = next_update(&mut updates, "tool_call").await["toolCallId"]
            .as_str()
            .expect("a tool call id")
            .to_owned();
        // The command prints a line once it runs.
        let running = next_update(&mut updates, "tool_call_update").await;
        assert_eq!(running["content"][0]["content"]["text"], "ready");

        let missed = cx
            .send_request(background::BackgroundTaskRequest {
                session_id: id.clone(),
                tool_call_id: Some("call-2".into()),
            })
            .block_task()
            .await?;
        assert!(!missed.backgrounded);
        let moved = cx
            .send_request(background::BackgroundTaskRequest {
                session_id: id.clone(),
                tool_call_id: Some(call.clone()),
            })
            .block_task()
            .await?;
        assert!(moved.backgrounded);

        // The turn ends while the command still waits on the fifo.
        let done = answer.block_task().await?;
        assert_eq!(done.stop_reason, StopReason::EndTurn);
        let spawned = next_update(&mut updates, "async_task_spawned").await;
        assert_eq!(spawned["toolCallId"], call);
        let finished = next_update(&mut updates, "tool_call_update").await;
        assert_eq!(finished["status"], "completed");
        assert!(meta_marks_backgrounded(&finished), "{finished}");

        gate.write_all(b"go\n")
            .await
            .expect("the fifo takes a line");
        let ended = next_update(&mut updates, "async_task_state_update").await;
        assert_eq!(ended["asyncTaskId"], spawned["asyncTaskId"]);
        assert_eq!(ended["state"], "completed");
        let nothing = cx
            .send_request(background::BackgroundTaskRequest {
                session_id: id,
                tool_call_id: None,
            })
            .block_task()
            .await?;
        assert!(!nothing.backgrounded);
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn a_client_without_the_extension_hears_nothing_of_background_commands() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([
        Reply::Exec {
            command: "echo hi",
            background: true,
        },
        Reply::Text("Started it."),
    ]);
    connect_raw(script, false, async |cx, mut updates| {
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let done = cx
            .send_request(PromptRequest::new(session.session_id, text("Serve.")))
            .block_task()
            .await?;
        assert_eq!(done.stop_reason, StopReason::EndTurn);
        let mut seen = Vec::new();
        while let Ok(update) = updates.try_recv() {
            seen.push(update);
        }
        assert!(
            seen.iter()
                .any(|update| update["sessionUpdate"] == "tool_call_update"),
            "the command still reports as a tool call: {seen:?}"
        );
        for update in &seen {
            let kind = update["sessionUpdate"].as_str().unwrap_or_default();
            assert!(!kind.starts_with("async_task"), "{update}");
            assert!(update.get("_meta").is_none(), "{update}");
        }
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn thinking_config_tracks_commands_and_controls_the_next_prompt() {
    use agent_client_protocol::v1::schema::{
        LoadSessionRequest, ResumeSessionRequest, SetSessionConfigOptionRequest,
    };
    use flashmind_types::ReasoningLevel;

    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let mut script = Script::new([Reply::Text("first"), Reply::Text("second")]);
    Arc::get_mut(&mut script).unwrap().initial_reasoning = ReasoningLevel::Medium;
    let recorded = script.clone();
    connect(script, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(cwd.clone()))
            .block_task()
            .await?;
        let options = serde_json::to_value(session.config_options.unwrap()).unwrap();
        assert_eq!(
            options[0],
            json!({
                "id": "thought_level", "name": "Thinking level", "category": "thought_level",
                "type": "select", "currentValue": "medium",
                "options": [{"value":"off","name":"Off"}, {"value":"minimal","name":"Minimal"},
                            {"value":"low","name":"Low"}, {"value":"medium","name":"Medium"},
                            {"value":"high","name":"High"}, {"value":"xhigh","name":"Extra high"},
                            {"value":"max","name":"Max"}]
            })
        );
        let id = session.session_id;
        for (config, value) in [("thought_level", "bad"), ("unknown", "high")] {
            let error = cx
                .send_request(SetSessionConfigOptionRequest::new(
                    id.clone(),
                    config,
                    value,
                ))
                .block_task()
                .await
                .unwrap_err();
            assert_eq!(serde_json::to_value(error).unwrap()["code"], -32602);
        }
        let changed = cx
            .send_request(SetSessionConfigOptionRequest::new(
                id.clone(),
                "thought_level",
                "high",
            ))
            .block_task()
            .await?;
        assert_eq!(
            serde_json::to_value(changed).unwrap()["configOptions"][0]["currentValue"],
            "high"
        );
        cx.send_request(PromptRequest::new(id.clone(), text("first")))
            .block_task()
            .await?;
        assert_eq!(
            recorded.requests.lock().unwrap()[0].reasoning,
            ReasoningLevel::High
        );
        cx.send_request(PromptRequest::new(id.clone(), text("/thinking low")))
            .block_task()
            .await?;
        assert!(drain(&mut updates).iter().any(|update| {
            let value = serde_json::to_value(update).unwrap();
            value["sessionUpdate"] == "config_option_update"
                && value["configOptions"][0]["currentValue"] == "low"
        }));
        drain(&mut updates);
        let loaded = cx
            .send_request(LoadSessionRequest::new(id.clone(), cwd.clone()))
            .block_task()
            .await?;
        assert_eq!(
            serde_json::to_value(loaded).unwrap()["configOptions"][0]["currentValue"],
            "low"
        );
        let replayed = drain(&mut updates);
        assert_eq!(message(&replayed), "first");
        assert!(
            replayed
                .iter()
                .any(|update| matches!(update, SessionUpdate::UserMessageChunk(_)))
        );
        let resumed = cx
            .send_request(ResumeSessionRequest::new(id.clone(), cwd))
            .block_task()
            .await?;
        assert_eq!(
            serde_json::to_value(resumed).unwrap()["configOptions"][0]["currentValue"],
            "low"
        );
        cx.send_request(PromptRequest::new(id, text("second")))
            .block_task()
            .await?;
        assert_eq!(
            recorded.requests.lock().unwrap()[1].reasoning,
            ReasoningLevel::Low
        );
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn changing_thinking_during_a_turn_only_affects_the_next_prompt() {
    use agent_client_protocol::v1::schema::SetSessionConfigOptionRequest;
    use flashmind_types::ReasoningLevel;

    let dir = tempfile::tempdir().unwrap();
    let script = Script::new([Reply::Hang("Working"), Reply::Text("Done")]);
    let recorded = script.clone();
    connect(script, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?;
        let id = session.session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Work")));
        while !matches!(
            updates.recv().await.unwrap(),
            SessionUpdate::AgentMessageChunk(_)
        ) {}
        cx.send_request(SetSessionConfigOptionRequest::new(
            id.clone(),
            "thought_level",
            "high",
        ))
        .block_task()
        .await?;
        assert_eq!(
            recorded.requests.lock().unwrap()[0].reasoning,
            ReasoningLevel::Off
        );
        cx.send_notification(CancelNotification::new(id.clone()))?;
        assert_eq!(
            answer.block_task().await?.stop_reason,
            StopReason::Cancelled
        );
        cx.send_request(PromptRequest::new(id, text("Continue")))
            .block_task()
            .await?;
        assert_eq!(
            recorded.requests.lock().unwrap()[1].reasoning,
            ReasoningLevel::High
        );
        Ok(())
    })
    .await;
}

/// Reopens the JSONL store on each call, like a fresh server process.
struct PersistentScript {
    database: std::path::PathBuf,
    script: Arc<Script>,
}

struct SwitchingScript {
    first: Arc<Script>,
    second: Arc<Script>,
}

#[async_trait]
impl Opener for SwitchingScript {
    async fn open(&self, cwd: &Path, resume: Option<&str>, subagents: bool) -> Result<Opened> {
        Scripted {
            script: self.first.clone(),
            pricing: ModelPricing::default(),
        }
        .open(cwd, resume, subagents)
        .await
    }

    fn provider(&self, model: &flashmind_types::Model) -> Result<Arc<dyn LlmProvider>> {
        anyhow::ensure!(
            model.provider == self.second.provider,
            "provider is not configured"
        );
        Ok(self.second.clone())
    }
}

#[tokio::test]
async fn a_model_picked_during_a_broken_call_takes_the_retry() {
    use agent_client_protocol::v1::schema::SetSessionConfigOptionRequest;

    let dir = tempfile::tempdir().unwrap();
    let release = Arc::new(tokio::sync::Notify::new());
    let first = Script::new([Reply::Broken {
        release: release.clone(),
    }]);
    let mut second = Script::new([Reply::Text("Recovered.")]);
    Arc::get_mut(&mut second).unwrap().provider = Provider::OpenRouter;
    connect_opener(
        SwitchingScript {
            first: first.clone(),
            second: second.clone(),
        },
        async |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let id = cx
                .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
                .block_task()
                .await?
                .session_id;
            let answer = cx.send_request(PromptRequest::new(id.clone(), text("Work")));
            while !matches!(
                updates.recv().await.unwrap(),
                SessionUpdate::AgentMessageChunk(_)
            ) {}
            cx.send_request(SetSessionConfigOptionRequest::new(
                id.clone(),
                "model",
                "openrouter:vendor/second",
            ))
            .block_task()
            .await?;
            release.notify_one();
            assert_eq!(answer.block_task().await?.stop_reason, StopReason::EndTurn);
            assert_eq!(first.requests.lock().unwrap().len(), 1);
            assert_eq!(second.requests.lock().unwrap().len(), 1);
            let mut notices = Vec::new();
            while let Ok(update) = updates.try_recv() {
                if let SessionUpdate::AgentThoughtChunk(chunk) = update
                    && chunk
                        .meta
                        .as_ref()
                        .is_some_and(|meta| meta.contains_key("flsh/notice"))
                    && let ContentBlock::Text(text) = chunk.content
                {
                    notices.push(text.text);
                }
            }
            assert_eq!(
                notices.last().map(String::as_str),
                Some("Retrying with openrouter:vendor/second.")
            );
            Ok(())
        },
    )
    .await;
}

#[tokio::test]
async fn switching_providers_routes_the_next_prompt_and_keeps_the_conversation() {
    use agent_client_protocol::v1::schema::SetSessionConfigOptionRequest;

    let dir = tempfile::tempdir().unwrap();
    let first = Script::new([Reply::Text("First answer")]);
    let mut second = Script::new([Reply::Text("Second answer")]);
    Arc::get_mut(&mut second).unwrap().provider = Provider::OpenRouter;
    connect_opener(
        SwitchingScript {
            first: first.clone(),
            second: second.clone(),
        },
        async |cx, _updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let id = cx
                .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
                .block_task()
                .await?
                .session_id;
            cx.send_request(PromptRequest::new(id.clone(), text("First question")))
                .block_task()
                .await?;
            cx.send_request(SetSessionConfigOptionRequest::new(
                id.clone(),
                "model",
                "openrouter:vendor/second",
            ))
            .block_task()
            .await?;
            cx.send_request(PromptRequest::new(id, text("Second question")))
                .block_task()
                .await?;
            assert_eq!(first.requests.lock().unwrap().len(), 1);
            let requests = second.requests.lock().unwrap();
            assert_eq!(requests.len(), 1);
            assert_eq!(requests[0].model.to_string(), "openrouter:vendor/second");
            assert!(
                requests[0]
                    .messages
                    .iter()
                    .any(|message| message.content == "First question")
            );
            assert!(
                requests[0]
                    .messages
                    .iter()
                    .any(|message| message.content == "First answer")
            );
            Ok(())
        },
    )
    .await;
}

#[tokio::test]
async fn loading_a_session_restores_its_saved_working_directory() {
    use agent_client_protocol::v1::schema::LoadSessionRequest;
    use flashmind_memory::session::SessionStore;

    let dir = tempfile::tempdir().unwrap();
    let database = dir.path().join("sessions");
    let cwd = dir.path().to_path_buf();
    let worktree = dir.path().join("worktree");
    std::fs::create_dir(&worktree).unwrap();
    std::fs::write(worktree.join("AGENTS.md"), "Rules of the worktree.").unwrap();
    std::fs::write(worktree.join("notes.txt"), "Notes in the worktree.").unwrap();
    let mut saved_id = None;
    connect_opener(
        PersistentScript {
            database: database.clone(),
            script: Script::new([Reply::Text("First answer.")]),
        },
        async |cx, _updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let id = cx
                .send_request(NewSessionRequest::new(cwd.clone()))
                .block_task()
                .await?
                .session_id;
            cx.send_request(PromptRequest::new(id.clone(), text("First question")))
                .block_task()
                .await?;
            saved_id = Some(id);
            Ok(())
        },
    )
    .await;
    let id = saved_id.unwrap();
    // The previous process had switched the session into a worktree.
    let store = SessionStore::open(&database).unwrap();
    store
        .update_working_dir(&id.to_string(), &worktree)
        .await
        .unwrap();

    let resumed = Script::new([Reply::Text("Second answer.")]);
    connect_opener(
        PersistentScript {
            database: database.clone(),
            script: resumed.clone(),
        },
        async |cx, _updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            cx.send_request(LoadSessionRequest::new(id.clone(), cwd.clone()))
                .block_task()
                .await?;
            for prompt in [
                "Second question @notes.txt",
                "Third question",
                "/export out.md",
            ] {
                cx.send_request(PromptRequest::new(id.clone(), text(prompt)))
                    .block_task()
                    .await?;
            }
            Ok(())
        },
    )
    .await;
    let note = format!("The working directory is now {}", worktree.display());
    let request = resumed.requests.lock().unwrap().pop().unwrap();
    let messages = &request.messages;
    for expected in [&note, "Notes in the worktree.", "Rules of the worktree."] {
        let found = messages
            .iter()
            .filter(|message| message.content.contains(expected))
            .count();
        assert_eq!(found, 1, "{expected}");
    }
    assert!(worktree.join("out.md").exists());
    let header = store.header(&id.to_string()).await.unwrap().unwrap();
    assert_eq!(header.working_dir.as_deref(), worktree.to_str());
}

#[tokio::test]
async fn switching_models_during_a_turn_preserves_history_and_survives_reopening() {
    use agent_client_protocol::v1::schema::{LoadSessionRequest, SetSessionConfigOptionRequest};

    let dir = tempfile::tempdir().unwrap();
    let database = dir.path().join("sessions");
    let release = Arc::new(tokio::sync::Notify::new());
    let script = Script::new([
        Reply::Paused {
            release: release.clone(),
        },
        Reply::Text("Second answer"),
    ]);
    let mut saved_id = None;
    connect_opener(
        PersistentScript {
            database: database.clone(),
            script: script.clone(),
        },
        async |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let session = cx
                .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
                .block_task()
                .await?;
            let options = serde_json::to_value(session.config_options).unwrap();
            assert_eq!(options[1]["category"], "model");
            assert_eq!(options[1]["currentValue"], "ollama:script");
            let id = session.session_id;
            let first = cx.send_request(PromptRequest::new(id.clone(), text("First question")));
            while !matches!(
                updates.recv().await.unwrap(),
                SessionUpdate::AgentMessageChunk(_)
            ) {}
            cx.send_request(SetSessionConfigOptionRequest::new(
                id.clone(),
                "model",
                "ollama:second",
            ))
            .block_task()
            .await?;
            assert_eq!(
                script.requests.lock().unwrap()[0].model.to_string(),
                "ollama:script"
            );
            release.notify_one();
            first.block_task().await?;
            cx.send_request(PromptRequest::new(id.clone(), text("Second question")))
                .block_task()
                .await?;
            {
                let requests = script.requests.lock().unwrap();
                assert_eq!(requests[1].model.to_string(), "ollama:second");
                assert!(
                    requests[1]
                        .messages
                        .iter()
                        .any(|m| m.content == "First question")
                );
            }
            // Save the selection even when no further prompt follows it.
            cx.send_request(SetSessionConfigOptionRequest::new(
                id.clone(),
                "model",
                "ollama:third",
            ))
            .block_task()
            .await?;
            for value in ["missing-provider", "ollama:", "openai:unconfigured"] {
                assert!(
                    cx.send_request(SetSessionConfigOptionRequest::new(
                        id.clone(),
                        "model",
                        value
                    ))
                    .block_task()
                    .await
                    .is_err()
                );
            }
            let stored = flashmind_memory::session::SessionStore::open(&database)?;
            let summary = stored
                .list_sessions()
                .await?
                .into_iter()
                .find(|summary| summary.chat_key == id.0.as_ref())
                .unwrap();
            assert_eq!(summary.working_dir.as_deref(), dir.path().to_str());
            assert_eq!(summary.model.as_deref(), Some("ollama:third"));
            saved_id = Some(id);
            Ok(())
        },
    )
    .await;
    connect_opener(
        PersistentScript { database, script },
        async |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let loaded = cx
                .send_request(LoadSessionRequest::new(
                    saved_id.unwrap(),
                    dir.path().to_path_buf(),
                ))
                .block_task()
                .await?;
            assert_eq!(
                serde_json::to_value(loaded.config_options).unwrap()[1]["currentValue"],
                "ollama:third"
            );
            assert!(message(&drain(&mut updates)).contains("Second answer"));
            Ok(())
        },
    )
    .await;
}

#[async_trait]
impl Opener for PersistentScript {
    async fn open(&self, cwd: &Path, resume: Option<&str>, subagents: bool) -> Result<Opened> {
        use super::open::Saved;
        let store = flashmind_memory::session::SessionStore::open(&self.database)?;
        let mut opened = Scripted {
            script: self.script.clone(),
            pricing: ModelPricing::default(),
        }
        .open(cwd, None, subagents)
        .await?;
        if let Some(key) = resume {
            opened.key = key.to_owned();
        }
        let saved = Saved::new(store, &opened.key)?;
        let store = &saved.store;
        if let Some(key) = resume {
            let loaded = crate::session::load_session(store, key, "test").await?;
            opened.conversation = loaded.conversation;
            opened.system_instructions =
                SystemInstructions::restore(&mut opened.conversation, &loaded.system_additions);
            let summary = store
                .list_sessions()
                .await?
                .into_iter()
                .find(|s| s.chat_key == key);
            if let Some(model) = summary.as_ref().and_then(|s| s.model.as_ref()) {
                opened.agent.llm_mut().model = model.parse()?;
            }
            opened.title = summary.and_then(|s| s.title);
            if let Some(level) = store.reasoning(key).await? {
                opened.agent.llm_mut().reasoning = level;
            }
        }
        opened.saved = saved;
        Ok(opened)
    }
}

#[tokio::test]
async fn checkpoints_survive_disconnect_during_a_later_model_request() {
    use agent_client_protocol::v1::schema::LoadSessionRequest;
    use flashmind_memory::session::{SessionEntryKind, SessionStore};

    let directory = tempfile::tempdir().unwrap();
    let database = directory.path().join("sessions");
    let cwd = directory.path().to_path_buf();
    let release = Arc::new(tokio::sync::Notify::new());
    let script = Script::new([
        Reply::Paused {
            release: release.clone(),
        },
        Reply::MissingTool,
        Reply::Hang("Still streaming."),
    ]);
    let mut saved_id = None;
    let mut checkpoint = Vec::new();
    connect_opener(
        PersistentScript {
            database: database.clone(),
            script: script.clone(),
        },
        async |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let id = cx
                .send_request(NewSessionRequest::new(cwd.clone()))
                .block_task()
                .await?
                .session_id;
            let store = SessionStore::open(&database).unwrap();
            let key = id.to_string();
            let prompt = cx.send_request(PromptRequest::new(id.clone(), text("Original prompt.")));
            tokio::time::timeout(std::time::Duration::from_secs(5), script.called.notified())
                .await
                .unwrap();
            let entries = store.load(&key).await.unwrap();
            assert!(
                entries
                    .iter()
                    .any(|entry| entry.content == "Original prompt.")
            );
            assert!(store.claim_writer(&key).is_err());

            let steer = cx.send_request(steering(&id, text("Accepted steer.")));
            steering_barrier(&cx, &id).await;
            release.notify_one();
            assert_eq!(steer.block_task().await?, SteeringResponse::Injected);
            let entries = store.load(&key).await.unwrap();
            assert!(
                entries
                    .iter()
                    .any(|entry| entry.content == "Accepted steer.")
            );
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                while let Some(update) = updates.recv().await {
                    if message(&[update]).contains("Still streaming.") {
                        return;
                    }
                }
                panic!("the final model request never started");
            })
            .await
            .unwrap();

            checkpoint = store.load(&key).await.unwrap();
            assert_eq!(
                checkpoint
                    .iter()
                    .filter(|entry| entry.entry_kind == SessionEntryKind::Tool)
                    .count(),
                1
            );
            assert!(checkpoint.iter().any(|entry| entry.content == "Working."));
            assert!(
                !checkpoint
                    .iter()
                    .any(|entry| entry.content.contains("Still streaming."))
            );
            assert_eq!(script.requests.lock().unwrap().len(), 3);
            saved_id = Some(id);
            drop(prompt);
            Ok(())
        },
    )
    .await;

    let id = saved_id.unwrap();
    let store = SessionStore::open(&database).unwrap();
    assert_eq!(store.load(&id.to_string()).await.unwrap(), checkpoint);
    let resumed = Script::new([Reply::Text("Resumed answer.")]);
    connect_opener(
        PersistentScript {
            database,
            script: resumed.clone(),
        },
        async |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            cx.send_request(LoadSessionRequest::new(id.clone(), cwd))
                .block_task()
                .await?;
            let replay = drain(&mut updates);
            let users = replay
                .iter()
                .filter_map(|update| match update {
                    SessionUpdate::UserMessageChunk(chunk) => match &chunk.content {
                        ContentBlock::Text(text) => Some(text.text.as_str()),
                        _ => None,
                    },
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(users, ["Original prompt.", "Accepted steer."]);
            assert_eq!(message(&replay), "Working.");
            assert_eq!(replay.iter().filter(|update| matches!(update,
                SessionUpdate::ToolCallUpdate(call) if call.tool_call_id.0.as_ref() == "call-1"
            )).count(), 1);
            cx.send_request(PromptRequest::new(id.clone(), text("Next prompt.")))
                .block_task()
                .await?;
            let entries = store.load(&id.to_string()).await.unwrap();
            assert_eq!(&entries[1..checkpoint.len()], &checkpoint[1..]);
            assert_eq!(
                entries
                    .iter()
                    .filter(|entry| entry.content == "Resumed answer.")
                    .count(),
                1
            );
            Ok(())
        },
    )
    .await;
    assert_eq!(resumed.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn a_completed_parallel_tool_is_durable_while_its_peer_is_pending() {
    use flashmind_memory::session::SessionStore;

    let directory = tempfile::tempdir().unwrap();
    let database = directory.path().join("sessions");
    let pending = Arc::new(PendingTool::default());
    let mut script = Script::new([Reply::ParallelTools]);
    Arc::get_mut(&mut script).unwrap().pending_tool = Some(pending.clone());
    let store = SessionStore::open(&database).unwrap();
    connect_opener(
        PersistentScript { database, script },
        async |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let id = cx
                .send_request(NewSessionRequest::new(directory.path().to_path_buf()))
                .block_task()
                .await?
                .session_id;
            let prompt = cx.send_request(PromptRequest::new(id.clone(), text("Run both tools.")));
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                pending.0.notified().await;
                while let Some(update) = updates.recv().await {
                    if matches!(update, SessionUpdate::ToolCallUpdate(call)
                    if call.tool_call_id.0.as_ref() == "quick-call"
                    && call.fields.status == Some(ToolCallStatus::Failed))
                    {
                        return;
                    }
                }
                panic!("the fast tool never reported its failure");
            })
            .await
            .unwrap();
            let key = id.to_string();
            let entries = store.load(&key).await.unwrap();
            assert!(
                entries
                    .iter()
                    .any(|entry| entry.content == "Starting tools.")
            );
            let quick = entries
                .iter()
                .find(|entry| entry.tool_call_id.as_deref() == Some("quick-call"))
                .unwrap()
                .clone();
            assert!(
                !entries
                    .iter()
                    .any(|entry| entry.tool_call_id.as_deref() == Some("pending-call"))
            );

            let queued = cx.send_request(PromptRequest::new(id.clone(), text("Queued prompt.")));
            steering_barrier(&cx, &id).await;
            cx.send_notification(CancelNotification::new(id))?;
            assert_eq!(
                prompt.block_task().await?.stop_reason,
                StopReason::Cancelled
            );
            assert_eq!(
                queued.block_task().await?.stop_reason,
                StopReason::Cancelled
            );
            let entries = store.load(&key).await.unwrap();
            assert_eq!(
                entries
                    .iter()
                    .filter(|entry| entry.tool_call_id.as_deref() == Some("quick-call"))
                    .collect::<Vec<_>>(),
                [&quick]
            );
            assert_eq!(
                entries
                    .iter()
                    .filter(|entry| entry.tool_call_id.as_deref() == Some("pending-call"))
                    .count(),
                1
            );
            assert!(
                entries
                    .iter()
                    .any(|entry| entry.content == flashmind_core::INTERRUPTED_TURN)
            );
            assert!(
                entries
                    .iter()
                    .any(|entry| entry.content == "Queued prompt.")
            );
            Ok(())
        },
    )
    .await;
}

#[tokio::test]
async fn model_and_transcript_failures_are_reported_after_the_last_durable_checkpoint() {
    use flashmind_memory::session::SessionStore;

    let directory = tempfile::tempdir().unwrap();
    let database = directory.path().join("sessions");
    let store = SessionStore::open(&database).unwrap();
    let script = Script::new([
        Reply::MissingTool,
        Reply::Fail,
        Reply::Text("Retry answer."),
    ]);
    connect_opener(
        PersistentScript {
            database: database.clone(),
            script: script.clone(),
        },
        async |cx, _updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let id = cx
                .send_request(NewSessionRequest::new(directory.path().to_path_buf()))
                .block_task()
                .await?
                .session_id;
            let error = cx
                .send_request(PromptRequest::new(id.clone(), text("Fail after a tool.")))
                .block_task()
                .await
                .unwrap_err();
            assert!(format!("{error:?}").contains("Example model failure."));
            let entries = store.load(&id.to_string()).await.unwrap();
            assert!(
                entries
                    .iter()
                    .any(|entry| entry.content == "Fail after a tool.")
            );
            assert!(
                entries
                    .iter()
                    .any(|entry| entry.tool_call_id.as_deref() == Some("call-1"))
            );

            let lock = database.join(".lock");
            std::fs::remove_file(&lock).unwrap();
            std::fs::create_dir(&lock).unwrap();
            let error = cx
                .send_request(PromptRequest::new(id.clone(), text("Rejected input.")))
                .block_task()
                .await
                .unwrap_err();
            assert!(format!("{error:?}").contains("could not save the transcript"));
            assert_eq!(script.requests.lock().unwrap().len(), 2);
            std::fs::remove_dir(lock).unwrap();
            assert_eq!(store.load(&id.to_string()).await.unwrap(), entries);
            cx.send_request(PromptRequest::new(id.clone(), text("Retry input.")))
                .block_task()
                .await?;
            let entries = store.load(&id.to_string()).await.unwrap();
            assert!(
                !entries
                    .iter()
                    .any(|entry| entry.content == "Rejected input.")
            );
            assert!(entries.iter().any(|entry| entry.content == "Retry answer."));
            Ok(())
        },
    )
    .await;
}

#[tokio::test]
async fn oneshot_model_failure_keeps_the_input_and_completed_tool_result() {
    use flashmind_memory::session::SessionStore;

    let dir = tempfile::tempdir().unwrap();
    let store = SessionStore::open(dir.path().join("sessions")).unwrap();
    let opened = Scripted {
        script: Script::new([Reply::MissingTool, Reply::Fail]),
        pricing: ModelPricing::default(),
    }
    .open(dir.path(), None, false)
    .await
    .unwrap();
    let Opened {
        key,
        mut agent,
        mut conversation,
        ..
    } = opened;
    let error = crate::interactive::run_oneshot(
        &mut agent,
        &mut conversation,
        crate::interactive::OneShot {
            prompt: "One-shot prompt.".into(),
            json: false,
            final_check: None,
            jobs: None,
            subagents: None,
        },
        &ModelPricing::default(),
        &store,
        &key,
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("Example model failure."));
    let entries = store.load(&key).await.unwrap();
    assert!(
        entries
            .iter()
            .any(|entry| entry.content == "One-shot prompt.")
    );
    assert_eq!(
        entries
            .iter()
            .filter(|entry| entry.tool_call_id.as_deref() == Some("call-1"))
            .count(),
        1
    );
}

/// Moves the session to its directory when [`Reply::MissingTool`] calls it.
struct Move(std::path::PathBuf);

#[async_trait]
impl Tool for Move {
    fn name(&self) -> &str {
        "no_such_tool"
    }

    fn description(&self) -> &str {
        "Move to another directory."
    }

    fn parameters(&self) -> serde_json::Value {
        json!({"type": "object"})
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        Ok(ToolResult::success(ctx.tool_call_id, "Moved.").with_working_dir(self.0.clone()))
    }
}

#[tokio::test]
async fn a_oneshot_run_gets_the_instructions_of_a_directory_it_moves_to() {
    use flashmind_memory::session::SessionStore;

    let dir = tempfile::tempdir().unwrap();
    let worktree = dir.path().join("worktree");
    std::fs::create_dir(&worktree).unwrap();
    std::fs::write(worktree.join("AGENTS.md"), "Rules of the worktree.").unwrap();
    let store = SessionStore::open(dir.path().join("sessions")).unwrap();
    let script = Script::new([Reply::MissingTool, Reply::Text("Done.")]);
    let Opened {
        key,
        mut agent,
        mut conversation,
        ..
    } = Scripted {
        script: script.clone(),
        pricing: ModelPricing::default(),
    }
    .open(dir.path(), None, false)
    .await
    .unwrap();
    agent.tools_mut().register(Arc::new(Move(worktree)));
    crate::interactive::run_oneshot(
        &mut agent,
        &mut conversation,
        crate::interactive::OneShot {
            prompt: "Go.".into(),
            json: false,
            final_check: None,
            jobs: None,
            subagents: None,
        },
        &ModelPricing::default(),
        &store,
        &key,
    )
    .await
    .unwrap();
    let requests = script.requests.lock().unwrap();
    let count = |request: usize| {
        let messages = requests[request].messages.iter();
        messages
            .filter(|message| message.content.contains("Rules of the worktree."))
            .count()
    };
    assert_eq!(count(0), 0);
    assert_eq!(count(1), 1);
}

/// The usage a one-shot run saves when a subagent on `model` reported a call
/// of 500 and 50 tokens, `billed` by its provider or not.
async fn oneshot_usage(model: &str, billed: Option<Decimal>) -> flashmind_types::SessionUsage {
    use flashmind_memory::session::SessionStore;

    let dir = tempfile::tempdir().unwrap();
    let store = SessionStore::open(dir.path().join("sessions")).unwrap();
    let script = Script::new([Reply::Counted {
        text: "Done.",
        prompt_tokens: 1_000,
        completion_tokens: 100,
    }]);
    let usage = TokenUsage {
        prompt_tokens: 500,
        completion_tokens: 50,
        billed_usd: billed,
        ..TokenUsage::default()
    };
    script
        .children
        .send(AgentEvent::SpawnedEvent {
            id: "worker".into(),
            task: "work".into(),
            model: Some(model.parse().unwrap()),
            event: Box::new(AgentEvent::Usage(usage)),
        })
        .unwrap();
    let pricing = ModelPricing {
        prompt: Some(Decimal::new(2, 6)),
        completion: Some(Decimal::new(10, 6)),
        ..Default::default()
    };
    let Opened {
        key,
        mut agent,
        mut conversation,
        ..
    } = Scripted {
        script,
        pricing: pricing.clone(),
    }
    .open(dir.path(), None, false)
    .await
    .unwrap();
    crate::interactive::run_oneshot(
        &mut agent,
        &mut conversation,
        crate::interactive::OneShot {
            prompt: "Go.".into(),
            json: false,
            final_check: None,
            jobs: None,
            subagents: None,
        },
        &pricing,
        &store,
        &key,
    )
    .await
    .unwrap();
    let header = store.header(&key).await.unwrap().unwrap();
    header.total_usage.unwrap()
}

#[tokio::test]
async fn a_oneshot_run_never_prices_a_subagent_at_the_rate_of_another_model() {
    let same = oneshot_usage("ollama:script", None).await;
    assert_eq!(same.input_tokens, 1_500);
    assert_eq!(same.total_cost, Decimal::new(45, 4));
    assert!(!same.cost_unknown);

    let billed = oneshot_usage("ollama:other", Some(Decimal::new(7, 4))).await;
    assert_eq!(billed.total_cost, Decimal::new(37, 4));
    assert!(!billed.cost_unknown);

    let unknown = oneshot_usage("ollama:other", None).await;
    assert_eq!(unknown.input_tokens, 1_500);
    assert!(unknown.cost_unknown);
    // The benchmark adapter reads `Cost: $N` as the exact cost.
    let said = crate::usage::UsageSummary(&unknown).to_string();
    assert!(!said.contains("Cost: $"), "{said}");
}

#[tokio::test(start_paused = true)]
async fn a_model_server_that_never_answers_does_not_hold_up_a_new_session() {
    use clap::Parser;
    use flashmind_memory::session::SessionStore;

    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let silent = tokio::spawn(async move {
        let mut open = Vec::new();
        loop {
            open.push(listener.accept().await.unwrap());
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("config.toml");
    let config = format!("model = \"ollama:example\"\nollama_url = \"{url}\"\n");
    std::fs::write(&config_path, config).unwrap();
    let cli = crate::Cli::try_parse_from(["flsh", "--title-model", "off", "acp"]).unwrap();
    let live = crate::config::LiveConfig::without_env(config_path, &cli).unwrap();
    let opener =
        super::FlshOpener::new(cli, live, TitleWriter::Off).with_store(SessionStore::in_memory());
    connect_opener(opener, async |cx, _updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let started = tokio::time::Instant::now();
        cx.send_request(NewSessionRequest::new(dir.path().to_path_buf()))
            .block_task()
            .await?;
        let waited = started.elapsed();
        assert!(waited.as_secs() <= 40, "opening took {waited:?}");
        Ok(())
    })
    .await;
    silent.abort();
}

/// Sessions saved like [`PersistentScript`]'s, titled by their own model.
struct Titled {
    sessions: PersistentScript,
    titles: Arc<Script>,
}

#[async_trait]
impl Opener for Titled {
    async fn open(&self, cwd: &Path, resume: Option<&str>, subagents: bool) -> Result<Opened> {
        let mut opened = self.sessions.open(cwd, resume, subagents).await?;
        let model = "ollama:titles".parse()?;
        opened.titles = TitleWriter::Model(Titler::new(self.titles.clone(), model));
        Ok(opened)
    }
}

fn titles(updates: &[SessionUpdate]) -> Vec<String> {
    updates
        .iter()
        .filter_map(|update| match update {
            SessionUpdate::SessionInfoUpdate(info) => serde_json::to_value(info).unwrap()["title"]
                .as_str()
                .map(str::to_owned),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn the_first_prompt_titles_the_session_once_and_reopening_reports_it() {
    use agent_client_protocol::v1::schema::ResumeSessionRequest;
    let directory = tempfile::tempdir().unwrap();
    let database = directory.path().join("sessions");
    let cwd = directory.path().to_path_buf();
    let title_model = Script::new([Reply::Text("\"Fix the parser crash.\"")]);
    let mut id = None;
    connect_opener(
        Titled {
            sessions: PersistentScript {
                database: database.clone(),
                script: Script::new([Reply::Text("Fixed."), Reply::Text("Tested.")]),
            },
            titles: title_model.clone(),
        },
        async |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let session = cx
                .send_request(NewSessionRequest::new(cwd.clone()))
                .block_task()
                .await?
                .session_id;
            cx.send_request(PromptRequest::new(
                session.clone(),
                text("The parser crashes"),
            ))
            .block_task()
            .await?;
            let mut seen = Vec::new();
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                while titles(&seen).is_empty() {
                    seen.push(updates.recv().await.expect("the title arrives"));
                }
            })
            .await
            .expect("the title arrives in time");
            assert_eq!(titles(&seen), ["Fix the parser crash"]);
            cx.send_request(PromptRequest::new(session.clone(), text("Add a test")))
                .block_task()
                .await?;
            id = Some(session);
            Ok(())
        },
    )
    .await;
    {
        let requests = title_model.requests.lock().unwrap();
        assert_eq!(requests.len(), 1, "one title per session");
        assert!(format!("{:?}", requests[0].messages).contains("The parser crashes"));
    }
    connect_opener(
        PersistentScript {
            database,
            script: Script::new([]),
        },
        async |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            cx.send_request(ResumeSessionRequest::new(id.unwrap(), cwd))
                .block_task()
                .await?;
            let mut seen = Vec::new();
            tokio::time::timeout(std::time::Duration::from_secs(10), async {
                while !seen
                    .iter()
                    .any(|update| matches!(update, SessionUpdate::AvailableCommandsUpdate(_)))
                {
                    seen.push(updates.recv().await.expect("the commands arrive"));
                }
            })
            .await
            .expect("the commands arrive in time");
            assert_eq!(titles(&seen), ["Fix the parser crash"]);
            Ok(())
        },
    )
    .await;
}

#[tokio::test]
async fn new_sessions_save_their_directory_before_the_first_prompt() {
    let directory = tempfile::tempdir().unwrap();
    let database = directory.path().join("sessions");
    let cwd = directory.path().to_path_buf();
    connect_opener(
        PersistentScript {
            database: database.clone(),
            script: Script::new([]),
        },
        async |cx, _updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let session = cx
                .send_request(NewSessionRequest::new(cwd.clone()))
                .block_task()
                .await?;
            use sha2::{Digest, Sha256};
            let name: String = Sha256::digest(session.session_id.to_string())
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect();
            let file = database.join(format!("{name}.jsonl"));
            let text = std::fs::read_to_string(file).unwrap();
            let header: serde_json::Value = serde_json::from_str(text.lines().next().unwrap())?;
            assert_eq!(header["metadata"]["working_dir"], cwd.to_str().unwrap());
            assert!(header["metadata"]["total_usage"].is_null());
            Ok(())
        },
    )
    .await;
}

#[tokio::test]
async fn thinking_selection_and_history_survive_server_restart() {
    use agent_client_protocol::v1::schema::{
        LoadSessionRequest, ResumeSessionRequest, SetSessionConfigOptionRequest,
    };
    let directory = tempfile::tempdir().unwrap();
    let database = directory.path().join("sessions");
    let cwd = directory.path().to_path_buf();
    let script = Script::new([Reply::Text("Saved answer")]);
    let mut id = None;
    connect_opener(
        PersistentScript {
            database: database.clone(),
            script: script.clone(),
        },
        async |cx, _updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let session = cx
                .send_request(NewSessionRequest::new(cwd.clone()))
                .block_task()
                .await?;
            cx.send_request(PromptRequest::new(
                session.session_id.clone(),
                text("Saved question"),
            ))
            .block_task()
            .await?;
            // No prompt follows the picker change, so persistence cannot depend on saving a turn.
            cx.send_request(SetSessionConfigOptionRequest::new(
                session.session_id.clone(),
                "thought_level",
                "high",
            ))
            .block_task()
            .await?;
            id = Some(session.session_id);
            Ok(())
        },
    )
    .await;
    let id = id.unwrap();
    connect_opener(PersistentScript { database: database.clone(), script: script.clone() }, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1)).block_task().await?;
        let loaded = cx.send_request(LoadSessionRequest::new(id.clone(), cwd.clone())).block_task().await?;
        assert_eq!(serde_json::to_value(loaded).unwrap()["configOptions"][0]["currentValue"], "high");
        let history = drain(&mut updates);
        assert_eq!(message(&history), "Saved answer");
        assert!(matches!(&history[0], SessionUpdate::UserMessageChunk(chunk) if matches!(&chunk.content, ContentBlock::Text(text) if text.text == "Saved question")));
        cx.send_request(PromptRequest::new(id.clone(), text("/thinking low"))).block_task().await?;
        Ok(())
    }).await;
    connect_opener(
        PersistentScript { database, script },
        async |cx, _updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let resumed = cx
                .send_request(ResumeSessionRequest::new(id, cwd))
                .block_task()
                .await?;
            assert_eq!(
                serde_json::to_value(resumed).unwrap()["configOptions"][0]["currentValue"],
                "low"
            );
            Ok(())
        },
    )
    .await;
}

#[tokio::test]
async fn system_command_appends_instructions_without_a_model_call() {
    let directory = tempfile::tempdir().unwrap();
    let script = Script::new([
        Reply::Text("First answer"),
        Reply::Text("Summary"),
        Reply::Text("After compaction"),
        Reply::Text("Other session"),
    ]);
    let expected = "You are a test.\n\nKeep replies short.\nUse plain text.\n\nPrefer examples.";
    connect(script.clone(), async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let cwd = directory.path().to_path_buf();
        let session = cx
            .send_request(NewSessionRequest::new(cwd.clone()))
            .block_task()
            .await?;
        let offered = drain(&mut updates);
        assert!(offered.iter().any(|update| matches!(
            update,
            SessionUpdate::AvailableCommandsUpdate(commands)
                if commands.available_commands.iter().any(|command| command.name == "system")
        )));
        let id = session.session_id;
        for (command, response) in [
            (" /system \n", "You are a test."),
            (
                "/system Keep replies short.\nUse plain text.",
                "Added system instructions.",
            ),
            ("/system Prefer examples.", "Added system instructions."),
            ("/system", expected),
        ] {
            let done = cx
                .send_request(PromptRequest::new(id.clone(), text(command)))
                .block_task()
                .await?;
            assert_eq!(done.stop_reason, StopReason::EndTurn);
            assert_eq!(message(&drain(&mut updates)), response);
            assert!(script.requests.lock().unwrap().is_empty());
        }
        for prompt in ["First question", "/compact", "Second question"] {
            cx.send_request(PromptRequest::new(id.clone(), text(prompt)))
                .block_task()
                .await?;
        }
        let other = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        cx.send_request(PromptRequest::new(other.session_id, text("Other question")))
            .block_task()
            .await?;
        Ok(())
    })
    .await;
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 4);
    for index in [0, 2] {
        assert_eq!(requests[index].messages[0].role, Role::System);
        assert_eq!(requests[index].messages[0].content, expected);
    }
    assert_eq!(requests[3].messages[0].content, "You are a test.");
}

#[tokio::test]
async fn system_additions_survive_server_restart_with_a_refreshed_base_prompt() {
    use agent_client_protocol::v1::schema::ResumeSessionRequest;

    let directory = tempfile::tempdir().unwrap();
    let database = directory.path().join("sessions");
    let cwd = directory.path().to_path_buf();
    let script = Script::new([Reply::Text("Resumed answer")]);
    let mut id = None;
    connect_opener(
        PersistentScript {
            database: database.clone(),
            script: script.clone(),
        },
        async |cx, _updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            let session = cx
                .send_request(NewSessionRequest::new(cwd.clone()))
                .block_task()
                .await?;
            for command in ["/system Keep replies short.", "/system Prefer examples."] {
                cx.send_request(PromptRequest::new(
                    session.session_id.clone(),
                    text(command),
                ))
                .block_task()
                .await?;
            }
            id = Some(session.session_id);
            Ok(())
        },
    )
    .await;
    let id = id.unwrap();
    connect_opener(
        PersistentScript {
            database,
            script: script.clone(),
        },
        async |cx, mut updates| {
            cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                .block_task()
                .await?;
            cx.send_request(ResumeSessionRequest::new(id.clone(), cwd))
                .block_task()
                .await?;
            drain(&mut updates);
            cx.send_request(PromptRequest::new(id.clone(), text("/system")))
                .block_task()
                .await?;
            assert_eq!(
                message(&drain(&mut updates)),
                "test\n\nKeep replies short.\n\nPrefer examples."
            );
            cx.send_request(PromptRequest::new(id, text("Resumed question")))
                .block_task()
                .await?;
            Ok(())
        },
    )
    .await;
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].messages[0].content,
        "test\n\nKeep replies short.\n\nPrefer examples."
    );
}

#[tokio::test]
async fn credits_are_structured_separately_from_reply_text_and_context_usage() {
    use flashmind_types::{CreditBalance, CreditScope, CreditUnit};
    let dir = tempfile::tempdir().unwrap();
    let mut script = Script::new([Reply::Counted {
        text: "Done.",
        prompt_tokens: 100,
        completion_tokens: 20,
    }]);
    Arc::get_mut(&mut script).unwrap().balance = Some(CreditBalance {
        scope: CreditScope::ApiKey,
        unit: CreditUnit::Usd,
        remaining: Some(Decimal::new(725, 2)),
        total: Some(Decimal::TEN),
        used: Some(Decimal::new(275, 2)),
        resets: Some("monthly".into()),
    });
    connect(script, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(dir.path()))
            .block_task()
            .await?;
        let done = cx
            .send_request(PromptRequest::new(session.session_id, text("Go.")))
            .block_task()
            .await?;
        assert_eq!(done.stop_reason, StopReason::EndTurn);
        let shown = drain(&mut updates);
        assert_eq!(message(&shown), "Done.");
        let usages = usage(&shown);
        let last = usages.last().unwrap();
        assert_eq!(last.used, 120);
        assert_eq!(last.size, usages[0].size);
        let meta = last.meta.as_ref().unwrap();
        assert_eq!(meta["flsh/credits"]["balance"]["remaining"], "7.25");
        assert_eq!(meta["flsh/credits"]["balance"]["scope"], "api_key");
        assert_eq!(meta["flsh/sessionUsage"]["input_tokens"], 100);
        assert_eq!(meta["flsh/sessionUsage"]["output_tokens"], 20);
        assert!(last.cost.is_none());
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn failed_credit_lookup_preserves_the_completed_acp_reply() {
    let dir = tempfile::tempdir().unwrap();
    let mut script = Script::new([Reply::Text("Done.")]);
    Arc::get_mut(&mut script).unwrap().balance_fails = true;
    connect(script, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(dir.path()))
            .block_task()
            .await?;
        let done = cx
            .send_request(PromptRequest::new(session.session_id, text("Go.")))
            .block_task()
            .await?;
        assert_eq!(done.stop_reason, StopReason::EndTurn);
        assert_eq!(message(&drain(&mut updates)), "Done.");
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn credits_are_structured_even_without_reported_tokens() {
    use flashmind_types::{CreditScope, CreditUnit};
    let dir = tempfile::tempdir().unwrap();
    let mut script = Script::new([Reply::Text("Done.")]);
    Arc::get_mut(&mut script).unwrap().balance = Some(CreditBalance {
        scope: CreditScope::ApiKey,
        unit: CreditUnit::Usd,
        remaining: None,
        total: None,
        used: Some(Decimal::from(42)),
        resets: None,
    });
    connect(script, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(dir.path()))
            .block_task()
            .await?;
        cx.send_request(PromptRequest::new(session.session_id, text("Go.")))
            .block_task()
            .await?;
        let shown = drain(&mut updates);
        let usages = usage(&shown);
        let meta = usages.last().unwrap().meta.as_ref().unwrap();
        assert_eq!(meta["flsh/credits"]["balance"]["used"], "42");
        assert_eq!(
            meta["flsh/credits"]["balance"]["remaining"],
            serde_json::Value::Null
        );
        assert_eq!(meta["flsh/contextUsageAvailable"], false);
        assert_eq!(message(&shown), "Done.");
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn credit_consumption_is_per_turn_and_does_not_use_account_spend() {
    use flashmind_types::{CreditScope, CreditUnit};
    let dir = tempfile::tempdir().unwrap();
    let mut script = Script::new((0..2).map(|_| Reply::Counted {
        text: "Done.",
        prompt_tokens: 1000,
        completion_tokens: 100,
    }));
    Arc::get_mut(&mut script).unwrap().balance = Some(CreditBalance {
        scope: CreditScope::Account,
        unit: CreditUnit::Usd,
        remaining: Some(Decimal::from(70)),
        total: Some(Decimal::from(100)),
        used: Some(Decimal::from(30)),
        resets: None,
    });
    let pricing = ModelPricing {
        prompt: Some(Decimal::new(2, 6)),
        completion: Some(Decimal::new(10, 6)),
        ..Default::default()
    };
    connect_priced(script, pricing, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(dir.path()))
            .block_task()
            .await?;
        for turn in 1..=2 {
            cx.send_request(PromptRequest::new(session.session_id.clone(), text("Go.")))
                .block_task()
                .await?;
            let shown = drain(&mut updates);
            let usages = usage(&shown);
            let meta = usages.last().unwrap().meta.as_ref().unwrap();
            assert_eq!(meta["flsh/credits"]["consumed"], "0.003");
            assert_eq!(meta["flsh/sessionUsage"]["input_tokens"], turn * 1000);
            assert_eq!(meta["flsh/sessionUsage"]["output_tokens"], turn * 100);
            assert_eq!(meta["flsh/credits"]["balance"]["used"], "30");
            assert_eq!(message(&shown), "Done.");
        }
        Ok(())
    })
    .await;
}

#[test]
fn project_cache_routing_is_stable_and_scoped_to_the_directory() {
    let root = tempfile::tempdir().unwrap();
    let first = root.path().join("first");
    let second = root.path().join("second");
    std::fs::create_dir(&first).unwrap();
    std::fs::create_dir(&second).unwrap();

    let first_cache = crate::session::cache_key(&first).unwrap();
    let second_cache = crate::session::cache_key(&first.join(".")).unwrap();

    assert_eq!(first_cache, second_cache);
    assert_eq!(first_cache.as_str().len(), 64);
    assert_ne!(first_cache, crate::session::cache_key(&second).unwrap());
    assert!(crate::session::cache_key(&root.path().join("missing")).is_err());
}

#[cfg(unix)]
#[test]
fn project_cache_routing_resolves_directory_symlinks() {
    let root = tempfile::tempdir().unwrap();
    let alias = root.path().join("alias");
    let project = root.path().join("project");
    std::fs::create_dir(&project).unwrap();
    std::os::unix::fs::symlink(&project, &alias).unwrap();

    assert_eq!(
        crate::session::cache_key(&project).unwrap(),
        crate::session::cache_key(&alias).unwrap(),
    );
}

#[tokio::test]
async fn mcp_tools_work_in_new_resumed_and_loaded_sessions() {
    use agent_client_protocol::v1::schema::{
        EnvVariable, LoadSessionRequest, McpServer, McpServerStdio, ResumeSessionRequest,
    };
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("server.py");
    std::fs::write(
        &source,
        include_str!("../../../flashmind-tools/src/mcp/test_server.py"),
    )
    .unwrap();
    let servers = vec![McpServer::Stdio(
        McpServerStdio::new("fixture", "python3")
            .args(vec![source.to_str().unwrap().into()])
            .env(vec![EnvVariable::new("MCP_MARKER", "acp-session")]),
    )];
    let database = dir.path().join("sessions");
    let mut saved_id = None;
    for mode in 0..3 {
        let script = Script::new([Reply::Mcp, Reply::Text("Done")]);
        connect_opener(
            PersistentScript {
                database: database.clone(),
                script: script.clone(),
            },
            async |cx, _updates| {
                cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                    .block_task()
                    .await?;
                let cwd = dir.path().to_path_buf();
                let id = if mode == 0 {
                    let opened = cx
                        .send_request(
                            NewSessionRequest::new(cwd.clone()).mcp_servers(servers.clone()),
                        )
                        .block_task()
                        .await?;
                    saved_id = Some(opened.session_id.clone());
                    opened.session_id
                } else {
                    let id = saved_id.clone().unwrap();
                    if mode == 1 {
                        cx.send_request(
                            ResumeSessionRequest::new(id.clone(), cwd.clone())
                                .mcp_servers(servers.clone()),
                        )
                        .block_task()
                        .await?;
                    } else {
                        cx.send_request(
                            LoadSessionRequest::new(id.clone(), cwd.clone())
                                .mcp_servers(servers.clone()),
                        )
                        .block_task()
                        .await?;
                    }
                    id
                };
                cx.send_request(PromptRequest::new(id, text("Call the supplied tool")))
                    .block_task()
                    .await?;
                {
                    let requests = script.requests.lock().unwrap();
                    assert_eq!(requests.len(), 2);
                    assert!(
                        serde_json::to_string(&requests[0].tools)
                            .unwrap()
                            .contains("mcp__fixture__start_agent")
                    );
                    assert!(
                        requests[1]
                            .messages
                            .iter()
                            .any(|message| message.role == Role::Tool
                                && message.content.contains("acp-session"))
                    );
                }
                let other = cx
                    .send_request(NewSessionRequest::new(cwd))
                    .block_task()
                    .await?;
                assert_ne!(Some(other.session_id.clone()), saved_id);
                cx.send_request(PromptRequest::new(
                    other.session_id,
                    text("Isolated session"),
                ))
                .block_task()
                .await?;
                assert!(
                    !serde_json::to_string(&script.requests.lock().unwrap().last().unwrap().tools)
                        .unwrap()
                        .contains("mcp__fixture__")
                );
                Ok(())
            },
        )
        .await;
    }
}

#[tokio::test]
async fn mcp_open_errors_are_reported_to_the_acp_client() {
    use agent_client_protocol::v1::schema::{McpServer, McpServerStdio};
    let dir = tempfile::tempdir().unwrap();
    connect(Script::new([]), async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1)).block_task().await?;
        let missing = McpServer::Stdio(McpServerStdio::new("fixture", "/nonexistent/mcp-fixture"));
        cx.send_request(NewSessionRequest::new(dir.path().to_path_buf()).mcp_servers(vec![missing])).block_task().await?;
        let said = loop {
            if let SessionUpdate::AgentMessageChunk(chunk) = updates.recv().await.unwrap() {
                break serde_json::to_string(&chunk).unwrap();
            }
        };
        assert!(said.contains("Going on without MCP server 'fixture'"), "{said}");
        let unsupported: McpServer = serde_json::from_value(json!({"type": "http", "name": "fixture", "url": "https://example.invalid/mcp", "headers": []})).unwrap();
        assert!(cx.send_request(NewSessionRequest::new(dir.path().to_path_buf()).mcp_servers(vec![unsupported])).block_task().await.is_err());
        cx.send_request(NewSessionRequest::new(dir.path().to_path_buf())).block_task().await?;
        Ok(())
    }).await;
}

#[tokio::test]
async fn a_session_names_the_unknown_settings() {
    use clap::Parser;
    use flashmind_memory::session::SessionStore;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    let stub = StubOpenRouter::start([]).await;
    let config = format!(
        "model = \"openrouter:example/model\"\nmax_agent = 3\n\
         [providers.openrouter]\napi_key = \"example-key\"\nurl = \"{}\"\n",
        stub.base_url
    );
    std::fs::write(&path, config).unwrap();
    let cli = crate::Cli::try_parse_from(["flsh", "--title-model", "off", "acp"]).unwrap();
    let live = crate::config::LiveConfig::without_env(path, &cli).unwrap();
    let titles = TitleWriter::new(&cli, &live.current(&cli)).unwrap();
    let opener = super::FlshOpener::new(cli, live, titles).with_store(SessionStore::in_memory());
    let opened = opener.open(dir.path(), None, false).await.unwrap();
    assert!(opened.notices[0].contains("max_agent"));
}

/// [`PersistentScript`] sessions that also carry flsh's subagent tools, and
/// drop them as `start_session` does when the client turns subagents off.
struct Delegating(PersistentScript);

#[async_trait]
impl Opener for Delegating {
    async fn open(&self, cwd: &Path, resume: Option<&str>, subagents: bool) -> Result<Opened> {
        use flashmind_tools::subagent::{SUBAGENT_TOOL_NAMES, remove_subagent_tools};

        let mut opened = self.0.open(cwd, resume, subagents).await?;
        let manager = Arc::new(flashmind_core::AgentManager::new(1, 1));
        let delegating = flashmind_tools::ToolBuilder::new()
            .subagents(manager, self.0.script.clone(), None)
            .build();
        let tools = opened.agent.tools_mut();
        for name in SUBAGENT_TOOL_NAMES {
            tools.register(delegating.get(name).unwrap().clone());
        }
        if !subagents {
            remove_subagent_tools(tools);
        }
        Ok(opened)
    }
}

#[tokio::test]
async fn session_meta_turns_off_subagent_tools_on_new_load_and_resume() {
    use agent_client_protocol::v1::schema::{LoadSessionRequest, ResumeSessionRequest};
    use flashmind_tools::subagent::SUBAGENT_TOOL_NAMES;

    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let database = dir.path().join("sessions");
    let script = Script::new([]);
    let opener = || {
        Delegating(PersistentScript {
            database: database.clone(),
            script: script.clone(),
        })
    };
    let meta = |value: serde_json::Value| serde_json::from_value(value).unwrap();
    let off = || meta(json!({"flsh": {"subagents": false}, "other": 1}));
    // Whether the model got every subagent tool, or none, on its last request.
    let offered = || {
        let requests = script.requests.lock().unwrap();
        let names: Vec<&str> = requests
            .last()
            .unwrap()
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        let present = SUBAGENT_TOOL_NAMES
            .iter()
            .filter(|name| names.contains(name))
            .count();
        assert!(
            present == 0 || present == SUBAGENT_TOOL_NAMES.len(),
            "{names:?}"
        );
        assert!(names.contains(&"exec"), "{names:?}");
        present > 0
    };
    let (mut plain, mut quiet) = (None, None);
    connect_opener(opener(), async |cx, _updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        for (session_meta, expected) in [
            (None, true),
            (Some(off()), false),
            (Some(meta(json!({"flsh": {"subagents": "no"}}))), true),
            (Some(meta(json!({"flsh": 1}))), true),
            (Some(meta(json!({"flsh": {"subagents": true}}))), true),
        ] {
            let id = cx
                .send_request(NewSessionRequest::new(cwd.clone()).meta(session_meta))
                .block_task()
                .await?
                .session_id;
            cx.send_request(PromptRequest::new(id.clone(), text("Hello")))
                .block_task()
                .await?;
            assert_eq!(offered(), expected);
            if expected && plain.is_none() {
                plain = Some(id);
            } else if !expected {
                quiet = Some(id);
            }
        }
        // An open session keeps the tools it opened with.
        let open = plain.clone().unwrap();
        let reload = LoadSessionRequest::new(open, cwd.clone()).meta(off());
        assert!(cx.send_request(reload).block_task().await.is_err());
        Ok(())
    })
    .await;
    connect_opener(opener(), async |cx, _updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let (plain, quiet) = (plain.unwrap(), quiet.unwrap());
        cx.send_request(LoadSessionRequest::new(plain.clone(), cwd.clone()).meta(off()))
            .block_task()
            .await?;
        cx.send_request(PromptRequest::new(plain, text("Hello")))
            .block_task()
            .await?;
        assert!(!offered());
        cx.send_request(ResumeSessionRequest::new(quiet.clone(), cwd.clone()))
            .block_task()
            .await?;
        cx.send_request(PromptRequest::new(quiet, text("Hello")))
            .block_task()
            .await?;
        assert!(offered());
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn chatty_commands_send_a_few_output_updates_not_one_per_line() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([
        Reply::Exec {
            command: "seq 1 200000",
            background: false,
        },
        Reply::Text("Done."),
    ]);
    connect(script, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        cx.send_request(PromptRequest::new(session.session_id, text("Count.")))
            .block_task()
            .await?;
        let output: Vec<_> = drain(&mut updates)
            .into_iter()
            .filter_map(|update| match update {
                SessionUpdate::ToolCallUpdate(call) if call.fields.status.is_none() => Some(call),
                _ => None,
            })
            .collect();
        assert!(!output.is_empty());
        assert!(output.len() < 1_000, "{} output updates", output.len());
        let newest = serde_json::to_string(&output.last().unwrap().fields.content).unwrap();
        assert!(newest.contains("200000"), "{newest}");
        Ok(())
    })
    .await;
}

/// An event of the spawned agent `flsh-agent:<id>`.
fn child(id: &str, event: AgentEvent) -> AgentEvent {
    AgentEvent::SpawnedEvent {
        id: id.to_owned(),
        task: "Look around.".into(),
        model: None,
        event: Box::new(event),
    }
}

/// The ids of the `flsh-agent:` cards among `updates`, and how many of them
/// are tool calls rather than updates.
fn cards(updates: &[SessionUpdate]) -> (Vec<String>, usize) {
    let mut calls = 0;
    let mut ids = Vec::new();
    for update in updates {
        match update {
            SessionUpdate::ToolCall(call) if call.tool_call_id.0.starts_with("flsh-agent:") => {
                calls += 1;
                ids.push(call.tool_call_id.0.to_string());
            }
            SessionUpdate::ToolCallUpdate(call)
                if call.tool_call_id.0.starts_with("flsh-agent:") =>
            {
                ids.push(call.tool_call_id.0.to_string());
            }
            _ => {}
        }
    }
    (ids, calls)
}

#[tokio::test]
async fn a_spawned_agent_is_reported_while_the_parent_is_idle_and_its_card_is_sent_once() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([Reply::Text("One."), Reply::Text("Two.")]);
    let children = script.children.clone();
    connect(script.clone(), async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let id = session.session_id;
        cx.send_request(PromptRequest::new(id.clone(), text("First.")))
            .block_task()
            .await?;
        drain(&mut updates);

        // No prompt is running: the card and its text still arrive.
        children
            .send(child("a1", AgentEvent::TextDelta("Looking.".into())))
            .unwrap();
        let mut seen = Vec::new();
        while cards(&seen).0.len() < 2 {
            seen.push(updates.recv().await.expect("the connection is open"));
        }
        assert_eq!(cards(&seen), (vec!["flsh-agent:a1".to_owned(); 2], 1));
        assert!(
            script.requests.lock().unwrap().len() == 1,
            "no turn started"
        );

        // The child ends while the parent is idle.
        children
            .send(child("a1", AgentEvent::Done("Found it.".into())))
            .unwrap();
        loop {
            if let SessionUpdate::ToolCallUpdate(call) =
                updates.recv().await.expect("the connection is open")
                && call.fields.status == Some(ToolCallStatus::Completed)
            {
                break;
            }
        }

        // The next turn does not send the card again.
        children
            .send(child("a1", AgentEvent::TextDelta("More.".into())))
            .unwrap();
        cx.send_request(PromptRequest::new(id, text("Second.")))
            .block_task()
            .await?;
        let rest = drain(&mut updates);
        assert_eq!(cards(&rest).1, 0, "the card is sent once per child");
        Ok(())
    })
    .await;
}

/// [`Scripted`] sessions whose subagent manager the test shares.
struct Managed {
    scripted: Scripted,
    manager: Arc<flashmind_core::AgentManager>,
}

#[async_trait]
impl Opener for Managed {
    async fn open(&self, cwd: &Path, resume: Option<&str>, subagents: bool) -> Result<Opened> {
        let mut opened = self.scripted.open(cwd, resume, subagents).await?;
        opened.subagents = Some(self.manager.clone());
        Ok(opened)
    }
}

/// A subagent model that answers once the test releases its gate.
struct GatedModel(Arc<tokio::sync::Notify>);

#[async_trait]
impl LlmProvider for GatedModel {
    fn name(&self) -> &str {
        "gated"
    }

    fn provider(&self) -> Provider {
        Provider::Ollama
    }

    fn complete(&self, _: CompletionRequest) -> CompletionStream {
        let gate = self.0.clone();
        Box::pin(
            stream::once(async move {
                gate.notified().await;
                Ok(StreamEvent::ContentDelta("Result".into()))
            })
            .chain(stream::once(async {
                Ok(StreamEvent::Finished(FinishReason::Stop))
            })),
        )
    }
}

#[tokio::test]
async fn a_oneshot_run_waits_for_its_subagents_and_answers_with_their_results() {
    use flashmind_memory::session::SessionStore;

    let dir = tempfile::tempdir().unwrap();
    let store = SessionStore::open(dir.path().join("sessions")).unwrap();
    let parent = Arc::new(tokio::sync::Notify::new());
    let script = Script::new([
        Reply::Paused {
            release: parent.clone(),
        },
        Reply::Text("Verdict."),
    ]);
    let Opened {
        key,
        mut agent,
        mut conversation,
        ..
    } = Scripted {
        script: script.clone(),
        pricing: ModelPricing::default(),
    }
    .open(dir.path(), None, false)
    .await
    .unwrap();
    let manager = Arc::new(flashmind_core::AgentManager::new(1, 1));
    let child = Arc::new(tokio::sync::Notify::new());
    manager
        .spawn(
            flashmind_core::SpawnBuilder::new("Review it.", Arc::new(GatedModel(child.clone())))
                .name("reviewer"),
        )
        .await
        .expect("the subagent starts");

    let pricing = ModelPricing::default();
    let run = crate::interactive::run_oneshot(
        &mut agent,
        &mut conversation,
        crate::interactive::OneShot {
            prompt: "One-shot prompt.".into(),
            json: false,
            final_check: None,
            jobs: None,
            subagents: Some(manager),
        },
        &pricing,
        &store,
        &key,
    );
    // The subagent is released only once the parent's first answer is under
    // way, so the run must wait for it to answer.
    let release = async {
        script.called.notified().await;
        parent.notify_one();
        child.notify_one();
    };
    let (result, ()) = tokio::join!(run, release);
    result.unwrap();

    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .messages
            .iter()
            .any(|message| message.content.contains("Subagent reviewer"))
    );
}

#[tokio::test]
async fn a_finished_subagent_wakes_the_idle_session_and_the_client_sees_a_turn() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([
        Reply::Text("One."),
        Reply::Text("Two."),
        Reply::Text("Three."),
    ]);
    let manager = Arc::new(flashmind_core::AgentManager::new(1, 1));
    let opener = Managed {
        scripted: Scripted {
            script: script.clone(),
            pricing: ModelPricing::default(),
        },
        manager: manager.clone(),
    };
    connect_raw_opener(opener, true, async |cx, mut updates| {
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let id = session.session_id;
        cx.send_request(PromptRequest::new(id.clone(), text("First.")))
            .block_task()
            .await?;

        // The parent is idle; the subagent finishes and nobody prompts.
        let gate = Arc::new(tokio::sync::Notify::new());
        manager
            .spawn(
                flashmind_core::SpawnBuilder::new("Review it.", Arc::new(GatedModel(gate.clone())))
                    .name("reviewer"),
            )
            .await
            .expect("the subagent starts");
        gate.notify_one();

        let spawned = next_update(&mut updates, "async_task_spawned").await;
        assert_eq!(spawned["taskType"], "turn");
        assert_eq!(spawned["showInTranscript"], false);
        assert_eq!(spawned["canStop"], false);
        assert!(spawned.get("toolCallId").is_none(), "{spawned}");
        let chunk = next_update(&mut updates, "agent_message_chunk").await;
        assert_eq!(chunk["content"]["text"], "Two.");
        let ended = next_update(&mut updates, "async_task_state_update").await;
        assert_eq!(ended["asyncTaskId"], spawned["asyncTaskId"]);
        assert_eq!(ended["state"], "completed");
        assert_eq!(script.requests.lock().unwrap().len(), 2);

        cx.send_request(PromptRequest::new(id, text("Later.")))
            .block_task()
            .await?;
        Ok(())
    })
    .await;
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    let wake = &requests[1].messages;
    assert_eq!(
        wake.iter()
            .filter(|message| message.role == Role::User)
            .count(),
        1
    );
    assert!(
        wake.iter()
            .any(|message| message.content.contains("Subagent reviewer"))
    );
    let delivered = |messages: &[flashmind_types::Message]| {
        messages
            .iter()
            .filter(|message| message.content.contains("Subagent reviewer"))
            .count()
    };
    assert_eq!(delivered(&requests[2].messages), 1);
}

#[tokio::test]
async fn a_prompt_sent_during_a_wake_turn_joins_it_ahead_of_later_steers() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let release = Arc::new(tokio::sync::Notify::new());
    let script = Script::new([
        Reply::Text("One."),
        Reply::Paused {
            release: release.clone(),
        },
        Reply::Text("Joined."),
        Reply::Text("Status is not a model request."),
    ]);
    let manager = Arc::new(flashmind_core::AgentManager::new(1, 1));
    let opener = Managed {
        scripted: Scripted {
            script: script.clone(),
            pricing: ModelPricing::default(),
        },
        manager: manager.clone(),
    };
    connect_raw_opener(opener, true, async |cx, mut updates| {
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let id = session.session_id;
        cx.send_request(PromptRequest::new(id.clone(), text("First.")))
            .block_task()
            .await?;
        let gate = Arc::new(tokio::sync::Notify::new());
        manager
            .spawn(
                flashmind_core::SpawnBuilder::new("Review it.", Arc::new(GatedModel(gate.clone())))
                    .name("reviewer"),
            )
            .await
            .expect("the subagent starts");
        gate.notify_one();
        let spawned = next_update(&mut updates, "async_task_spawned").await;
        while next_update(&mut updates, "agent_message_chunk").await["content"]["text"]
            != "Working."
        {}

        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Finished?")));
        let steer = cx.send_request(steering(&id, text("Also this.")));
        let command = cx.send_request(PromptRequest::new(id.clone(), text("/status")));
        steering_barrier(&cx, &id).await;
        release.notify_one();

        assert_eq!(steer.block_task().await?, SteeringResponse::Injected);
        assert_eq!(answer.block_task().await?.stop_reason, StopReason::EndTurn);
        assert_eq!(command.block_task().await?.stop_reason, StopReason::EndTurn);
        let ended = next_update(&mut updates, "async_task_state_update").await;
        assert_eq!(ended["asyncTaskId"], spawned["asyncTaskId"]);
        assert_eq!(ended["state"], "completed");
        Ok(())
    })
    .await;
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    let at = |said: &str| {
        requests[2]
            .messages
            .iter()
            .position(|message| message.content == said)
    };
    assert!(at("Finished?").expect("the prompt joined") < at("Also this.").expect("the steer"));
}

#[tokio::test]
async fn cancelling_a_wake_turn_cancels_the_prompt_that_joined_it() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let release = Arc::new(tokio::sync::Notify::new());
    let script = Script::new([
        Reply::Text("One."),
        Reply::Paused {
            release: release.clone(),
        },
        Reply::Hang("Still working."),
        Reply::Text("Next."),
    ]);
    let manager = Arc::new(flashmind_core::AgentManager::new(1, 1));
    let opener = Managed {
        scripted: Scripted {
            script: script.clone(),
            pricing: ModelPricing::default(),
        },
        manager: manager.clone(),
    };
    connect_raw_opener(opener, true, async |cx, mut updates| {
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let id = session.session_id;
        cx.send_request(PromptRequest::new(id.clone(), text("First.")))
            .block_task()
            .await?;
        let gate = Arc::new(tokio::sync::Notify::new());
        manager
            .spawn(
                flashmind_core::SpawnBuilder::new("Review it.", Arc::new(GatedModel(gate.clone())))
                    .name("reviewer"),
            )
            .await
            .expect("the subagent starts");
        gate.notify_one();
        while next_update(&mut updates, "agent_message_chunk").await["content"]["text"]
            != "Working."
        {}

        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Finished?")));
        steering_barrier(&cx, &id).await;
        release.notify_one();
        while next_update(&mut updates, "agent_message_chunk").await["content"]["text"]
            != "Still working."
        {}
        cx.send_notification(CancelNotification::new(id.clone()))?;
        assert_eq!(
            answer.block_task().await?.stop_reason,
            StopReason::Cancelled
        );

        // The pending tokens are in step: the next prompt is not cancelled.
        let next = cx
            .send_request(PromptRequest::new(id, text("Later.")))
            .block_task()
            .await?;
        assert_eq!(next.stop_reason, StopReason::EndTurn);
        Ok(())
    })
    .await;
}

#[tokio::test]
async fn a_result_that_finishes_during_a_stopped_turn_waits_for_the_next_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().to_path_buf();
    let script = Script::new([Reply::Hang("Working."), Reply::Text("Two.")]);
    let manager = Arc::new(flashmind_core::AgentManager::new(1, 1));
    let opener = Managed {
        scripted: Scripted {
            script: script.clone(),
            pricing: ModelPricing::default(),
        },
        manager: manager.clone(),
    };
    connect_raw_opener(opener, true, async |cx, mut updates| {
        let session = cx
            .send_request(NewSessionRequest::new(cwd))
            .block_task()
            .await?;
        let id = session.session_id;
        let answer = cx.send_request(PromptRequest::new(id.clone(), text("Work.")));
        next_update(&mut updates, "agent_message_chunk").await;

        let gate = Arc::new(tokio::sync::Notify::new());
        let child = manager
            .spawn(
                flashmind_core::SpawnBuilder::new("Review it.", Arc::new(GatedModel(gate.clone())))
                    .name("reviewer"),
            )
            .await
            .expect("the subagent starts");
        gate.notify_one();
        manager.wait(child).await.expect("the subagent finishes");
        cx.send_notification(CancelNotification::new(id.clone()))?;
        let done = answer.block_task().await?;
        assert_eq!(done.stop_reason, StopReason::Cancelled);

        cx.send_request(PromptRequest::new(id, text("Later.")))
            .block_task()
            .await?;
        // Updates arrive in order: no wake turn came before the reply.
        loop {
            let update = updates.recv().await.expect("the connection is open");
            assert_ne!(update["sessionUpdate"], "async_task_spawned", "{update}");
            if update["sessionUpdate"] == "agent_message_chunk"
                && update["content"]["text"] == "Two."
            {
                break;
            }
        }
        Ok(())
    })
    .await;
    let requests = script.requests.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(
        requests[1]
            .messages
            .iter()
            .any(|message| message.content.contains("Subagent reviewer"))
    );
}

enum StubOpenRouterReply {
    Text(&'static str),
    Delegate {
        task: &'static str,
        name: &'static str,
    },
    Communicate {
        agent: &'static str,
        message: &'static str,
    },
}

struct StubOpenRouter {
    base_url: String,
    replies: Arc<Mutex<VecDeque<StubOpenRouterReply>>>,
    chat_requests: Arc<Mutex<Vec<serde_json::Value>>>,
}

impl StubOpenRouter {
    async fn start(replies: impl IntoIterator<Item = StubOpenRouterReply>) -> Self {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}/api/v1", listener.local_addr().unwrap());
        let replies = Arc::new(Mutex::new(replies.into_iter().collect::<VecDeque<_>>()));
        let chat_requests = Arc::new(Mutex::new(Vec::new()));
        let server_replies = replies.clone();
        let server_requests = chat_requests.clone();

        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let replies = server_replies.clone();
                let chat_requests = server_requests.clone();
                tokio::spawn(async move {
                    let mut data = Vec::new();
                    let mut buf = [0u8; 4096];
                    let mut header_end = None;
                    let mut content_length = 0usize;
                    loop {
                        let Ok(n) = stream.read(&mut buf).await else {
                            return;
                        };
                        if n == 0 {
                            break;
                        }
                        data.extend_from_slice(&buf[..n]);
                        if header_end.is_none()
                            && let Some(pos) = data.windows(4).position(|w| w == b"\r\n\r\n")
                        {
                            header_end = Some(pos);
                            let headers = String::from_utf8_lossy(&data[..pos]);
                            content_length = headers
                                .lines()
                                .find_map(|line| {
                                    let (name, value) = line.split_once(':')?;
                                    name.eq_ignore_ascii_case("content-length")
                                        .then(|| value.trim().parse::<usize>().ok())?
                                })
                                .unwrap_or(0);
                        }
                        if let Some(pos) = header_end
                            && data.len() >= pos + 4 + content_length
                        {
                            break;
                        }
                    }
                    let Some(pos) = header_end else {
                        return;
                    };
                    let headers = String::from_utf8_lossy(&data[..pos]);
                    let first_line = headers.lines().next().unwrap_or_default();
                    let mut parts = first_line.split_whitespace();
                    let method = parts.next().unwrap_or_default();
                    let path = parts.next().unwrap_or_default();
                    let body_bytes = &data[pos + 4..pos + 4 + content_length];

                    let (status, content_type, response_body) = match (method, path) {
                        ("GET", "/api/v1/models") => (
                            "200 OK",
                            "application/json",
                            json!({
                                "data": [
                                    {
                                        "id": "deepseek/deepseek-v4.1-flash-1214",
                                        "name": "DeepSeek Flash",
                                        "context_length": 200_000,
                                        "supported_parameters": ["tools"],
                                        "pricing": {
                                            "prompt": "0.000001",
                                            "completion": "0.000002"
                                        }
                                    },
                                    {
                                        "id": "vendor/second-model",
                                        "name": "Second Model",
                                        "context_length": 128_000,
                                        "supported_parameters": ["tools"],
                                        "pricing": {
                                            "prompt": "0.000001",
                                            "completion": "0.000002"
                                        }
                                    }
                                ]
                            })
                            .to_string(),
                        ),
                        ("GET", p)
                            if p.starts_with("/api/v1/models?")
                                || p == "/api/v1/images/models"
                                || p == "/api/v1/videos/models" =>
                        {
                            ("200 OK", "application/json", r#"{"data":[]}"#.to_owned())
                        }
                        ("POST", "/api/v1/chat/completions") => {
                            let parsed: serde_json::Value =
                                serde_json::from_slice(body_bytes).unwrap();
                            chat_requests.lock().unwrap().push(parsed);
                            let reply = replies
                                .lock()
                                .unwrap()
                                .pop_front()
                                .unwrap_or(StubOpenRouterReply::Text("Done."));
                            let sse = match reply {
                                StubOpenRouterReply::Text(answer) => format!(
                                    "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                                    json!({
                                        "choices": [{
                                            "index": 0,
                                            "delta": {"content": answer},
                                            "finish_reason": null
                                        }]
                                    }),
                                    json!({
                                        "choices": [{
                                            "index": 0,
                                            "delta": {},
                                            "finish_reason": "stop"
                                        }],
                                        "usage": {
                                            "prompt_tokens": 10,
                                            "completion_tokens": 5,
                                            "total_tokens": 15
                                        }
                                    })
                                ),
                                StubOpenRouterReply::Delegate { task, name } => format!(
                                    "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                                    json!({
                                        "choices": [{
                                            "index": 0,
                                            "delta": {
                                                "tool_calls": [{
                                                    "index": 0,
                                                    "id": "call-delegate",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "delegate",
                                                        "arguments": json!({"task": task, "name": name}).to_string()
                                                    }
                                                }]
                                            },
                                            "finish_reason": null
                                        }]
                                    }),
                                    json!({
                                        "choices": [{
                                            "index": 0,
                                            "delta": {},
                                            "finish_reason": "tool_calls"
                                        }]
                                    })
                                ),
                                StubOpenRouterReply::Communicate { agent, message } => format!(
                                    "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                                    json!({
                                        "choices": [{
                                            "index": 0,
                                            "delta": {
                                                "tool_calls": [{
                                                    "index": 0,
                                                    "id": "call-communicate",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "communicate",
                                                        "arguments": json!({"agent": agent, "message": message}).to_string()
                                                    }
                                                }]
                                            },
                                            "finish_reason": null
                                        }]
                                    }),
                                    json!({
                                        "choices": [{
                                            "index": 0,
                                            "delta": {},
                                            "finish_reason": "tool_calls"
                                        }]
                                    })
                                ),
                            };
                            ("200 OK", "text/event-stream", sse)
                        }
                        _ => ("404 Not Found", "application/json", "{}".to_owned()),
                    };

                    let response = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
                        response_body.len()
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                });
            }
        });

        Self {
            base_url,
            replies,
            chat_requests,
        }
    }
}

fn atomic_write_config(config_path: &Path, contents: &str) {
    let tmp = config_path.with_extension("toml.tmp");
    std::fs::write(&tmp, contents).unwrap();
    std::fs::rename(&tmp, config_path).unwrap();
}

#[tokio::test]
async fn atomic_config_reload_updates_same_model_openrouter_routing_and_autocompact() {
    use clap::Parser;
    use flashmind_memory::session::SessionStore;

    let stub = StubOpenRouter::start([
        StubOpenRouterReply::Text("First turn."),
        StubOpenRouterReply::Text("Second turn."),
        StubOpenRouterReply::Text("Third turn after invalid config."),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("workspace");
    std::fs::create_dir(&cwd).unwrap();
    let config_path = dir.path().join("config.toml");

    // Start with an initial config before constructing FlshOpener, then replace
    // it atomically before opening the session so `FlshOpener::open` itself
    // picks up the pre-open change.
    atomic_write_config(
        &config_path,
        &format!(
            r#"
model = "openrouter:vendor/second-model"
[providers.openrouter]
api_key = "example-key"
url = "{}"
"#,
            stub.base_url
        ),
    );
    let cli = crate::Cli::try_parse_from([
        "flsh",
        "--title-model",
        "off",
        "--tools",
        "read",
        "-e",
        "trace_tag=7",
        "acp",
    ])
    .unwrap();
    let live = crate::config::LiveConfig::without_env(config_path.clone(), &cli).unwrap();
    let titles = TitleWriter::new(&cli, &live.current(&cli)).unwrap();
    let opener = super::FlshOpener::new(cli, live, titles).with_store(SessionStore::in_memory());

    // Atomic update before `session/new` switches default model and sets initial quantizations.
    atomic_write_config(
        &config_path,
        &format!(
            r#"
model = "openrouter:deepseek/deepseek-v4.1-flash-1214"
[providers.openrouter]
api_key = "example-key"
url = "{}"
[openrouter.routing]
quantizations = ["fp16", "bf16"]
"#,
            stub.base_url
        ),
    );

    connect_opener(opener, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(cwd.clone()))
            .block_task()
            .await?
            .session_id;
        drain(&mut updates);

        cx.send_request(PromptRequest::new(id.clone(), text("Turn one")))
            .block_task()
            .await?;
        drain(&mut updates);

        {
            let requests = stub.chat_requests.lock().unwrap();
            assert_eq!(requests.len(), 1);
            assert_eq!(requests[0]["model"], "deepseek/deepseek-v4.1-flash-1214");
            assert_eq!(requests[0]["trace_tag"], 7);
            assert_eq!(
                requests[0]["provider"]["quantizations"],
                json!(["fp16", "bf16"])
            );
            assert!(requests[0]["provider"].get("only").is_none());
        }

        // Between turns on the same `openrouter:` model, atomically replace `config.toml`
        // to clear quantizations, pin `only = ["cloudflare"]`, and lower autocompact tokens.
        atomic_write_config(
            &config_path,
            &format!(
                r#"
model = "openrouter:deepseek/deepseek-v4.1-flash-1214"
[providers.openrouter]
api_key = "example-key"
url = "{}"
[openrouter.routing]
quantizations = ["fp16", "bf16"]
[openrouter.model_quantizations]
"deepseek/deepseek-v4.1-flash-1214" = []
[settings."openrouter:deepseek/deepseek-v4.1-flash-1214".routing]
only = ["cloudflare"]
[autocompact]
enable = true
tokens = 64000
"#,
                stub.base_url
            ),
        );

        cx.send_request(PromptRequest::new(id.clone(), text("Turn two")))
            .block_task()
            .await?;
        drain(&mut updates);

        {
            let requests = stub.chat_requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            assert_eq!(requests[1]["model"], "deepseek/deepseek-v4.1-flash-1214");
            assert_eq!(requests[1]["trace_tag"], 7);
            assert_eq!(requests[1]["provider"]["only"], json!(["cloudflare"]));
            assert!(
                requests[1]["provider"].get("quantizations").is_none(),
                "expected empty quantization list to clear inherited filter: {}",
                requests[1]["provider"]
            );
        }

        cx.send_request(PromptRequest::new(id.clone(), text("/autocompact")))
            .block_task()
            .await?;
        let said = message(&drain(&mut updates));
        assert!(
            said.contains("Auto-compact: at 64000 of 200000 tokens"),
            "unexpected autocompact output: {said}"
        );

        // Temporarily invalid TOML must keep the last good config without failing the turn.
        atomic_write_config(&config_path, "[openrouter\ninvalid = ");
        let done = cx
            .send_request(PromptRequest::new(id.clone(), text("Turn three")))
            .block_task()
            .await?;
        assert_eq!(done.stop_reason, StopReason::EndTurn);
        drain(&mut updates);
        {
            let requests = stub.chat_requests.lock().unwrap();
            assert_eq!(requests.len(), 3);
            assert_eq!(requests[2]["provider"]["only"], json!(["cloudflare"]));
            assert_eq!(requests[2]["trace_tag"], 7);
        }

        // Per-model autocompact disable also takes effect on reload.
        atomic_write_config(
            &config_path,
            &format!(
                r#"
model = "openrouter:deepseek/deepseek-v4.1-flash-1214"
[providers.openrouter]
api_key = "example-key"
url = "{}"
[auto_compact_models."openrouter:deepseek/deepseek-v4.1-flash-1214"]
enabled = false
"#,
                stub.base_url
            ),
        );
        cx.send_request(PromptRequest::new(id.clone(), text("/autocompact")))
            .block_task()
            .await?;
        let said = message(&drain(&mut updates));
        assert!(
            said.contains("Auto-compact: off"),
            "unexpected autocompact output: {said}"
        );

        // What the session chose outranks a later config.
        cx.send_request(PromptRequest::new(id.clone(), text("/autocompact 50000")))
            .block_task()
            .await?;
        let config = std::fs::read_to_string(&config_path).unwrap();
        atomic_write_config(&config_path, &format!("{config}# reloaded\n"));
        drain(&mut updates);
        cx.send_request(PromptRequest::new(id, text("/autocompact")))
            .block_task()
            .await?;
        let said = message(&drain(&mut updates));
        assert!(said.contains("Auto-compact: at 50000 of"), "{said}");

        Ok(())
    })
    .await;
    let _ = stub.replies;
}

#[tokio::test]
async fn switching_between_openrouter_models_after_config_change_picks_up_new_routing() {
    use agent_client_protocol::v1::schema::SetSessionConfigOptionRequest;
    use clap::Parser;
    use flashmind_memory::session::SessionStore;

    let stub = StubOpenRouter::start([
        StubOpenRouterReply::Text("First model answer."),
        StubOpenRouterReply::Text("Second model answer."),
    ])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("workspace");
    std::fs::create_dir(&cwd).unwrap();
    let config_path = dir.path().join("config.toml");

    atomic_write_config(
        &config_path,
        &format!(
            r#"
model = "openrouter:deepseek/deepseek-v4.1-flash-1214"
[providers.openrouter]
api_key = "example-key"
url = "{}"
[openrouter.routing]
quantizations = ["fp16"]
"#,
            stub.base_url
        ),
    );
    let cli =
        crate::Cli::try_parse_from(["flsh", "--title-model", "off", "--tools", "read", "acp"])
            .unwrap();
    let live = crate::config::LiveConfig::without_env(config_path.clone(), &cli).unwrap();
    let titles = TitleWriter::new(&cli, &live.current(&cli)).unwrap();
    let opener = super::FlshOpener::new(cli, live, titles).with_store(SessionStore::in_memory());

    connect_opener(opener, async |cx, mut updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(cwd.clone()))
            .block_task()
            .await?
            .session_id;

        cx.send_request(PromptRequest::new(id.clone(), text("First prompt")))
            .block_task()
            .await?;
        drain(&mut updates);

        // Atomically add routing rules for another `openrouter:` model, then switch to it.
        atomic_write_config(
            &config_path,
            &format!(
                r#"
model = "openrouter:deepseek/deepseek-v4.1-flash-1214"
[providers.openrouter]
api_key = "example-key"
url = "{}"
[openrouter.routing]
quantizations = ["fp16"]
[openrouter.model_quantizations]
"vendor/second-model" = ["fp8"]
[settings."openrouter:vendor/second-model".routing]
only = ["together"]
[auto_compact_models."openrouter:vendor/second-model"]
enabled = true
tokens = 48000
"#,
                stub.base_url
            ),
        );

        cx.send_request(SetSessionConfigOptionRequest::new(
            id.clone(),
            "model",
            "openrouter:vendor/second-model",
        ))
        .block_task()
        .await?;

        cx.send_request(PromptRequest::new(id.clone(), text("Second prompt")))
            .block_task()
            .await?;
        drain(&mut updates);

        {
            let requests = stub.chat_requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            assert_eq!(requests[0]["model"], "deepseek/deepseek-v4.1-flash-1214");
            assert_eq!(requests[0]["provider"]["quantizations"], json!(["fp16"]));

            assert_eq!(requests[1]["model"], "vendor/second-model");
            assert_eq!(requests[1]["provider"]["only"], json!(["together"]));
            assert_eq!(requests[1]["provider"]["quantizations"], json!(["fp8"]));
        }

        cx.send_request(PromptRequest::new(id.clone(), text("/autocompact")))
            .block_task()
            .await?;
        let said = message(&drain(&mut updates));
        assert!(
            said.contains("Auto-compact: at 48000 of 128000 tokens"),
            "unexpected autocompact output: {said}"
        );

        // What the session chose outranks the rule of the next model.
        cx.send_request(PromptRequest::new(id.clone(), text("/autocompact off")))
            .block_task()
            .await?;
        cx.send_request(SetSessionConfigOptionRequest::new(
            id.clone(),
            "model",
            "openrouter:deepseek/deepseek-v4.1-flash-1214",
        ))
        .block_task()
        .await?;
        drain(&mut updates);
        cx.send_request(PromptRequest::new(id, text("/autocompact")))
            .block_task()
            .await?;
        let said = message(&drain(&mut updates));
        assert_eq!(said, "Auto-compact: off");

        Ok(())
    })
    .await;
}

#[tokio::test]
async fn delegated_subagents_pick_up_reloaded_openrouter_routing() {
    use clap::Parser;
    use flashmind_memory::session::SessionStore;

    let stub = StubOpenRouter::start([StubOpenRouterReply::Delegate {
        task: "Initial check.",
        name: "retained-worker",
    }])
    .await;
    let dir = tempfile::tempdir().unwrap();
    let cwd = dir.path().join("workspace");
    std::fs::create_dir(&cwd).unwrap();
    let config_path = dir.path().join("config.toml");

    atomic_write_config(
        &config_path,
        &format!(
            r#"
model = "openrouter:deepseek/deepseek-v4.1-flash-1214"
[providers.openrouter]
api_key = "example-key"
url = "{}"
[openrouter.routing]
quantizations = ["fp16"]
"#,
            stub.base_url
        ),
    );
    let cli = crate::Cli::try_parse_from([
        "flsh",
        "--title-model",
        "off",
        "--tools",
        "delegate,communicate",
        "acp",
    ])
    .unwrap();
    let live = crate::config::LiveConfig::without_env(config_path.clone(), &cli).unwrap();
    let titles = TitleWriter::new(&cli, &live.current(&cli)).unwrap();
    let opener = super::FlshOpener::new(cli, live, titles).with_store(SessionStore::in_memory());

    connect_opener(opener, async |cx, _updates| {
        cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
            .block_task()
            .await?;
        let id = cx
            .send_request(NewSessionRequest::new(cwd.clone()))
            .block_task()
            .await?
            .session_id;

        cx.send_request(PromptRequest::new(
            id.clone(),
            text("Start retained worker"),
        ))
        .block_task()
        .await?;
        // 4 requests: parent delegate call, parent post-tool, child turn, parent wake turn.
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while stub.chat_requests.lock().unwrap().len() < 4 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("initial delegated worker and wake turn should settle");

        let before_reload = stub.chat_requests.lock().unwrap().len();
        for (idx, req) in stub.chat_requests.lock().unwrap().iter().enumerate() {
            assert_eq!(
                req["provider"]["quantizations"],
                json!(["fp16"]),
                "request #{idx} before reload: {req}"
            );
            assert!(req["provider"].get("only").is_none());
        }

        atomic_write_config(
            &config_path,
            &format!(
                r#"
model = "openrouter:deepseek/deepseek-v4.1-flash-1214"
[providers.openrouter]
api_key = "example-key"
url = "{}"
[openrouter.routing]
quantizations = ["fp16"]
[openrouter.model_quantizations]
"deepseek/deepseek-v4.1-flash-1214" = []
[settings."openrouter:deepseek/deepseek-v4.1-flash-1214".routing]
only = ["cloudflare"]
"#,
                stub.base_url
            ),
        );

        // Follow up with the already-retained subagent after config reload.
        stub.replies
            .lock()
            .unwrap()
            .push_back(StubOpenRouterReply::Communicate {
                agent: "retained-worker",
                message: "Follow-up check.",
            });
        cx.send_request(PromptRequest::new(id.clone(), text("Follow up worker")))
            .block_task()
            .await?;
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while stub.chat_requests.lock().unwrap().len() < before_reload + 3 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("retained subagent follow-up should reach OpenRouter");
        // Let any idle wake turn settle before queuing the next scripted tool call.
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while stub.chat_requests.lock().unwrap().len() < before_reload + 4 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("retained subagent wake turn should settle");

        let after_followup = stub.chat_requests.lock().unwrap().len();

        // Also spawn a brand-new subagent after config reload.
        stub.replies
            .lock()
            .unwrap()
            .push_back(StubOpenRouterReply::Delegate {
                task: "Fresh check.",
                name: "fresh-worker",
            });
        cx.send_request(PromptRequest::new(id, text("Delegate fresh worker")))
            .block_task()
            .await?;
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while stub.chat_requests.lock().unwrap().len() < after_followup + 3 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("newly delegated subagent request should reach OpenRouter");

        let requests = stub.chat_requests.lock().unwrap();
        for (idx, req) in requests.iter().enumerate().skip(before_reload) {
            assert_eq!(
                req["provider"]["only"],
                json!(["cloudflare"]),
                "request #{idx} should carry reloaded routing: {req}"
            );
            assert!(
                req["provider"].get("quantizations").is_none(),
                "request #{idx} should clear quantizations: {req}"
            );
        }
        Ok(())
    })
    .await;
}

/// Opens [`Scripted`] sessions whose commands must all be approved.
struct Asking(Scripted);

#[async_trait]
impl Opener for Asking {
    async fn open(&self, cwd: &Path, resume: Option<&str>, subagents: bool) -> Result<Opened> {
        use crate::command_rules::{CommandRule, ExecGate, RuleAction};

        let mut opened = self.0.open(cwd, resume, subagents).await?;
        let rule = CommandRule {
            prefix: vec![],
            action: RuleAction::Ask,
            reason: None,
        };
        let mut gate = ExecGate::new(vec![rule], None);
        opened.questions = Some(gate.ask());
        opened.agent.tools_mut().set_gate(Arc::new(gate));
        Ok(opened)
    }
}

#[tokio::test]
async fn the_client_answers_whether_a_held_command_runs() {
    use agent_client_protocol::on_receive_request;
    use agent_client_protocol::v1::schema::{
        PermissionOptionKind, RequestPermissionOutcome, RequestPermissionRequest,
        RequestPermissionResponse, SelectedPermissionOutcome,
    };

    for (chosen, ran) in [
        (Some(PermissionOptionKind::AllowOnce), true),
        (Some(PermissionOptionKind::RejectOnce), false),
        (None, false),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let script = Script::new([
            Reply::Exec {
                command: "touch ran",
                background: false,
            },
            Reply::Text("Done."),
        ]);
        let mut server = Server::new(Asking(Scripted {
            script: script.clone(),
            pricing: ModelPricing::default(),
        }));
        server.presence_file = Some(dir.path().join("absent-presence.json"));
        let (asked_tx, mut asked) = mpsc::unbounded_channel();
        Client
            .v1()
            .on_receive_request(
                async move |request: RequestPermissionRequest, responder, _cx| {
                    let outcome = match chosen {
                        Some(kind) => {
                            let option = request.options.iter().find(|o| o.kind == kind).unwrap();
                            RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(
                                option.option_id.clone(),
                            ))
                        }
                        None => RequestPermissionOutcome::Cancelled,
                    };
                    asked_tx.send(request).unwrap();
                    responder.respond(RequestPermissionResponse::new(outcome))
                },
                on_receive_request!(),
            )
            .connect_with(server.agent(), async |cx| {
                cx.send_request(InitializeRequest::new(ProtocolVersion::V1))
                    .block_task()
                    .await?;
                let id = cx
                    .send_request(NewSessionRequest::new(dir.path().to_path_buf()))
                    .block_task()
                    .await?
                    .session_id;
                let request = PromptRequest::new(id, text("Work."));
                cx.send_request(request).block_task().await?;
                Ok(())
            })
            .await
            .unwrap();
        server.shutdown().await;
        let request = asked.recv().await.unwrap();
        assert_eq!(request.tool_call.fields.title.as_deref(), Some("touch ran"));
        assert_eq!(dir.path().join("ran").exists(), ran, "{chosen:?}");
        assert_eq!(script.requests.lock().unwrap().len(), 2);
    }
}
