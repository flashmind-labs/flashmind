use std::io::Write as _;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use flashmind_types::llm::{
    CompletionRequest, FinishReason, LlmProvider, StreamEvent, ToolDefinition,
};
use flashmind_types::message::{ContentPart, Message};
use flashmind_types::model::{Model, ReasoningLevel, ReasoningSummary};
use flashmind_types::{SessionId, ToolCall};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

use super::{CopilotError, CopilotProvider};

async fn read_rpc_frame<R: AsyncRead + Unpin>(reader: &mut BufReader<R>) -> Option<Value> {
    let mut content_length: Option<usize> = None;
    let mut line = String::new();
    loop {
        line.clear();
        let read = reader.read_line(&mut line).await.ok()?;
        if read == 0 {
            return None;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
        {
            content_length = value.trim().parse().ok();
        }
    }
    let len = content_length?;
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).await.ok()?;
    serde_json::from_slice(&body).ok()
}

async fn write_rpc_frame<W: AsyncWrite + Unpin>(writer: &mut W, payload: &Value) {
    let body = serde_json::to_vec(payload).expect("valid JSON frame");
    let mut header = Vec::new();
    write!(header, "Content-Length: {}\r\n\r\n", body.len()).expect("write header");
    writer.write_all(&header).await.expect("write frame header");
    writer.write_all(&body).await.expect("write frame body");
    writer.flush().await.expect("flush frame");
}

fn session_event_frame(session_id: &str, event_type: &str, data: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "method": "session.event",
        "params": {
            "sessionId": session_id,
            "event": {
                "id": "evt-1",
                "timestamp": "2026-01-01T00:00:00Z",
                "parentId": Value::Null,
                "ephemeral": true,
                "type": event_type,
                "data": data,
            }
        }
    })
}

#[test]
fn token_and_url_validation_rejects_unsupported_inputs() {
    let classic_pat = CopilotProvider::builder().auth_token("ghp_classic_example_token");
    assert!(matches!(
        classic_pat,
        Err(CopilotError::UnsupportedToken(_))
    ));

    let installation_token = CopilotProvider::builder().github_token("ghs_installation_example");
    assert!(matches!(
        installation_token,
        Err(CopilotError::UnsupportedToken(_))
    ));

    let empty_token = CopilotProvider::builder().github_token("   ");
    assert!(matches!(empty_token, Err(CopilotError::InvalidAuth(_))));

    // Direct private Copilot HTTP endpoints must never be accepted.
    let private_https =
        CopilotProvider::builder().server_url("https://api.githubcopilot.com".parse().unwrap());
    assert!(matches!(
        private_https,
        Err(CopilotError::InvalidServerUrl { .. })
    ));

    let path_url =
        CopilotProvider::builder().server_url("http://127.0.0.1:4321/v1".parse().unwrap());
    assert!(matches!(
        path_url,
        Err(CopilotError::InvalidServerUrl { .. })
    ));

    // Connection tokens cannot be used with spawned stdio mode.
    let invalid_stdio = CopilotProvider::builder()
        .connection_token("local-loopback-secret")
        .unwrap()
        .build();
    assert!(matches!(invalid_stdio, Err(CopilotError::InvalidAuth(_))));
}

#[tokio::test]
async fn list_models_caches_capabilities_and_context_windows() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let calls = Arc::new(Mutex::new(Vec::<String>::new()));
    let recorded = Arc::clone(&calls);

    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);

        while let Some(frame) = read_rpc_frame(&mut reader).await {
            let id = frame["id"].as_u64().unwrap();
            let method = frame["method"].as_str().unwrap().to_owned();
            recorded.lock().unwrap().push(method.clone());

            match method.as_str() {
                "connect" => {
                    assert_eq!(frame["params"]["token"], "loopback-conn-token");
                    assert_eq!(frame["params"]["clientInfo"]["name"], "flashmind");
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "protocolVersion": 4 }
                        }),
                    )
                    .await;
                }
                "models.list" => {
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "models": [
                                    {
                                        "id": "claude-sonnet-4.5",
                                        "name": "Claude Sonnet 4.5",
                                        "capabilities": {
                                            "supports": {
                                                "vision": true,
                                                "toolCalls": true,
                                                "reasoningEffort": true
                                            },
                                            "limits": {
                                                "maxContextWindowTokens": 200000,
                                                "maxOutputTokens": 16384
                                            }
                                        }
                                    }
                                ]
                            }
                        }),
                    )
                    .await;
                }
                other => panic!("unexpected RPC method: {other}"),
            }
        }
    });

    let provider = CopilotProvider::builder()
        .server_url(format!("tcp://127.0.0.1:{port}").parse().unwrap())
        .unwrap()
        .auth_token("loopback-conn-token")
        .unwrap()
        .build()
        .unwrap();

    let models = tokio::time::timeout(Duration::from_secs(5), provider.list_models())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "claude-sonnet-4.5");
    assert_eq!(models[0].context_length, Some(200_000));
    assert_eq!(models[0].max_completion_tokens, Some(16_384));
    assert!(models[0].capabilities.images);
    assert!(models[0].capabilities.tool_calling);
    assert!(models[0].capabilities.reasoning);

    // Subsequent context_window and capabilities queries hit the populated caches without extra RPCs.
    let sonnet_model: Model = "copilot:claude-sonnet-4.5".parse().unwrap();
    assert_eq!(provider.context_window(&sonnet_model).await, Some(200_000));
    let caps = provider.capabilities(&sonnet_model).await;
    assert!(caps.images && caps.reasoning && caps.tool_calling);
    assert_eq!(*calls.lock().unwrap(), vec!["connect", "models.list"]);

    drop(provider);
    let _ = server.await;
}

#[tokio::test]
async fn streaming_completion_sends_isolated_session_and_attachments() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let deleted_sessions = Arc::new(Mutex::new(Vec::<String>::new()));
    let deleted_clone = Arc::clone(&deleted_sessions);

    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);

        while let Some(frame) = read_rpc_frame(&mut reader).await {
            let id = frame["id"].as_u64().unwrap();
            let method = frame["method"].as_str().unwrap();

            match method {
                "connect" => {
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "protocolVersion": 4 }
                        }),
                    )
                    .await;
                }
                "session.create" => {
                    let params = &frame["params"];
                    assert_eq!(params["model"], "gpt-5.4");
                    assert_eq!(params["systemMessage"]["mode"], "replace");
                    assert_eq!(params["systemMessage"]["content"], "Answer concisely.");
                    assert_eq!(params["enableConfigDiscovery"], false);
                    assert_eq!(params["permissions"]["request"], false);
                    assert_eq!(params["tools"]["availableTools"], json!([]));
                    assert_eq!(params["inference"]["reasoningEffort"], "high");
                    assert_eq!(params["inference"]["reasoningSummary"], "concise");
                    assert_eq!(params["github"]["token"], "ghu_example_token");

                    let session_id = params["sessionId"].as_str().unwrap();
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "sessionId": session_id }
                        }),
                    )
                    .await;
                }
                "session.send" => {
                    let params = &frame["params"];
                    let session_id = params["sessionId"].as_str().unwrap().to_owned();
                    assert_eq!(params["prompt"], "Describe this diagram.");
                    assert_eq!(
                        params["attachments"],
                        json!([{
                            "type": "blob",
                            "data": "cG5n",
                            "mimeType": "image/png",
                            "displayName": "attachment-1.png"
                        }])
                    );

                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "messageId": "msg-1" }
                        }),
                    )
                    .await;

                    // Sub-agent events with a non-empty agentId must be ignored by the root stream.
                    let mut subagent_event = session_event_frame(
                        &session_id,
                        "assistant.message_delta",
                        json!({ "messageId": "sub-1", "deltaContent": "IGNORED" }),
                    );
                    subagent_event["params"]["event"]["agentId"] = json!("subagent-1");
                    write_rpc_frame(&mut write_half, &subagent_event).await;

                    write_rpc_frame(
                        &mut write_half,
                        &session_event_frame(
                            &session_id,
                            "assistant.reasoning_delta",
                            json!({ "reasoningId": "r-1", "deltaContent": "Inspecting image..." }),
                        ),
                    )
                    .await;
                    write_rpc_frame(
                        &mut write_half,
                        &session_event_frame(
                            &session_id,
                            "assistant.message_delta",
                            json!({ "messageId": "m-1", "deltaContent": "It shows " }),
                        ),
                    )
                    .await;
                    write_rpc_frame(
                        &mut write_half,
                        &session_event_frame(
                            &session_id,
                            "assistant.message_delta",
                            json!({ "messageId": "m-1", "deltaContent": "a flowchart." }),
                        ),
                    )
                    .await;
                    write_rpc_frame(
                        &mut write_half,
                        &session_event_frame(
                            &session_id,
                            "assistant.message",
                            json!({
                                "messageId": "m-1",
                                "content": "It shows a flowchart."
                            }),
                        ),
                    )
                    .await;
                    write_rpc_frame(
                        &mut write_half,
                        &session_event_frame(
                            &session_id,
                            "assistant.usage",
                            json!({
                                "model": "gpt-5.4",
                                "inputTokens": 120,
                                "outputTokens": 30,
                                "reasoningTokens": 12,
                                "cacheReadTokens": 80,
                                "cacheWriteTokens": 40,
                                "finishReason": "stop"
                            }),
                        ),
                    )
                    .await;
                    write_rpc_frame(
                        &mut write_half,
                        &session_event_frame(&session_id, "session.idle", json!({})),
                    )
                    .await;
                }
                "session.delete" => {
                    let sid = frame["params"]["sessionId"].as_str().unwrap().to_owned();
                    deleted_clone.lock().unwrap().push(sid);
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "success": true }
                        }),
                    )
                    .await;
                }
                other => panic!("unexpected RPC method: {other}"),
            }
        }
    });

    let provider = CopilotProvider::builder()
        .tcp("127.0.0.1", port)
        .auth_token("ghu_example_token")
        .unwrap()
        .build()
        .unwrap();

    let mut user_msg = Message::user("Describe this diagram.");
    user_msg.parts = Some(vec![ContentPart::Image {
        media_type: "image/png".to_owned(),
        data: "cG5n".to_owned(),
    }]);

    let model: Model = "copilot:gpt-5.4".parse().unwrap();
    let mut request =
        CompletionRequest::new(model, vec![Message::system("Answer concisely."), user_msg])
            .with_reasoning_summary(ReasoningSummary::Concise);
    request.reasoning = ReasoningLevel::High;

    let stream = provider.complete(request);
    tokio::pin!(stream);

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut usage = None;
    let mut finish = None;

    while let Some(item) = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .unwrap()
    {
        match item.unwrap() {
            StreamEvent::ReasoningDelta(delta) => reasoning.push_str(&delta),
            StreamEvent::ContentDelta(delta) => content.push_str(&delta),
            StreamEvent::Usage(u) => usage = Some(u),
            StreamEvent::Finished(reason) => finish = Some(reason),
            other => panic!("unexpected stream event: {other:?}"),
        }
    }

    assert_eq!(reasoning, "Inspecting image...");
    assert_eq!(content, "It shows a flowchart.");
    assert_eq!(finish, Some(FinishReason::Stop));
    let usage = usage.expect("usage event emitted");
    assert_eq!(usage.prompt_tokens, 120);
    assert_eq!(usage.completion_tokens, 30);
    assert_eq!(usage.total_tokens, 150);
    assert_eq!(usage.reasoning_tokens, 12);
    assert_eq!(usage.cache_read_tokens, 80);
    assert_eq!(usage.cache_creation_tokens, 40);
    assert_eq!(usage.response_model.as_deref(), Some("gpt-5.4"));
    assert_eq!(usage.provider.as_deref(), Some("copilot"));
    assert_eq!(deleted_sessions.lock().unwrap().len(), 1);

    drop(provider);
    let _ = server.await;
}

#[tokio::test]
async fn tool_call_round_resumes_parked_copilot_session_natively() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let created_count = Arc::new(Mutex::new(0usize));
    let created_clone = Arc::clone(&created_count);

    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);

        while let Some(frame) = read_rpc_frame(&mut reader).await {
            let id = frame["id"].as_u64().unwrap();
            let method = frame["method"].as_str().unwrap();

            match method {
                "connect" => {
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "protocolVersion": 4 }
                        }),
                    )
                    .await;
                }
                "session.create" => {
                    *created_clone.lock().unwrap() += 1;
                    let params = &frame["params"];
                    assert_eq!(
                        params["tools"]["availableTools"],
                        json!(["custom:get_weather"])
                    );
                    assert_eq!(params["tools"]["definitions"][0]["name"], "get_weather");
                    let sid = params["sessionId"].as_str().unwrap();
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "sessionId": sid }
                        }),
                    )
                    .await;
                }
                "session.send" => {
                    let sid = frame["params"]["sessionId"].as_str().unwrap().to_owned();
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "messageId": "msg-tool" }
                        }),
                    )
                    .await;

                    write_rpc_frame(
                        &mut write_half,
                        &session_event_frame(
                            &sid,
                            "assistant.message",
                            json!({
                                "messageId": "m-tool",
                                "content": "",
                                "toolRequests": [{
                                    "toolCallId": "call_weather_1",
                                    "name": "get_weather",
                                    "arguments": { "city": "Zurich" }
                                }]
                            }),
                        ),
                    )
                    .await;
                    write_rpc_frame(
                        &mut write_half,
                        &session_event_frame(
                            &sid,
                            "external_tool.requested",
                            json!({
                                "requestId": "req_ext_1",
                                "sessionId": sid,
                                "toolCallId": "call_weather_1",
                                "toolName": "get_weather",
                                "arguments": { "city": "Zurich" }
                            }),
                        ),
                    )
                    .await;
                }
                "session.tools.handlePendingToolCall" => {
                    let params = &frame["params"];
                    let sid = params["sessionId"].as_str().unwrap().to_owned();
                    assert_eq!(params["requestId"], "req_ext_1");
                    assert_eq!(params["result"], "18C and sunny");

                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {}
                        }),
                    )
                    .await;

                    write_rpc_frame(
                        &mut write_half,
                        &session_event_frame(
                            &sid,
                            "assistant.message_delta",
                            json!({ "messageId": "m-final", "deltaContent": "Zurich is 18C and sunny." }),
                        ),
                    )
                    .await;
                    write_rpc_frame(
                        &mut write_half,
                        &session_event_frame(&sid, "session.idle", json!({})),
                    )
                    .await;
                }
                "session.delete" => {
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "success": true }
                        }),
                    )
                    .await;
                }
                other => panic!("unexpected RPC method: {other}"),
            }
        }
    });

    let provider = CopilotProvider::builder()
        .tcp("127.0.0.1", port)
        .build()
        .unwrap();

    let tool = ToolDefinition {
        namespace: None,
        name: "get_weather".to_owned(),
        description: "Look up current weather".to_owned(),
        parameters: json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        }),
        deferred: false,
    };
    let flash_session = SessionId::new();
    let model: Model = "copilot:gpt-4.1".parse().unwrap();

    // First turn: model requests `get_weather`.
    let mut req1 = CompletionRequest::new(model.clone(), vec![Message::user("Weather in Zurich?")])
        .with_session_id(flash_session.clone());
    req1.tools = vec![tool.clone()];

    let mut events1 = Vec::new();
    let stream1 = provider.complete(req1);
    tokio::pin!(stream1);
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(5), stream1.next())
        .await
        .unwrap()
    {
        events1.push(ev.unwrap());
    }

    assert!(events1.iter().any(|ev| matches!(
        ev,
        StreamEvent::ToolCallStart { index: 0, id, name }
        if id == "call_weather_1" && name == "get_weather"
    )));
    assert!(events1.iter().any(|ev| matches!(
        ev,
        StreamEvent::ToolCallDelta { index: 0, arguments }
        if arguments == r#"{"city":"Zurich"}"#
    )));
    assert!(matches!(
        events1.last(),
        Some(StreamEvent::Finished(FinishReason::ToolCalls))
    ));

    // Second turn: Flashmind supplies the tool result; provider resumes the live Copilot session.
    let mut req2 = CompletionRequest::new(
        model,
        vec![
            Message::user("Weather in Zurich?"),
            Message::assistant_with_tool_calls(
                "",
                vec![ToolCall {
                    id: "call_weather_1".to_owned(),
                    name: "get_weather".to_owned(),
                    arguments: json!({ "city": "Zurich" }),
                }],
            ),
            Message::tool_result("call_weather_1", "18C and sunny"),
        ],
    )
    .with_session_id(flash_session);
    req2.tools = vec![tool];

    let mut answer = String::new();
    let mut finish2 = None;
    let stream2 = provider.complete(req2);
    tokio::pin!(stream2);
    while let Some(ev) = tokio::time::timeout(Duration::from_secs(5), stream2.next())
        .await
        .unwrap()
    {
        match ev.unwrap() {
            StreamEvent::ContentDelta(delta) => answer.push_str(&delta),
            StreamEvent::Finished(reason) => finish2 = Some(reason),
            _ => {}
        }
    }

    assert_eq!(answer, "Zurich is 18C and sunny.");
    assert_eq!(finish2, Some(FinishReason::Stop));
    assert_eq!(*created_count.lock().unwrap(), 1);

    drop(provider);
    let _ = server.await;
}

#[tokio::test]
async fn ping_fallback_legacy_protocol_and_session_error_propagation() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();

    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);

        while let Some(frame) = read_rpc_frame(&mut reader).await {
            let id = frame["id"].as_u64().unwrap();
            let method = frame["method"].as_str().unwrap();

            match method {
                "connect" => {
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32601, "message": "Method not found" }
                        }),
                    )
                    .await;
                }
                "ping" => {
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "message": "pong", "protocolVersion": 3 }
                        }),
                    )
                    .await;
                }
                "session.create" => {
                    // Protocol v3 uses flat `streaming: true` and `availableTools`.
                    assert_eq!(frame["params"]["streaming"], true);
                    assert_eq!(frame["params"]["availableTools"], json!([]));
                    let sid = frame["params"]["sessionId"].as_str().unwrap();
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "sessionId": sid }
                        }),
                    )
                    .await;
                }
                "session.send" => {
                    let sid = frame["params"]["sessionId"].as_str().unwrap().to_owned();
                    assert!(
                        frame["params"]["prompt"]
                            .as_str()
                            .unwrap()
                            .contains("<conversation_history>")
                    );
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "messageId": "msg-err" }
                        }),
                    )
                    .await;
                    write_rpc_frame(
                        &mut write_half,
                        &session_event_frame(
                            &sid,
                            "session.error",
                            json!({
                                "errorType": "authentication",
                                "message": "subscription sign-in required"
                            }),
                        ),
                    )
                    .await;
                }
                "session.delete" => {
                    write_rpc_frame(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "success": true }
                        }),
                    )
                    .await;
                }
                other => panic!("unexpected method: {other}"),
            }
        }
    });

    let provider = CopilotProvider::builder()
        .tcp("127.0.0.1", port)
        .build()
        .unwrap();

    let request = CompletionRequest::new(
        "copilot:gpt-4.1".parse().unwrap(),
        vec![
            Message::user("First question"),
            Message::assistant("First answer"),
            Message::user("Second question"),
        ],
    );

    let mut stream = provider.complete(request);
    let item = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .unwrap()
        .unwrap();
    let error = item.expect_err("session.error must surface as stream error");
    assert!(
        error.to_string().contains("subscription sign-in required"),
        "{error}"
    );

    drop(stream);
    drop(provider);
    let _ = server.await;
}

#[tokio::test]
async fn spawned_stdio_passes_token_via_env_flag_not_argv() {
    let mock_script = r#"
import json, os, sys

assert "--server" in sys.argv
assert "--stdio" in sys.argv
assert "--no-auto-update" in sys.argv
assert "--no-auto-login" in sys.argv
idx = sys.argv.index("--auth-token-env")
env_name = sys.argv[idx + 1]
assert env_name == "COPILOT_SDK_AUTH_TOKEN"
assert "gho_example_secret" not in sys.argv
token = os.environ.get(env_name, "")
assert token == "gho_example_secret"

def read_frame():
    length = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        s = line.decode("utf-8").strip()
        if not s:
            break
        if s.lower().startswith("content-length:"):
            length = int(s.split(":", 1)[1].strip())
    body = sys.stdin.buffer.read(length)
    return json.loads(body.decode("utf-8"))

def write_frame(obj):
    raw = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("utf-8") + raw)
    sys.stdout.buffer.flush()

while True:
    msg = read_frame()
    if msg is None:
        break
    mid = msg["id"]
    method = msg["method"]
    if method == "connect":
        write_frame({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 4}})
    elif method == "models.list":
        write_frame({"jsonrpc": "2.0", "id": mid, "result": {"models": [{"id": "auto", "name": "Auto"}]}})
"#;

    let provider = CopilotProvider::builder()
        .cli_command("python3", ["-u", "-c", mock_script])
        .github_token("gho_example_secret")
        .unwrap()
        .build()
        .unwrap();

    let models = tokio::time::timeout(Duration::from_secs(5), provider.list_models())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "auto");
}

#[cfg(unix)]
#[tokio::test]
async fn interactive_login_checks_auth_without_sending_a_prompt() {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().unwrap();
    let script = r#"#!/bin/sh
set -eu

if [ "$*" = login ]; then
    case "${0##*/}" in
        failed) exit 7 ;;
    esac
    touch "$0.signed-in"
    exit
fi

[ "$*" = "--server --stdio --no-auto-update" ]
[ -f "$0.signed-in" ]

request() {
    read -r header
    read -r separator
    size=$(printf '%s' "${header#Content-Length: }" | tr -d '\r')
    head -c "$size"
}

reply() {
    printf 'Content-Length: %s\r\n\r\n%s' "${#1}" "$1"
}

case "$(request)" in
    *'"method":"connect"'*) reply '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":4}}' ;;
    *) exit 8 ;;
esac
case "$(request)" in
    *'"method":"auth.getStatus"'*)
        case "${0##*/}" in
            signed-in) reply '{"jsonrpc":"2.0","id":2,"result":{"isAuthenticated":true}}' ;;
            signed-out) reply '{"jsonrpc":"2.0","id":2,"result":{"isAuthenticated":false}}' ;;
            legacy) reply '{"jsonrpc":"2.0","id":2,"error":{"code":-32601,"message":"Method not found"}}' ;;
        esac ;;
    *) exit 9 ;;
esac
"#;

    for name in ["signed-in", "signed-out", "legacy", "failed"] {
        let program = directory.path().join(name);
        fs::write(&program, script).unwrap();
        fs::set_permissions(&program, fs::Permissions::from_mode(0o700)).unwrap();
        let result = super::login(&program).await;
        match name {
            "signed-in" => assert!(matches!(result, Ok(true)), "{result:?}"),
            "signed-out" => assert!(
                matches!(result, Err(CopilotError::InvalidAuth(_))),
                "{result:?}"
            ),
            "legacy" => assert!(matches!(result, Ok(false)), "{result:?}"),
            "failed" => assert!(
                matches!(result, Err(CopilotError::LoginFailed(status)) if status.code() == Some(7)),
                "{result:?}"
            ),
            _ => unreachable!(),
        }
    }
}
