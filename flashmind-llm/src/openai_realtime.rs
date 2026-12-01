//! Realtime voice sessions over the OpenAI Realtime WebSocket API.
//!
//! The session connects to `wss://api.openai.com/v1/realtime?model=...` with a
//! bearer token, sends one `session.update` (24 kHz PCM both ways, server VAD,
//! input transcription, function tools), then streams `input_audio_buffer.append`
//! events up and maps server events to [`VoiceEvent`].

use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::SinkExt;
use reqwest::header::{AUTHORIZATION, HeaderValue};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_rustls::TlsConnector;
use url::Url;
use yawc::close::CloseCode;
use yawc::{Frame, HttpRequestBuilder, OpCode, Options, TcpWebSocket, WebSocket};

use crate::http::websocket_tls_config;
use crate::voice::{
    COMMAND_QUEUE, EVENT_QUEUE, VoiceCommand, VoiceEvent, VoiceSession, VoiceSessionConfig,
};

/// Model used when [`VoiceSessionConfig::model`] is empty.
pub const OPENAI_REALTIME_DEFAULT_MODEL: &str = "gpt-realtime";
const OPENAI_REALTIME_URL: &str = "wss://api.openai.com/v1/realtime";
const SAMPLE_RATE: u32 = 24_000;
const TRANSCRIPTION_MODEL: &str = "gpt-4o-mini-transcribe";
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
const CLOSE_TIMEOUT: Duration = Duration::from_secs(5);

/// Open an OpenAI Realtime voice session.
pub async fn openai_realtime(
    api_key: &SecretString,
    config: VoiceSessionConfig,
) -> anyhow::Result<VoiceSession> {
    let model = if config.model.is_empty() {
        OPENAI_REALTIME_DEFAULT_MODEL
    } else {
        &config.model
    };
    let mut url = Url::parse(OPENAI_REALTIME_URL).context("building the OpenAI Realtime URL")?;
    url.query_pairs_mut().append_pair("model", model);

    let mut auth = HeaderValue::from_str(&format!("Bearer {}", api_key.expose_secret()))
        .context("the OpenAI API key is not a valid header value")?;
    auth.set_sensitive(true);

    let connect = WebSocket::connect(url)
        .with_connector(TlsConnector::from(websocket_tls_config()))
        .with_options(
            Options::default()
                .with_low_latency_compression()
                .with_no_delay(),
        )
        .with_request(HttpRequestBuilder::new().header(AUTHORIZATION, auth));
    let mut socket = tokio::time::timeout(HANDSHAKE_TIMEOUT, connect)
        .await
        .context("timed out connecting to OpenAI Realtime")?
        .context("connecting to OpenAI Realtime")?;

    let update = openai_session_update(&config).to_string();
    socket
        .send(Frame::text(update))
        .await
        .context("configuring the OpenAI Realtime session")?;
    tracing::debug!(model = %model, "OpenAI Realtime session open");

    let (commands_tx, commands_rx) = mpsc::channel(COMMAND_QUEUE);
    let (events_tx, events_rx) = mpsc::channel(EVENT_QUEUE);
    let task = tokio::spawn(run_session(socket, commands_rx, events_tx));

    Ok(VoiceSession::from_parts(
        SAMPLE_RATE,
        SAMPLE_RATE,
        commands_tx,
        events_rx,
        task,
    ))
}

// ---------------------------------------------------------------------------
// Wire mapping
// ---------------------------------------------------------------------------

/// Build the `session.update` event for `config`.
fn openai_session_update(config: &VoiceSessionConfig) -> Value {
    let tools: Vec<Value> = config
        .tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            })
        })
        .collect();

    let mut output = json!({ "format": { "type": "audio/pcm", "rate": SAMPLE_RATE } });
    if let Some(voice) = &config.voice {
        output["voice"] = json!(voice);
    }

    json!({
        "type": "session.update",
        "session": {
            "type": "realtime",
            "instructions": config.instructions,
            "tools": tools,
            "tool_choice": "auto",
            "audio": {
                "input": {
                    "format": { "type": "audio/pcm", "rate": SAMPLE_RATE },
                    "transcription": { "model": TRANSCRIPTION_MODEL },
                    "turn_detection": { "type": "server_vad" },
                },
                "output": output,
            },
        },
    })
}

/// Playback bookkeeping carried across server events.
#[derive(Debug, Default)]
struct OpenAiState {
    /// Item that carried the current response's audio, the target of a truncate.
    /// Kept after `response.done` (audio plays slower than it arrives), cleared
    /// when the next response starts or a truncate is sent.
    last_audio_item: Option<String>,
}

#[derive(Deserialize)]
struct ServerEvent {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    delta: Option<String>,
    #[serde(default)]
    transcript: Option<String>,
    #[serde(default)]
    item_id: Option<String>,
    #[serde(default)]
    call_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

/// Map one server event to zero or more [`VoiceEvent`] values.
///
/// Unknown or unreadable events give no output. `error` events are handled by
/// [`decode_openai_event`].
fn parse_openai_event(json: &str, state: &mut OpenAiState) -> Vec<VoiceEvent> {
    let event = match serde_json::from_str::<ServerEvent>(json) {
        Ok(event) => event,
        Err(error) => {
            tracing::warn!(%error, bytes = json.len(), "Unreadable OpenAI realtime event");
            return Vec::new();
        }
    };

    match event.kind.as_str() {
        "session.updated" => vec![VoiceEvent::Ready],
        "input_audio_buffer.speech_started" => vec![VoiceEvent::UserSpeechStarted],
        "conversation.item.input_audio_transcription.delta" => event
            .delta
            .map(|text| VoiceEvent::UserTranscript { text, done: false })
            .into_iter()
            .collect(),
        "conversation.item.input_audio_transcription.completed" => event
            .transcript
            .map(|text| VoiceEvent::UserTranscript { text, done: true })
            .into_iter()
            .collect(),
        "response.output_audio.delta" => {
            let Some(delta) = event.delta else {
                return Vec::new();
            };
            match STANDARD.decode(delta) {
                Ok(pcm) => {
                    if event.item_id.is_some() {
                        state.last_audio_item = event.item_id;
                    }
                    vec![VoiceEvent::AgentAudio {
                        pcm: Bytes::from(pcm),
                    }]
                }
                Err(error) => vec![VoiceEvent::Warning(format!(
                    "undecodable OpenAI audio chunk: {error}"
                ))],
            }
        }
        "response.output_audio_transcript.delta" => event
            .delta
            .map(|text| VoiceEvent::AgentTranscript { text, done: false })
            .into_iter()
            .collect(),
        "response.output_audio_transcript.done" => event
            .transcript
            .map(|text| VoiceEvent::AgentTranscript { text, done: true })
            .into_iter()
            .collect(),
        "response.function_call_arguments.done" => {
            let (Some(call_id), Some(name)) = (event.call_id, event.name) else {
                return Vec::new();
            };
            let raw = event.arguments.unwrap_or_default();
            let arguments = if raw.trim().is_empty() {
                json!({})
            } else {
                serde_json::from_str(&raw).unwrap_or(Value::String(raw))
            };
            vec![VoiceEvent::ToolCall {
                call_id,
                name,
                arguments,
            }]
        }
        "response.created" => {
            state.last_audio_item = None;
            Vec::new()
        }
        "response.done" => vec![VoiceEvent::TurnDone],
        _ => Vec::new(),
    }
}

/// Error codes that end the session. Every other `error` event is recoverable
/// (for example `conversation_already_has_active_response`) and becomes a
/// [`VoiceEvent::Warning`].
const FATAL_ERROR_CODES: &[&str] = &[
    "invalid_api_key",
    "authentication_error",
    "session_expired",
    "insufficient_quota",
];

/// Like [`parse_openai_event`], but handles `error` events: fatal codes fail
/// the session, anything else is a warning.
fn decode_openai_event(json: &str, state: &mut OpenAiState) -> anyhow::Result<Vec<VoiceEvent>> {
    #[derive(Deserialize)]
    struct Envelope {
        #[serde(rename = "type")]
        kind: String,
        #[serde(default)]
        error: Option<WireError>,
    }
    #[derive(Deserialize)]
    struct WireError {
        #[serde(default)]
        code: Option<String>,
        #[serde(default)]
        message: Option<String>,
    }

    if let Ok(Envelope { kind, error }) = serde_json::from_str::<Envelope>(json)
        && kind == "error"
    {
        let error = error.unwrap_or(WireError {
            code: None,
            message: None,
        });
        let code = error.code.unwrap_or_default();
        let message = error.message.unwrap_or_default();
        if FATAL_ERROR_CODES.contains(&code.as_str()) {
            bail!("OpenAI realtime error ({code}): {message}");
        }

        return Ok(vec![VoiceEvent::Warning(format!("{code}: {message}"))]);
    }

    Ok(parse_openai_event(json, state))
}

fn command_message(command: VoiceCommand, state: &mut OpenAiState) -> Vec<Value> {
    match command {
        VoiceCommand::Audio(pcm) => vec![json!({
            "type": "input_audio_buffer.append",
            "audio": STANDARD.encode(pcm),
        })],
        VoiceCommand::ToolResult { call_id, output } => vec![
            json!({
                "type": "conversation.item.create",
                "item": { "type": "function_call_output", "call_id": call_id, "output": output },
            }),
            json!({ "type": "response.create" }),
        ],
        VoiceCommand::Interrupted { played_ms } => {
            let mut messages = vec![json!({ "type": "response.cancel" })];
            if let Some(item_id) = state.last_audio_item.take() {
                messages.push(json!({
                    "type": "conversation.item.truncate",
                    "item_id": item_id,
                    "content_index": 0,
                    "audio_end_ms": played_ms,
                }));
            }
            messages
        }
        VoiceCommand::Close => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

async fn run_session(
    mut socket: TcpWebSocket,
    mut commands: mpsc::Receiver<VoiceCommand>,
    events: mpsc::Sender<anyhow::Result<VoiceEvent>>,
) {
    let mut state = OpenAiState::default();

    let outcome: anyhow::Result<()> = loop {
        tokio::select! {
            () = events.closed() => break Ok(()),
            command = commands.recv() => {
                let Some(command) = command else { break Ok(()) };
                if matches!(command, VoiceCommand::Close) {
                    break Ok(());
                }
                if let Err(error) = send_all(&mut socket, command_message(command, &mut state)).await {
                    break Err(error);
                }
            }
            frame = socket.next_frame() => {
                let frame = match frame {
                    Ok(frame) => frame,
                    Err(error) if error.is_closed() => {
                        break Err(anyhow!("the OpenAI realtime connection closed"));
                    }
                    Err(error) => {
                        break Err(anyhow::Error::new(error).context("reading from OpenAI realtime"));
                    }
                };
                match frame.opcode() {
                    OpCode::Text => {}
                    OpCode::Close => {
                        if matches!(frame.close_code(), None | Some(CloseCode::Normal)) {
                            break Ok(());
                        }
                        break Err(anyhow!("OpenAI closed the realtime session: {:?}", frame.close_code()));
                    }
                    _ => continue,
                }
                match decode_openai_event(frame.as_str(), &mut state) {
                    Ok(parsed) => {
                        let mut open = true;
                        for event in parsed {
                            if events.send(Ok(event)).await.is_err() {
                                open = false;
                                break;
                            }
                        }
                        if !open {
                            break Ok(());
                        }
                    }
                    Err(error) => break Err(error),
                }
            }
        }
    };

    if let Err(error) = outcome {
        tracing::debug!(
            error = format!("{error:#}"),
            "OpenAI realtime session failed"
        );
        let _ = events.send(Err(error)).await;
    }
    let _ = tokio::time::timeout(CLOSE_TIMEOUT, socket.close()).await;
}

async fn send_all(socket: &mut TcpWebSocket, messages: Vec<Value>) -> anyhow::Result<()> {
    for message in messages {
        socket
            .send(Frame::text(message.to_string()))
            .await
            .context("sending to OpenAI realtime")?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::voice::VoiceTool;

    fn parse(value: Value, state: &mut OpenAiState) -> Vec<VoiceEvent> {
        parse_openai_event(&value.to_string(), state)
    }

    #[test]
    fn speech_started_maps_to_barge_in() {
        let mut state = OpenAiState::default();
        let events = parse(
            json!({"type": "input_audio_buffer.speech_started"}),
            &mut state,
        );
        assert_eq!(events, vec![VoiceEvent::UserSpeechStarted]);
    }

    #[test]
    fn audio_delta_decodes_and_tracks_item() {
        let mut state = OpenAiState::default();
        let events = parse(
            json!({
                "type": "response.output_audio.delta",
                "item_id": "item_9",
                "delta": STANDARD.encode([1u8, 2, 3, 4]),
            }),
            &mut state,
        );
        assert_eq!(
            events,
            vec![VoiceEvent::AgentAudio {
                pcm: Bytes::from_static(&[1, 2, 3, 4])
            }]
        );
        assert_eq!(state.last_audio_item.as_deref(), Some("item_9"));
    }

    #[test]
    fn function_call_arguments_are_parsed() {
        let mut state = OpenAiState::default();
        let events = parse(
            json!({
                "type": "response.function_call_arguments.done",
                "call_id": "call_1",
                "name": "ask_assistant",
                "arguments": "{\"request\":\"how is beep\"}",
            }),
            &mut state,
        );
        assert_eq!(
            events,
            vec![VoiceEvent::ToolCall {
                call_id: "call_1".into(),
                name: "ask_assistant".into(),
                arguments: json!({"request": "how is beep"}),
            }]
        );
    }

    #[test]
    fn transcripts_and_lifecycle_events_map() {
        let mut state = OpenAiState::default();
        assert_eq!(
            parse(json!({"type": "session.updated"}), &mut state),
            vec![VoiceEvent::Ready]
        );
        assert_eq!(
            parse(
                json!({"type": "conversation.item.input_audio_transcription.delta", "delta": "hi"}),
                &mut state
            ),
            vec![VoiceEvent::UserTranscript {
                text: "hi".into(),
                done: false
            }]
        );
        assert_eq!(
            parse(
                json!({"type": "conversation.item.input_audio_transcription.completed", "transcript": "hi there"}),
                &mut state
            ),
            vec![VoiceEvent::UserTranscript {
                text: "hi there".into(),
                done: true
            }]
        );
        assert_eq!(
            parse(
                json!({"type": "response.output_audio_transcript.delta", "delta": "he"}),
                &mut state
            ),
            vec![VoiceEvent::AgentTranscript {
                text: "he".into(),
                done: false
            }]
        );
        assert_eq!(
            parse(
                json!({"type": "response.output_audio_transcript.done", "transcript": "hello"}),
                &mut state
            ),
            vec![VoiceEvent::AgentTranscript {
                text: "hello".into(),
                done: true
            }]
        );
        assert_eq!(
            parse(json!({"type": "response.done"}), &mut state),
            vec![VoiceEvent::TurnDone]
        );
    }

    #[test]
    fn unknown_and_unreadable_events_give_nothing() {
        let mut state = OpenAiState::default();
        assert!(parse(json!({"type": "rate_limits.updated"}), &mut state).is_empty());
        assert!(parse_openai_event("not json", &mut state).is_empty());
    }

    #[test]
    fn recoverable_errors_warn_and_fatal_errors_fail() {
        let mut state = OpenAiState::default();
        let fatal = json!({"type": "error", "error": {"type": "authentication_error", "code": "invalid_api_key", "message": "bad key"}});
        let error = decode_openai_event(&fatal.to_string(), &mut state).unwrap_err();
        assert!(error.to_string().contains("bad key"));

        let benign = json!({"type": "error", "error": {"code": "conversation_already_has_active_response", "message": "busy"}});
        assert_eq!(
            decode_openai_event(&benign.to_string(), &mut state).unwrap(),
            vec![VoiceEvent::Warning(
                "conversation_already_has_active_response: busy".into()
            )]
        );
    }

    #[test]
    fn session_update_carries_audio_format_voice_and_tools() {
        let config = VoiceSessionConfig {
            model: String::new(),
            voice: Some("marin".into()),
            instructions: "be brief".into(),
            tools: vec![VoiceTool {
                name: "ask_assistant".into(),
                description: "Ask the assistant".into(),
                parameters: json!({"type": "object", "properties": {"request": {"type": "string"}}}),
            }],
        };
        let update = openai_session_update(&config);
        let session = &update["session"];
        assert_eq!(update["type"], "session.update");
        assert_eq!(session["type"], "realtime");
        assert_eq!(session["instructions"], "be brief");
        assert_eq!(session["audio"]["input"]["format"]["type"], "audio/pcm");
        assert_eq!(session["audio"]["input"]["format"]["rate"], 24000);
        assert_eq!(session["audio"]["output"]["format"]["rate"], 24000);
        assert_eq!(session["audio"]["output"]["voice"], "marin");
        assert_eq!(
            session["audio"]["input"]["turn_detection"]["type"],
            "server_vad"
        );
        assert_eq!(
            session["audio"]["input"]["transcription"]["model"],
            "gpt-4o-mini-transcribe"
        );
        assert_eq!(session["tools"][0]["type"], "function");
        assert_eq!(session["tools"][0]["name"], "ask_assistant");
        assert_eq!(session["tools"][0]["parameters"]["type"], "object");
    }

    #[test]
    fn tool_result_and_interrupt_commands_build_wire_messages() {
        let mut state = OpenAiState::default();
        let messages = command_message(
            VoiceCommand::ToolResult {
                call_id: "c1".into(),
                output: "ok".into(),
            },
            &mut state,
        );
        assert_eq!(messages[0]["item"]["type"], "function_call_output");
        assert_eq!(messages[0]["item"]["call_id"], "c1");
        assert_eq!(messages[1]["type"], "response.create");

        let messages = command_message(VoiceCommand::Interrupted { played_ms: 700 }, &mut state);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["type"], "response.cancel");

        state.last_audio_item = Some("item_3".into());
        let messages = command_message(VoiceCommand::Interrupted { played_ms: 700 }, &mut state);
        assert_eq!(messages[1]["type"], "conversation.item.truncate");
        assert_eq!(messages[1]["item_id"], "item_3");
        assert_eq!(messages[1]["audio_end_ms"], 700);
    }

    fn audio_delta(item: &str) -> Value {
        json!({
            "type": "response.output_audio.delta",
            "item_id": item,
            "delta": STANDARD.encode([0u8, 0]),
        })
    }

    #[test]
    fn interrupt_after_response_done_still_truncates_that_item() {
        let mut state = OpenAiState::default();
        parse(audio_delta("item_1"), &mut state);
        parse(json!({"type": "response.done"}), &mut state);

        let messages = command_message(VoiceCommand::Interrupted { played_ms: 500 }, &mut state);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0]["type"], "response.cancel");
        assert_eq!(messages[1]["type"], "conversation.item.truncate");
        assert_eq!(messages[1]["item_id"], "item_1");
        assert_eq!(messages[1]["audio_end_ms"], 500);
    }

    #[test]
    fn interrupt_after_a_new_response_starts_does_not_truncate_the_old_item() {
        let mut state = OpenAiState::default();
        parse(audio_delta("item_1"), &mut state);
        parse(json!({"type": "response.done"}), &mut state);
        parse(json!({"type": "response.created"}), &mut state);

        let messages = command_message(VoiceCommand::Interrupted { played_ms: 500 }, &mut state);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["type"], "response.cancel");
    }
}
