//! Realtime voice sessions over the Gemini Live WebSocket API.
//!
//! The session connects to the `BidiGenerateContent` endpoint, sends one
//! `setup` message (AUDIO responses, voice, system instruction, function tools,
//! input and output transcription), then streams `realtimeInput` audio (16 kHz
//! PCM) up and maps server messages (24 kHz PCM audio) to [`VoiceEvent`].

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::SinkExt;
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_rustls::TlsConnector;
use url::Url;
use yawc::close::CloseCode;
use yawc::{Frame, OpCode, Options, TcpWebSocket, WebSocket};

use crate::http::{http_client, websocket_tls_config};
use crate::voice::{
    COMMAND_QUEUE, EVENT_QUEUE, VoiceCommand, VoiceEvent, VoiceSession, VoiceSessionConfig,
};

/// Model used when [`VoiceSessionConfig::model`] is empty.
pub const GEMINI_LIVE_DEFAULT_MODEL: &str = "gemini-3.1-flash-live-preview";
const GEMINI_LIVE_URL: &str = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent";
const GEMINI_MODELS_URL: &str = "https://generativelanguage.googleapis.com/v1beta/models";
const INPUT_RATE: u32 = 16_000;
const OUTPUT_RATE: u32 = 24_000;
const INPUT_MIME: &str = "audio/pcm;rate=16000";
const LIVE_METHOD: &str = "bidiGenerateContent";
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
const CLOSE_TIMEOUT: Duration = Duration::from_secs(5);

/// A Gemini model that supports the Live API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveModel {
    /// Model id without the `models/` prefix, as accepted by [`VoiceSessionConfig::model`].
    pub id: String,
    /// Human readable name.
    pub display_name: String,
}

/// List the Gemini models that support `bidiGenerateContent` (the Live API).
pub async fn list_live_models(api_key: &SecretString) -> anyhow::Result<Vec<LiveModel>> {
    let mut models = Vec::new();
    let mut page_token: Option<String> = None;

    loop {
        let mut request = http_client()
            .get(GEMINI_MODELS_URL)
            .header("x-goog-api-key", api_key.expose_secret())
            .query(&[("pageSize", "1000")]);
        if let Some(token) = &page_token {
            request = request.query(&[("pageToken", token.as_str())]);
        }
        let response = request.send().await.context("listing Gemini models")?;
        let status = response.status();
        if !status.is_success() {
            bail!("listing Gemini models failed with status {status}");
        }
        let body = response
            .text()
            .await
            .context("reading the Gemini model list")?;
        let (page, next) = parse_live_models(&body)?;
        models.extend(page);
        match next {
            Some(token) => page_token = Some(token),
            None => break,
        }
    }

    Ok(models)
}

/// Parse one page of `models.list`, keeping Live API models. Returns the next page token.
fn parse_live_models(body: &str) -> anyhow::Result<(Vec<LiveModel>, Option<String>)> {
    #[derive(Deserialize)]
    struct Page {
        #[serde(default)]
        models: Vec<WireModel>,
        #[serde(default, rename = "nextPageToken")]
        next_page_token: Option<String>,
    }
    #[derive(Deserialize)]
    struct WireModel {
        name: String,
        #[serde(default, rename = "displayName")]
        display_name: Option<String>,
        #[serde(default, rename = "supportedGenerationMethods")]
        methods: Vec<String>,
    }

    let page: Page = serde_json::from_str(body).context("parsing the Gemini model list")?;
    let models = page
        .models
        .into_iter()
        .filter(|model| model.methods.iter().any(|method| method == LIVE_METHOD))
        .map(|model| {
            let id = model
                .name
                .strip_prefix("models/")
                .unwrap_or(&model.name)
                .to_string();
            let display_name = model
                .display_name
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| id.clone());
            LiveModel { id, display_name }
        })
        .collect();

    Ok((
        models,
        page.next_page_token.filter(|token| !token.is_empty()),
    ))
}

/// Open a Gemini Live voice session.
pub async fn gemini_live(
    api_key: &SecretString,
    config: VoiceSessionConfig,
) -> anyhow::Result<VoiceSession> {
    let model = if config.model.is_empty() {
        GEMINI_LIVE_DEFAULT_MODEL
    } else {
        &config.model
    };
    let mut url = Url::parse(GEMINI_LIVE_URL).context("building the Gemini Live URL")?;
    url.query_pairs_mut()
        .append_pair("key", api_key.expose_secret());

    // The URL carries the API key: errors below must not echo it.
    let connect = WebSocket::connect(url)
        .with_connector(TlsConnector::from(websocket_tls_config()))
        .with_options(
            Options::default()
                .with_low_latency_compression()
                .with_no_delay(),
        );
    let mut socket = tokio::time::timeout(HANDSHAKE_TIMEOUT, connect)
        .await
        .context("timed out connecting to Gemini Live")?
        .context("connecting to Gemini Live")?;

    let setup = gemini_setup(&config).to_string();
    socket
        .send(Frame::text(setup))
        .await
        .context("configuring the Gemini Live session")?;
    tracing::debug!(model = %model, "Gemini Live session open");

    let state = GeminiState {
        non_blocking: supports_non_blocking(model),
        ..GeminiState::default()
    };
    let (commands_tx, commands_rx) = mpsc::channel(COMMAND_QUEUE);
    let (events_tx, events_rx) = mpsc::channel(EVENT_QUEUE);
    let task = tokio::spawn(run_session(socket, commands_rx, events_tx, state));

    Ok(VoiceSession::from_parts(
        INPUT_RATE,
        OUTPUT_RATE,
        commands_tx,
        events_rx,
        task,
    ))
}

// ---------------------------------------------------------------------------
// Wire mapping
// ---------------------------------------------------------------------------

/// Model id prefixes that reject `NON_BLOCKING` function declarations. The
/// Live API docs list `gemini-3.1-flash-live-preview` as unsupported.
const BLOCKING_ONLY_MODEL_PREFIXES: &[&str] = &["gemini-3.1-"];

fn supports_non_blocking(model: &str) -> bool {
    !BLOCKING_ONLY_MODEL_PREFIXES
        .iter()
        .any(|prefix| model.starts_with(prefix))
}

/// Build the `setup` message for `config`.
fn gemini_setup(config: &VoiceSessionConfig) -> Value {
    let model = if config.model.is_empty() {
        GEMINI_LIVE_DEFAULT_MODEL
    } else {
        &config.model
    };
    let non_blocking = supports_non_blocking(model);

    let mut generation = json!({ "responseModalities": ["AUDIO"] });
    if let Some(voice) = &config.voice {
        generation["speechConfig"] =
            json!({ "voiceConfig": { "prebuiltVoiceConfig": { "voiceName": voice } } });
    }

    let mut setup = json!({
        "model": format!("models/{model}"),
        "generationConfig": generation,
        "systemInstruction": { "parts": [{ "text": config.instructions }] },
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
    });

    if !config.tools.is_empty() {
        let declarations: Vec<Value> = config
            .tools
            .iter()
            .map(|tool| {
                let mut declaration = json!({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                });
                if non_blocking {
                    declaration["behavior"] = json!("NON_BLOCKING");
                }
                declaration
            })
            .collect();
        setup["tools"] = json!([{ "functionDeclarations": declarations }]);
    }

    json!({ "setup": setup })
}

/// State carried across server messages.
#[derive(Debug, Default)]
struct GeminiState {
    /// Function name by call id, needed to answer a call.
    call_names: HashMap<String, String>,
    /// Ids of calls the server cancelled; their results are dropped.
    cancelled: HashSet<String>,
    /// Whether tools were declared `NON_BLOCKING` (then results carry a scheduling hint).
    non_blocking: bool,
    /// User transcript chunks of the current turn, not yet finalized.
    user_text: String,
    /// Agent transcript chunks of the current turn, not yet finalized.
    agent_text: String,
}

impl GeminiState {
    fn finish_user(&mut self, out: &mut Vec<VoiceEvent>) {
        if !self.user_text.is_empty() {
            out.push(VoiceEvent::UserTranscript {
                text: std::mem::take(&mut self.user_text),
                done: true,
            });
        }
    }

    fn finish_agent(&mut self, out: &mut Vec<VoiceEvent>) {
        if !self.agent_text.is_empty() {
            out.push(VoiceEvent::AgentTranscript {
                text: std::mem::take(&mut self.agent_text),
                done: true,
            });
        }
    }
}

#[derive(Deserialize, Default)]
struct ServerMessage {
    #[serde(default, rename = "setupComplete")]
    setup_complete: Option<Value>,
    #[serde(default, rename = "serverContent")]
    server_content: Option<ServerContent>,
    #[serde(default, rename = "toolCall")]
    tool_call: Option<ToolCallMessage>,
    #[serde(default, rename = "toolCallCancellation")]
    tool_call_cancellation: Option<ToolCallCancellation>,
    #[serde(default, rename = "goAway")]
    go_away: Option<Value>,
}

#[derive(Deserialize, Default)]
struct ToolCallCancellation {
    #[serde(default)]
    ids: Vec<String>,
}

#[derive(Deserialize, Default)]
struct ServerContent {
    #[serde(default)]
    interrupted: bool,
    #[serde(default, rename = "turnComplete")]
    turn_complete: bool,
    #[serde(default, rename = "inputTranscription")]
    input_transcription: Option<Transcription>,
    #[serde(default, rename = "outputTranscription")]
    output_transcription: Option<Transcription>,
    #[serde(default, rename = "modelTurn")]
    model_turn: Option<ModelTurn>,
}

#[derive(Deserialize)]
struct Transcription {
    #[serde(default)]
    text: String,
}

#[derive(Deserialize, Default)]
struct ModelTurn {
    #[serde(default)]
    parts: Vec<Part>,
}

#[derive(Deserialize)]
struct Part {
    #[serde(default, rename = "inlineData")]
    inline_data: Option<InlineData>,
}

#[derive(Deserialize)]
struct InlineData {
    #[serde(default)]
    data: String,
}

#[derive(Deserialize, Default)]
struct ToolCallMessage {
    #[serde(default, rename = "functionCalls")]
    function_calls: Vec<FunctionCall>,
}

#[derive(Deserialize)]
struct FunctionCall {
    #[serde(default)]
    id: Option<String>,
    name: String,
    #[serde(default)]
    args: Option<Value>,
}

/// Map one server message to zero or more [`VoiceEvent`] values.
///
/// Unknown or unreadable messages give no output.
fn parse_gemini_event(json: &str, state: &mut GeminiState) -> Vec<VoiceEvent> {
    let message = match serde_json::from_str::<ServerMessage>(json) {
        Ok(message) => message,
        Err(error) => {
            tracing::warn!(%error, bytes = json.len(), "Unreadable Gemini Live message");
            return Vec::new();
        }
    };
    let mut out = Vec::new();

    if message.setup_complete.is_some() {
        out.push(VoiceEvent::Ready);
    }

    if let Some(content) = message.server_content {
        if content.interrupted {
            state.finish_agent(&mut out);
            out.push(VoiceEvent::UserSpeechStarted);
        }
        if let Some(Transcription { text }) = content.input_transcription
            && !text.is_empty()
        {
            state.user_text.push_str(&text);
            out.push(VoiceEvent::UserTranscript { text, done: false });
        }
        if let Some(turn) = content.model_turn {
            for part in turn.parts {
                let Some(inline) = part.inline_data else {
                    continue;
                };
                state.finish_user(&mut out);
                match STANDARD.decode(&inline.data) {
                    Ok(pcm) => out.push(VoiceEvent::AgentAudio {
                        pcm: Bytes::from(pcm),
                    }),
                    Err(error) => out.push(VoiceEvent::Warning(format!(
                        "undecodable Gemini audio chunk: {error}"
                    ))),
                }
            }
        }
        if let Some(Transcription { text }) = content.output_transcription
            && !text.is_empty()
        {
            state.finish_user(&mut out);
            state.agent_text.push_str(&text);
            out.push(VoiceEvent::AgentTranscript { text, done: false });
        }
        if content.turn_complete {
            state.finish_user(&mut out);
            state.finish_agent(&mut out);
            out.push(VoiceEvent::TurnDone);
        }
    }

    if let Some(call) = message.tool_call {
        state.finish_user(&mut out);
        for function in call.function_calls {
            let call_id = function.id.unwrap_or_else(|| function.name.clone());
            state
                .call_names
                .insert(call_id.clone(), function.name.clone());
            out.push(VoiceEvent::ToolCall {
                call_id,
                name: function.name,
                arguments: function.args.unwrap_or_else(|| json!({})),
            });
        }
    }

    if let Some(cancellation) = message.tool_call_cancellation {
        for id in cancellation.ids {
            state.call_names.remove(&id);
            state.cancelled.insert(id);
        }
    }

    if message.go_away.is_some() {
        out.push(VoiceEvent::Warning(
            "Gemini Live will disconnect soon".into(),
        ));
    }

    out
}

fn command_message(command: VoiceCommand, state: &mut GeminiState) -> Vec<Value> {
    match command {
        VoiceCommand::Audio(pcm) => vec![json!({
            "realtimeInput": {
                "audio": { "data": STANDARD.encode(pcm), "mimeType": INPUT_MIME },
            },
        })],
        VoiceCommand::ToolResult { call_id, output } => {
            if state.cancelled.remove(&call_id) {
                return Vec::new();
            }
            let name = state.call_names.remove(&call_id);
            if name.is_none() {
                tracing::warn!(call_id = %call_id, "Tool result for an unknown Gemini call");
            }
            let mut response = json!({ "output": output });
            if state.non_blocking {
                response["scheduling"] = json!("WHEN_IDLE");
            }
            let mut function = json!({ "id": call_id, "response": response });
            if let Some(name) = name {
                function["name"] = json!(name);
            }

            vec![json!({ "toolResponse": { "functionResponses": [function] } })]
        }
        // The server cancels the response and trims its own history on barge-in.
        VoiceCommand::Interrupted { .. } | VoiceCommand::Close => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

async fn run_session(
    mut socket: TcpWebSocket,
    mut commands: mpsc::Receiver<VoiceCommand>,
    events: mpsc::Sender<anyhow::Result<VoiceEvent>>,
    mut state: GeminiState,
) {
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
                        break Err(anyhow!("the Gemini Live connection closed"));
                    }
                    Err(error) => {
                        break Err(anyhow::Error::new(error).context("reading from Gemini Live"));
                    }
                };
                // Gemini sends its JSON messages as text or binary frames.
                let text = match frame.opcode() {
                    OpCode::Text | OpCode::Binary => match std::str::from_utf8(frame.payload()) {
                        Ok(text) => text,
                        Err(_) => continue,
                    },
                    OpCode::Close => {
                        if matches!(frame.close_code(), None | Some(CloseCode::Normal)) {
                            break Ok(());
                        }
                        let reason = frame.close_reason().ok().flatten().unwrap_or_default();
                        break Err(anyhow!(
                            "Gemini closed the live session ({:?}): {reason}",
                            frame.close_code()
                        ));
                    }
                    _ => continue,
                };
                let mut open = true;
                for event in parse_gemini_event(text, &mut state) {
                    if events.send(Ok(event)).await.is_err() {
                        open = false;
                        break;
                    }
                }
                if !open {
                    break Ok(());
                }
            }
        }
    };

    if let Err(error) = outcome {
        tracing::debug!(error = format!("{error:#}"), "Gemini Live session failed");
        let _ = events.send(Err(error)).await;
    }
    let _ = tokio::time::timeout(CLOSE_TIMEOUT, socket.close()).await;
}

async fn send_all(socket: &mut TcpWebSocket, messages: Vec<Value>) -> anyhow::Result<()> {
    for message in messages {
        socket
            .send(Frame::text(message.to_string()))
            .await
            .context("sending to Gemini Live")?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::voice::VoiceTool;

    fn parse(value: Value, state: &mut GeminiState) -> Vec<VoiceEvent> {
        parse_gemini_event(&value.to_string(), state)
    }

    fn config(model: &str) -> VoiceSessionConfig {
        VoiceSessionConfig {
            model: model.into(),
            voice: Some("Puck".into()),
            instructions: "be brief".into(),
            tools: vec![VoiceTool {
                name: "ask_assistant".into(),
                description: "Ask the assistant".into(),
                parameters: json!({"type": "object", "properties": {"request": {"type": "string"}}}),
            }],
        }
    }

    #[test]
    fn setup_complete_maps_to_ready() {
        let mut state = GeminiState::default();
        assert_eq!(
            parse(json!({"setupComplete": {}}), &mut state),
            vec![VoiceEvent::Ready]
        );
    }

    #[test]
    fn interrupted_maps_to_barge_in() {
        let mut state = GeminiState::default();
        assert_eq!(
            parse(json!({"serverContent": {"interrupted": true}}), &mut state),
            vec![VoiceEvent::UserSpeechStarted]
        );
    }

    #[test]
    fn inline_audio_decodes_every_part() {
        let mut state = GeminiState::default();
        let events = parse(
            json!({"serverContent": {"modelTurn": {"parts": [
                {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": STANDARD.encode([1u8, 2])}},
                {"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": STANDARD.encode([3u8, 4])}},
            ]}}}),
            &mut state,
        );
        assert_eq!(
            events,
            vec![
                VoiceEvent::AgentAudio {
                    pcm: Bytes::from_static(&[1, 2])
                },
                VoiceEvent::AgentAudio {
                    pcm: Bytes::from_static(&[3, 4])
                },
            ]
        );
    }

    #[test]
    fn bad_audio_warns() {
        let mut state = GeminiState::default();
        let events = parse(
            json!({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": "!!"}}]}}}),
            &mut state,
        );
        assert!(matches!(events.as_slice(), [VoiceEvent::Warning(_)]));
    }

    #[test]
    fn transcripts_stream_then_finish_on_turn_complete() {
        let mut state = GeminiState::default();
        assert_eq!(
            parse(
                json!({"serverContent": {"inputTranscription": {"text": "hi "}}}),
                &mut state
            ),
            vec![VoiceEvent::UserTranscript {
                text: "hi ".into(),
                done: false
            }]
        );
        assert_eq!(
            parse(
                json!({"serverContent": {"inputTranscription": {"text": "there"}}}),
                &mut state
            ),
            vec![VoiceEvent::UserTranscript {
                text: "there".into(),
                done: false
            }]
        );
        // Agent output starts: the user text is final.
        assert_eq!(
            parse(
                json!({"serverContent": {"outputTranscription": {"text": "Hel"}}}),
                &mut state
            ),
            vec![
                VoiceEvent::UserTranscript {
                    text: "hi there".into(),
                    done: true
                },
                VoiceEvent::AgentTranscript {
                    text: "Hel".into(),
                    done: false
                },
            ]
        );
        parse(
            json!({"serverContent": {"outputTranscription": {"text": "lo"}}}),
            &mut state,
        );
        assert_eq!(
            parse(json!({"serverContent": {"turnComplete": true}}), &mut state),
            vec![
                VoiceEvent::AgentTranscript {
                    text: "Hello".into(),
                    done: true
                },
                VoiceEvent::TurnDone,
            ]
        );
    }

    #[test]
    fn interrupt_finishes_the_agent_transcript() {
        let mut state = GeminiState::default();
        parse(
            json!({"serverContent": {"outputTranscription": {"text": "Hel"}}}),
            &mut state,
        );
        assert_eq!(
            parse(json!({"serverContent": {"interrupted": true}}), &mut state),
            vec![
                VoiceEvent::AgentTranscript {
                    text: "Hel".into(),
                    done: true
                },
                VoiceEvent::UserSpeechStarted,
            ]
        );
    }

    #[test]
    fn tool_call_maps_and_remembers_the_name() {
        let mut state = GeminiState::default();
        let events = parse(
            json!({"toolCall": {"functionCalls": [
                {"id": "fc_1", "name": "ask_assistant", "args": {"request": "status"}},
            ]}}),
            &mut state,
        );
        assert_eq!(
            events,
            vec![VoiceEvent::ToolCall {
                call_id: "fc_1".into(),
                name: "ask_assistant".into(),
                arguments: json!({"request": "status"}),
            }]
        );
        assert_eq!(
            state.call_names.get("fc_1").map(String::as_str),
            Some("ask_assistant")
        );
    }

    #[test]
    fn tool_call_cancellation_forgets_the_call() {
        let mut state = GeminiState::default();
        parse(
            json!({"toolCall": {"functionCalls": [{"id": "a", "name": "f"}, {"id": "b", "name": "g"}]}}),
            &mut state,
        );
        let events = parse(json!({"toolCallCancellation": {"ids": ["a"]}}), &mut state);
        assert!(events.is_empty());
        assert!(!state.call_names.contains_key("a"));
        assert!(state.call_names.contains_key("b"));
    }

    #[test]
    fn tool_results_for_cancelled_calls_are_dropped() {
        let mut state = GeminiState::default();
        parse(
            json!({"toolCall": {"functionCalls": [{"id": "a", "name": "f"}]}}),
            &mut state,
        );
        parse(json!({"toolCallCancellation": {"ids": ["a"]}}), &mut state);
        let result = |id: &str| VoiceCommand::ToolResult {
            call_id: id.into(),
            output: "ok".into(),
        };
        assert!(command_message(result("a"), &mut state).is_empty());
        assert!(!command_message(result("b"), &mut state).is_empty());
    }

    #[test]
    fn non_blocking_is_skipped_only_for_listed_prefixes() {
        assert!(!supports_non_blocking("gemini-3.1-flash-live-preview"));
        assert!(supports_non_blocking("gemini-3.8-live"));
        assert!(supports_non_blocking("gemini-2.5-flash-native-audio"));
    }

    #[test]
    fn go_away_warns_and_unknown_messages_give_nothing() {
        let mut state = GeminiState::default();
        assert!(matches!(
            parse(json!({"goAway": {"timeLeft": "30s"}}), &mut state).as_slice(),
            [VoiceEvent::Warning(_)]
        ));
        assert!(parse(json!({"sessionResumptionUpdate": {}}), &mut state).is_empty());
        assert!(parse_gemini_event("not json", &mut state).is_empty());
    }

    #[test]
    fn setup_carries_model_voice_instructions_and_tools() {
        let setup = gemini_setup(&config("gemini-3.8-live"));
        let setup = &setup["setup"];
        assert_eq!(setup["model"], "models/gemini-3.8-live");
        assert_eq!(setup["generationConfig"]["responseModalities"][0], "AUDIO");
        assert_eq!(
            setup["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"],
            "Puck"
        );
        assert_eq!(setup["systemInstruction"]["parts"][0]["text"], "be brief");
        assert!(setup["inputAudioTranscription"].is_object());
        assert!(setup["outputAudioTranscription"].is_object());
        let declaration = &setup["tools"][0]["functionDeclarations"][0];
        assert_eq!(declaration["name"], "ask_assistant");
        assert_eq!(declaration["behavior"], "NON_BLOCKING");
        assert_eq!(declaration["parameters"]["type"], "object");
    }

    #[test]
    fn setup_defaults_model_and_skips_non_blocking_where_unsupported() {
        let setup = gemini_setup(&config(""));
        assert_eq!(
            setup["setup"]["model"],
            format!("models/{GEMINI_LIVE_DEFAULT_MODEL}")
        );
        assert!(
            setup["setup"]["tools"][0]["functionDeclarations"][0]
                .get("behavior")
                .is_none()
        );

        let mut bare = config("gemini-3.8-live");
        bare.tools.clear();
        bare.voice = None;
        let setup = gemini_setup(&bare);
        assert!(setup["setup"].get("tools").is_none());
        assert!(
            setup["setup"]["generationConfig"]
                .get("speechConfig")
                .is_none()
        );
    }

    #[test]
    fn audio_and_tool_result_commands_build_wire_messages() {
        let mut state = GeminiState {
            non_blocking: true,
            ..GeminiState::default()
        };
        let messages =
            command_message(VoiceCommand::Audio(Bytes::from_static(&[9, 9])), &mut state);
        let audio = &messages[0]["realtimeInput"]["audio"];
        assert_eq!(audio["mimeType"], "audio/pcm;rate=16000");
        assert_eq!(audio["data"], STANDARD.encode([9u8, 9]));

        state
            .call_names
            .insert("fc_1".into(), "ask_assistant".into());
        let messages = command_message(
            VoiceCommand::ToolResult {
                call_id: "fc_1".into(),
                output: "ok".into(),
            },
            &mut state,
        );
        let function = &messages[0]["toolResponse"]["functionResponses"][0];
        assert_eq!(function["id"], "fc_1");
        assert_eq!(function["name"], "ask_assistant");
        assert_eq!(function["response"]["output"], "ok");
        assert_eq!(function["response"]["scheduling"], "WHEN_IDLE");

        assert!(command_message(VoiceCommand::Interrupted { played_ms: 5 }, &mut state).is_empty());
    }

    #[test]
    fn blocking_tool_results_have_no_scheduling() {
        let mut state = GeminiState::default();
        let messages = command_message(
            VoiceCommand::ToolResult {
                call_id: "x".into(),
                output: "ok".into(),
            },
            &mut state,
        );
        let function = &messages[0]["toolResponse"]["functionResponses"][0];
        assert!(function["response"].get("scheduling").is_none());
        assert!(function.get("name").is_none());
    }

    #[test]
    fn model_list_keeps_only_live_models() {
        let body = json!({
            "models": [
                {"name": "models/gemini-3.8-live", "displayName": "Gemini 3.8 Live",
                 "supportedGenerationMethods": ["bidiGenerateContent"]},
                {"name": "models/gemini-3.8-pro", "displayName": "Gemini 3.8 Pro",
                 "supportedGenerationMethods": ["generateContent"]},
                {"name": "models/unnamed-live",
                 "supportedGenerationMethods": ["countTokens", "bidiGenerateContent"]},
            ],
            "nextPageToken": "t2",
        })
        .to_string();
        let (models, next) = parse_live_models(&body).unwrap();
        assert_eq!(
            models,
            vec![
                LiveModel {
                    id: "gemini-3.8-live".into(),
                    display_name: "Gemini 3.8 Live".into()
                },
                LiveModel {
                    id: "unnamed-live".into(),
                    display_name: "unnamed-live".into()
                },
            ]
        );
        assert_eq!(next.as_deref(), Some("t2"));
    }
}
