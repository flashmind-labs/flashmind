//! Realtime voice sessions over the ElevenLabs Agents Platform WebSocket API.
//!
//! The session asks for a signed WebSocket URL (`get-signed-url`), connects,
//! sends one `conversation_initiation_client_data` with the prompt and voice
//! overrides, waits for `conversation_initiation_metadata` (which carries the
//! audio formats), then streams `user_audio_chunk` messages up and maps server
//! events to [`VoiceEvent`].
//!
//! [`create_voice_agent`] creates the agent the session talks to and
//! [`list_voices`] lists the voices it may speak with.

use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;
use futures_util::SinkExt;
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_rustls::TlsConnector;
use url::Url;
use yawc::close::CloseCode;
use yawc::{Frame, OpCode, Options, TcpWebSocket, WebSocket};

use super::provider::DEFAULT_BASE_URL;
use crate::http::{http_client_builder, websocket_tls_config};
use crate::voice::{
    COMMAND_QUEUE, EVENT_QUEUE, VoiceCommand, VoiceEvent, VoiceSession, VoiceSessionConfig,
    VoiceTool,
};

/// Name of the agent made by [`create_voice_agent`].
const AGENT_NAME: &str = "Beep voice";
/// Input rate used when the metadata names none.
const DEFAULT_RATE: u32 = 16_000;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
const CLOSE_TIMEOUT: Duration = Duration::from_secs(5);
const HTTP_TIMEOUT: Duration = Duration::from_secs(60);
const VOICE_PAGE_SIZE: u32 = 100;
const MAX_VOICE_PAGES: usize = 10;

/// A voice an ElevenLabs agent can speak with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElevenVoice {
    /// Identifier to pass as [`VoiceSessionConfig::voice`].
    pub voice_id: String,
    /// Display name.
    pub name: String,
    /// URL of a short audio sample, when ElevenLabs has one.
    pub preview_url: Option<String>,
}

/// Open a voice session with an existing ElevenLabs agent.
///
/// `config.instructions` and `config.voice` override the agent's prompt and
/// voice, which needs the overrides enabled on the agent (see
/// [`create_voice_agent`]). `config.model` is ignored and `config.tools` must
/// already exist on the agent as client tools.
pub async fn elevenlabs_agent(
    api_key: &SecretString,
    agent_id: &str,
    config: VoiceSessionConfig,
) -> anyhow::Result<VoiceSession> {
    let client = http_client()?;
    let url = signed_url(&client, api_key, agent_id).await?;

    let connect = WebSocket::connect(url)
        .with_connector(TlsConnector::from(websocket_tls_config()))
        .with_options(
            Options::default()
                .with_low_latency_compression()
                .with_no_delay(),
        );
    let mut socket = tokio::time::timeout(HANDSHAKE_TIMEOUT, connect)
        .await
        .context("timed out connecting to ElevenLabs Agents")?
        .context("connecting to ElevenLabs Agents")?;

    socket
        .send(Frame::text(agent_initiation_data(&config).to_string()))
        .await
        .context("configuring the ElevenLabs Agents session")?;
    let rates = tokio::time::timeout(HANDSHAKE_TIMEOUT, await_metadata(&mut socket))
        .await
        .context("timed out waiting for the ElevenLabs Agents session")??;
    tracing::debug!(
        input_rate = rates.input,
        output_rate = rates.output,
        "ElevenLabs Agents session open"
    );

    let (commands_tx, commands_rx) = mpsc::channel(COMMAND_QUEUE);
    let (events_tx, events_rx) = mpsc::channel(EVENT_QUEUE);
    let task = tokio::spawn(run_session(socket, commands_rx, events_tx));

    Ok(VoiceSession::from_parts(
        rates.input,
        rates.output,
        commands_tx,
        events_rx,
        task,
    ))
}

/// Create the agent that [`elevenlabs_agent`] talks to and return its id.
///
/// This writes to the caller's ElevenLabs account: one client tool per entry of
/// `config.tools`, then an agent named `Beep voice` using them, with the prompt
/// and voice overrides enabled. `config.instructions` and `config.voice` are
/// stored as the agent defaults.
pub async fn create_voice_agent(
    api_key: &SecretString,
    config: &VoiceSessionConfig,
) -> anyhow::Result<String> {
    let api = HttpAgentApi {
        client: http_client()?,
        api_key,
        config,
    };

    create_agent_with_tools(&api, &config.tools).await
}

/// The account calls [`create_agent_with_tools`] needs. A trait (not closures)
/// so the futures are provably `Send`, and so tests can fake the account.
trait AgentApi {
    fn create_tool(&self, tool: &VoiceTool) -> impl Future<Output = anyhow::Result<String>> + Send;
    fn create_agent(
        &self,
        tool_ids: &[String],
    ) -> impl Future<Output = anyhow::Result<String>> + Send;
    fn delete_tool(&self, id: &str) -> impl Future<Output = anyhow::Result<()>> + Send;
}

struct HttpAgentApi<'a> {
    client: Client,
    api_key: &'a SecretString,
    config: &'a VoiceSessionConfig,
}

impl AgentApi for HttpAgentApi<'_> {
    async fn create_tool(&self, tool: &VoiceTool) -> anyhow::Result<String> {
        #[derive(Deserialize)]
        struct Created {
            #[serde(default)]
            id: Option<String>,
        }

        let created: Created = send_json(
            self.client
                .post(api_url("v1/convai/tools")?)
                .json(&tool_create_body(tool)),
            self.api_key,
            "creating an ElevenLabs client tool",
        )
        .await?;

        created.id.filter(|id| !id.is_empty()).ok_or_else(|| {
            anyhow!(
                "ElevenLabs returned no id for the client tool {}",
                tool.name
            )
        })
    }

    async fn create_agent(&self, tool_ids: &[String]) -> anyhow::Result<String> {
        #[derive(Deserialize)]
        struct CreatedAgent {
            agent_id: String,
        }

        let created: CreatedAgent = send_json(
            self.client
                .post(api_url("v1/convai/agents/create")?)
                .json(&agent_create_body(self.config, tool_ids)),
            self.api_key,
            "creating the ElevenLabs agent",
        )
        .await?;

        Ok(created.agent_id)
    }

    async fn delete_tool(&self, id: &str) -> anyhow::Result<()> {
        self.client
            .delete(api_url(&format!("v1/convai/tools/{id}"))?)
            .header("xi-api-key", self.api_key.expose_secret())
            .send()
            .await
            .map_err(|error| anyhow!("{}", error.without_url()))?
            .error_for_status()
            .map_err(|error| anyhow!("{}", error.without_url()))?;

        Ok(())
    }
}

/// Create every tool, then the agent. If any step fails, delete the tools made
/// so far (best effort) and return the original error.
async fn create_agent_with_tools(
    api: &impl AgentApi,
    tools: &[VoiceTool],
) -> anyhow::Result<String> {
    let mut tool_ids: Vec<String> = Vec::with_capacity(tools.len());
    let mut result = Ok(String::new());
    for tool in tools {
        match api.create_tool(tool).await {
            Ok(id) => tool_ids.push(id),
            Err(error) => {
                result = Err(error);
                break;
            }
        }
    }
    if result.is_ok() {
        result = api.create_agent(&tool_ids).await;
    }

    if result.is_err() {
        for id in &tool_ids {
            if let Err(error) = api.delete_tool(id).await {
                tracing::debug!(
                    error = format!("{error:#}"),
                    "could not delete an ElevenLabs client tool"
                );
            }
        }
    }

    result
}

/// List the voices available to the account, in the order ElevenLabs returns
/// them. Follows pagination up to a fixed cap.
pub async fn list_voices(api_key: &SecretString) -> anyhow::Result<Vec<ElevenVoice>> {
    #[derive(Deserialize)]
    struct Page {
        #[serde(default)]
        voices: Vec<WireVoice>,
        #[serde(default)]
        has_more: bool,
        #[serde(default)]
        next_page_token: Option<String>,
    }
    #[derive(Deserialize)]
    struct WireVoice {
        voice_id: String,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        preview_url: Option<String>,
    }

    let client = http_client()?;
    let mut voices = Vec::new();
    let mut token: Option<String> = None;
    for page_number in 0..MAX_VOICE_PAGES {
        let mut url = api_url("v2/voices")?;
        url.query_pairs_mut()
            .append_pair("page_size", &VOICE_PAGE_SIZE.to_string());
        if let Some(token) = &token {
            url.query_pairs_mut().append_pair("next_page_token", token);
        }
        let page: Page = send_json(client.get(url), api_key, "listing ElevenLabs voices").await?;
        voices.extend(page.voices.into_iter().map(|voice| ElevenVoice {
            name: voice.name.unwrap_or_else(|| voice.voice_id.clone()),
            voice_id: voice.voice_id,
            preview_url: voice.preview_url.filter(|url| !url.is_empty()),
        }));
        match page.next_page_token {
            Some(next) if page.has_more && !next.is_empty() => {
                if page_number + 1 == MAX_VOICE_PAGES {
                    tracing::debug!(
                        voices = voices.len(),
                        "ElevenLabs voice list truncated at the page cap"
                    );
                }
                token = Some(next);
            }
            _ => break,
        }
    }

    Ok(voices)
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

fn http_client() -> anyhow::Result<Client> {
    http_client_builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(HTTP_TIMEOUT)
        .build()
        .context("building ElevenLabs HTTP client")
}

fn api_url(path: &str) -> anyhow::Result<Url> {
    Url::parse(DEFAULT_BASE_URL)
        .and_then(|base| base.join(path))
        .context("building the ElevenLabs URL")
}

/// Send `request` with the API key and decode the JSON reply. Errors carry the
/// status and `what` but never the URL or key.
async fn send_json<T: serde::de::DeserializeOwned>(
    request: reqwest::RequestBuilder,
    api_key: &SecretString,
    what: &str,
) -> anyhow::Result<T> {
    let response = request
        .header("xi-api-key", api_key.expose_secret())
        .send()
        .await
        .map_err(|error| anyhow!("{what} failed: {}", error.without_url()))?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        bail!("{what} failed ({status}): {}", truncate(&body, 300));
    }

    response.json().await.map_err(|error| {
        anyhow!(
            "{what} returned an unreadable reply: {}",
            error.without_url()
        )
    })
}

fn truncate(text: &str, max: usize) -> &str {
    match text.char_indices().nth(max) {
        Some((end, _)) => &text[..end],
        None => text,
    }
}

/// Ask ElevenLabs for a short-lived WebSocket URL for `agent_id`. The URL
/// embeds a token, so it is never logged or put in an error.
async fn signed_url(
    client: &Client,
    api_key: &SecretString,
    agent_id: &str,
) -> anyhow::Result<Url> {
    #[derive(Deserialize)]
    struct Signed {
        signed_url: String,
    }

    let mut url = api_url("v1/convai/conversation/get-signed-url")?;
    url.query_pairs_mut().append_pair("agent_id", agent_id);
    let signed: Signed = send_json(
        client.get(url),
        api_key,
        "requesting an ElevenLabs signed URL",
    )
    .await?;

    Url::parse(&signed.signed_url).map_err(|_| anyhow!("ElevenLabs returned an invalid signed URL"))
}

// ---------------------------------------------------------------------------
// Wire mapping
// ---------------------------------------------------------------------------

/// Build one client tool for `POST /v1/convai/tools`.
fn tool_create_body(tool: &VoiceTool) -> Value {
    json!({
        "tool_config": {
            "type": "client",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
            "expects_response": true,
            "response_timeout_secs": 120,
        },
    })
}

/// Build the `POST /v1/convai/agents/create` body.
fn agent_create_body(config: &VoiceSessionConfig, tool_ids: &[String]) -> Value {
    let mut tts = json!({});
    if let Some(voice) = &config.voice {
        tts["voice_id"] = json!(voice);
    }

    json!({
        "name": AGENT_NAME,
        "conversation_config": {
            "agent": {
                "prompt": {
                    "prompt": config.instructions,
                    "tool_ids": tool_ids,
                },
            },
            "tts": tts,
        },
        "platform_settings": {
            "overrides": {
                "conversation_config_override": {
                    "agent": { "prompt": { "prompt": true } },
                    "tts": { "voice_id": true },
                },
            },
        },
    })
}

/// Build the `conversation_initiation_client_data` message for `config`.
fn agent_initiation_data(config: &VoiceSessionConfig) -> Value {
    let mut over = json!({
        "agent": { "prompt": { "prompt": config.instructions } },
    });
    if let Some(voice) = &config.voice {
        over["tts"] = json!({ "voice_id": voice });
    }

    json!({
        "type": "conversation_initiation_client_data",
        "conversation_config_override": over,
    })
}

/// Sample rates of a session, from `conversation_initiation_metadata`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rates {
    input: u32,
    output: u32,
}

/// Sample rate of a `pcm_<rate>` format name. Other encodings (`ulaw_8000`)
/// give `None`.
fn pcm_rate(format: &str) -> Option<u32> {
    format.strip_prefix("pcm_")?.parse().ok()
}

/// What one server message means for the run loop.
#[derive(Debug, Default, PartialEq)]
struct Decoded {
    events: Vec<VoiceEvent>,
    /// A message to send back (the `pong` for a `ping`).
    reply: Option<Value>,
    /// Set by `conversation_initiation_metadata`.
    rates: Option<Result<Rates, String>>,
}

#[derive(Deserialize)]
struct ServerEvent {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    conversation_initiation_metadata_event: Option<MetadataEvent>,
    #[serde(default)]
    audio_event: Option<AudioEvent>,
    #[serde(default)]
    user_transcription_event: Option<UserTranscriptionEvent>,
    #[serde(default)]
    agent_response_event: Option<AgentResponseEvent>,
    #[serde(default)]
    client_tool_call: Option<ClientToolCall>,
    #[serde(default)]
    ping_event: Option<PingEvent>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    code: Option<Value>,
}

#[derive(Deserialize)]
struct MetadataEvent {
    #[serde(default)]
    agent_output_audio_format: Option<String>,
    #[serde(default)]
    user_input_audio_format: Option<String>,
}

#[derive(Deserialize)]
struct AudioEvent {
    #[serde(default)]
    audio_base_64: Option<String>,
}

#[derive(Deserialize)]
struct UserTranscriptionEvent {
    #[serde(default)]
    user_transcript: Option<String>,
}

#[derive(Deserialize)]
struct AgentResponseEvent {
    #[serde(default)]
    agent_response: Option<String>,
}

#[derive(Deserialize)]
struct ClientToolCall {
    tool_name: String,
    tool_call_id: String,
    #[serde(default)]
    parameters: Option<Value>,
}

#[derive(Deserialize)]
struct PingEvent {
    #[serde(default)]
    event_id: Option<Value>,
}

fn rates_from(metadata: MetadataEvent) -> Result<Rates, String> {
    let rate = |format: Option<String>| match format {
        None => Ok(DEFAULT_RATE),
        Some(format) => {
            pcm_rate(&format).ok_or_else(|| format!("unsupported ElevenLabs audio format {format}"))
        }
    };

    Ok(Rates {
        input: rate(metadata.user_input_audio_format)?,
        output: rate(metadata.agent_output_audio_format)?,
    })
}

/// Map one server message. Unknown or unreadable messages give nothing.
fn decode_agent_event(json: &str) -> Decoded {
    let event = match serde_json::from_str::<ServerEvent>(json) {
        Ok(event) => event,
        Err(error) => {
            tracing::warn!(%error, bytes = json.len(), "Unreadable ElevenLabs Agents event");
            return Decoded::default();
        }
    };

    let mut decoded = Decoded::default();
    match event.kind.as_str() {
        "conversation_initiation_metadata" => {
            let metadata = event
                .conversation_initiation_metadata_event
                .unwrap_or(MetadataEvent {
                    agent_output_audio_format: None,
                    user_input_audio_format: None,
                });
            decoded.rates = Some(rates_from(metadata));
        }
        "audio" => {
            let Some(base64) = event.audio_event.and_then(|audio| audio.audio_base_64) else {
                return decoded;
            };
            decoded.events.push(match STANDARD.decode(base64) {
                Ok(pcm) => VoiceEvent::AgentAudio {
                    pcm: Bytes::from(pcm),
                },
                Err(error) => {
                    VoiceEvent::Warning(format!("undecodable ElevenLabs audio chunk: {error}"))
                }
            });
        }
        "interruption" => decoded.events.push(VoiceEvent::UserSpeechStarted),
        "user_transcript" => decoded.events.extend(
            event
                .user_transcription_event
                .and_then(|event| event.user_transcript)
                .map(|text| VoiceEvent::UserTranscript { text, done: true }),
        ),
        "agent_response" => decoded.events.extend(
            event
                .agent_response_event
                .and_then(|event| event.agent_response)
                .map(|text| VoiceEvent::AgentTranscript { text, done: true }),
        ),
        "client_tool_call" => {
            decoded
                .events
                .extend(event.client_tool_call.map(|call| VoiceEvent::ToolCall {
                    call_id: call.tool_call_id,
                    name: call.tool_name,
                    arguments: call.parameters.unwrap_or_else(|| json!({})),
                }))
        }
        "ping" => {
            let event_id = event
                .ping_event
                .and_then(|ping| ping.event_id)
                .unwrap_or(Value::Null);
            decoded.reply = Some(json!({ "type": "pong", "event_id": event_id }));
        }
        "error" => {
            let code = match event.code {
                Some(Value::String(code)) => code,
                Some(code) => code.to_string(),
                None => String::new(),
            };
            let message = event.message.unwrap_or_default();
            decoded
                .events
                .push(VoiceEvent::Warning(format!("{code}: {message}")));
        }
        _ => {}
    }

    decoded
}

fn command_message(command: VoiceCommand) -> Vec<Value> {
    match command {
        VoiceCommand::Audio(pcm) => vec![json!({ "user_audio_chunk": STANDARD.encode(pcm) })],
        VoiceCommand::ToolResult { call_id, output } => vec![json!({
            "type": "client_tool_result",
            "tool_call_id": call_id,
            "result": output,
            "is_error": false,
        })],
        // The server drops its own response on barge-in.
        VoiceCommand::Interrupted { .. } | VoiceCommand::Close => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

/// Read until `conversation_initiation_metadata`, answering pings.
async fn await_metadata(socket: &mut TcpWebSocket) -> anyhow::Result<Rates> {
    loop {
        let frame = socket
            .next_frame()
            .await
            .map_err(|error| anyhow::Error::new(error).context("reading from ElevenLabs Agents"))?;
        match frame.opcode() {
            OpCode::Text => {}
            OpCode::Close => return Err(close_error(&frame)),
            _ => continue,
        }

        let decoded = decode_agent_event(frame.as_str());
        if let Some(reply) = decoded.reply {
            send_all(socket, vec![reply]).await?;
        }
        if let Some(rates) = decoded.rates {
            return rates.map_err(|error| anyhow!(error));
        }
    }
}

fn close_error(frame: &Frame) -> anyhow::Error {
    let reason = frame.close_reason().ok().flatten().unwrap_or_default();
    anyhow!(
        "ElevenLabs closed the agent session ({:?}): {reason}",
        frame.close_code()
    )
}

async fn run_session(
    mut socket: TcpWebSocket,
    mut commands: mpsc::Receiver<VoiceCommand>,
    events: mpsc::Sender<anyhow::Result<VoiceEvent>>,
) {
    let outcome: anyhow::Result<()> = 'session: {
        if events.send(Ok(VoiceEvent::Ready)).await.is_err() {
            break 'session Ok(());
        }
        loop {
            tokio::select! {
                () = events.closed() => break 'session Ok(()),
                command = commands.recv() => {
                    let Some(command) = command else { break 'session Ok(()) };
                    if matches!(command, VoiceCommand::Close) {
                        break 'session Ok(());
                    }
                    if let Err(error) = send_all(&mut socket, command_message(command)).await {
                        break 'session Err(error);
                    }
                }
                frame = socket.next_frame() => {
                    let frame = match frame {
                        Ok(frame) => frame,
                        Err(error) if error.is_closed() => {
                            break 'session Err(anyhow!("the ElevenLabs Agents connection closed"));
                        }
                        Err(error) => {
                            break 'session Err(
                                anyhow::Error::new(error).context("reading from ElevenLabs Agents"),
                            );
                        }
                    };
                    match frame.opcode() {
                        OpCode::Text => {}
                        OpCode::Close => {
                            if matches!(frame.close_code(), None | Some(CloseCode::Normal)) {
                                break 'session Ok(());
                            }
                            break 'session Err(close_error(&frame));
                        }
                        _ => continue,
                    }

                    let decoded = decode_agent_event(frame.as_str());
                    if let Some(reply) = decoded.reply
                        && let Err(error) = send_all(&mut socket, vec![reply]).await
                    {
                        break 'session Err(error);
                    }
                    for event in decoded.events {
                        if events.send(Ok(event)).await.is_err() {
                            break 'session Ok(());
                        }
                    }
                }
            }
        }
    };

    if let Err(error) = outcome {
        tracing::debug!(
            error = format!("{error:#}"),
            "ElevenLabs Agents session failed"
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
            .context("sending to ElevenLabs Agents")?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> VoiceSessionConfig {
        VoiceSessionConfig {
            model: String::new(),
            voice: Some("voice_1".into()),
            instructions: "be brief".into(),
            tools: vec![VoiceTool {
                name: "ask_assistant".into(),
                description: "Ask the assistant".into(),
                parameters: json!({"type": "object", "properties": {"request": {"type": "string"}}}),
            }],
        }
    }

    fn decode(value: Value) -> Decoded {
        decode_agent_event(&value.to_string())
    }

    #[test]
    fn metadata_gives_rates_from_the_audio_formats() {
        let decoded = decode(json!({
            "type": "conversation_initiation_metadata",
            "conversation_initiation_metadata_event": {
                "conversation_id": "c1",
                "agent_output_audio_format": "pcm_22050",
                "user_input_audio_format": "pcm_16000",
            },
        }));
        assert_eq!(
            decoded.rates,
            Some(Ok(Rates {
                input: 16_000,
                output: 22_050
            }))
        );

        let decoded = decode(json!({
            "type": "conversation_initiation_metadata",
            "conversation_initiation_metadata_event": {
                "agent_output_audio_format": "ulaw_8000",
                "user_input_audio_format": "pcm_16000",
            },
        }));
        assert!(matches!(decoded.rates, Some(Err(message)) if message.contains("ulaw_8000")));
    }

    #[test]
    fn audio_decodes_and_bad_audio_warns() {
        let decoded = decode(json!({
            "type": "audio",
            "audio_event": {"audio_base_64": STANDARD.encode([1u8, 2, 3, 4]), "event_id": 3},
        }));
        assert_eq!(
            decoded.events,
            vec![VoiceEvent::AgentAudio {
                pcm: Bytes::from_static(&[1, 2, 3, 4])
            }]
        );

        let decoded = decode(json!({"type": "audio", "audio_event": {"audio_base_64": "!!"}}));
        assert!(matches!(decoded.events[0], VoiceEvent::Warning(_)));
    }

    #[test]
    fn transcripts_interruption_and_tool_calls_map() {
        assert_eq!(
            decode(json!({"type": "interruption", "interruption_event": {"event_id": 4}})).events,
            vec![VoiceEvent::UserSpeechStarted]
        );
        assert_eq!(
            decode(json!({
                "type": "user_transcript",
                "user_transcription_event": {"user_transcript": "hi there"},
            }))
            .events,
            vec![VoiceEvent::UserTranscript {
                text: "hi there".into(),
                done: true
            }]
        );
        assert_eq!(
            decode(json!({
                "type": "agent_response",
                "agent_response_event": {"agent_response": "hello"},
            }))
            .events,
            vec![VoiceEvent::AgentTranscript {
                text: "hello".into(),
                done: true
            }]
        );
        assert_eq!(
            decode(json!({
                "type": "client_tool_call",
                "client_tool_call": {
                    "tool_name": "ask_assistant",
                    "tool_call_id": "call_1",
                    "parameters": {"request": "how is beep"},
                    "expects_response": true,
                },
            }))
            .events,
            vec![VoiceEvent::ToolCall {
                call_id: "call_1".into(),
                name: "ask_assistant".into(),
                arguments: json!({"request": "how is beep"}),
            }]
        );
    }

    #[test]
    fn ping_gets_a_pong_with_the_same_event_id() {
        let decoded = decode(json!({"type": "ping", "ping_event": {"event_id": 7, "ping_ms": 0}}));
        assert!(decoded.events.is_empty());
        assert_eq!(decoded.reply, Some(json!({"type": "pong", "event_id": 7})));
    }

    #[test]
    fn errors_warn_and_unknown_or_unreadable_events_give_nothing() {
        assert_eq!(
            decode(json!({"type": "error", "code": 1008, "message": "slow down"})).events,
            vec![VoiceEvent::Warning("1008: slow down".into())]
        );
        assert_eq!(decode(json!({"type": "vad_score"})), Decoded::default());
        assert_eq!(decode_agent_event("not json"), Decoded::default());
    }

    #[test]
    fn initiation_data_overrides_prompt_and_voice() {
        let data = agent_initiation_data(&config());
        assert_eq!(data["type"], "conversation_initiation_client_data");
        assert_eq!(
            data["conversation_config_override"]["agent"]["prompt"]["prompt"],
            "be brief"
        );
        assert_eq!(
            data["conversation_config_override"]["tts"]["voice_id"],
            "voice_1"
        );

        let mut no_voice = config();
        no_voice.voice = None;
        let data = agent_initiation_data(&no_voice);
        assert!(data["conversation_config_override"].get("tts").is_none());
    }

    #[test]
    fn commands_build_wire_messages() {
        let messages = command_message(VoiceCommand::Audio(Bytes::from_static(&[1, 2])));
        assert_eq!(messages, vec![json!({"user_audio_chunk": "AQI="})]);

        let messages = command_message(VoiceCommand::ToolResult {
            call_id: "c1".into(),
            output: "ok".into(),
        });
        assert_eq!(
            messages,
            vec![json!({
                "type": "client_tool_result",
                "tool_call_id": "c1",
                "result": "ok",
                "is_error": false,
            })]
        );

        assert!(command_message(VoiceCommand::Interrupted { played_ms: 5 }).is_empty());
        assert!(command_message(VoiceCommand::Close).is_empty());
    }

    #[test]
    fn tool_create_body_is_a_client_tool_that_waits_for_the_result() {
        let body = tool_create_body(&config().tools[0]);
        let tool = &body["tool_config"];
        assert_eq!(tool["type"], "client");
        assert_eq!(tool["name"], "ask_assistant");
        assert_eq!(tool["description"], "Ask the assistant");
        assert_eq!(tool["parameters"]["type"], "object");
        assert_eq!(tool["expects_response"], true);
    }

    #[test]
    fn agent_create_body_names_the_agent_links_tools_and_enables_overrides() {
        let body = agent_create_body(&config(), &["tool_a".to_string()]);
        assert_eq!(body["name"], "Beep voice");
        let prompt = &body["conversation_config"]["agent"]["prompt"];
        assert_eq!(prompt["prompt"], "be brief");
        assert_eq!(prompt["tool_ids"], json!(["tool_a"]));
        assert_eq!(body["conversation_config"]["tts"]["voice_id"], "voice_1");
        let over = &body["platform_settings"]["overrides"]["conversation_config_override"];
        assert_eq!(over["agent"]["prompt"]["prompt"], true);
        assert_eq!(over["tts"]["voice_id"], true);
    }

    struct FakeApi {
        fail_tool: Option<&'static str>,
        fail_agent: bool,
        deleted: std::sync::Mutex<Vec<String>>,
    }

    impl FakeApi {
        fn new(fail_tool: Option<&'static str>, fail_agent: bool) -> Self {
            Self {
                fail_tool,
                fail_agent,
                deleted: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn deleted(&self) -> Vec<String> {
            self.deleted.lock().map(|d| d.clone()).unwrap_or_default()
        }
    }

    impl AgentApi for FakeApi {
        async fn create_tool(&self, tool: &VoiceTool) -> anyhow::Result<String> {
            if self.fail_tool == Some(tool.name.as_str()) {
                bail!("tool {} failed", tool.name)
            }
            Ok(format!("id_{}", tool.name))
        }

        async fn create_agent(&self, tool_ids: &[String]) -> anyhow::Result<String> {
            assert_eq!(tool_ids.len(), 3);
            if self.fail_agent {
                bail!("agent failed")
            }
            Ok("agent_1".into())
        }

        async fn delete_tool(&self, id: &str) -> anyhow::Result<()> {
            if let Ok(mut deleted) = self.deleted.lock() {
                deleted.push(id.to_string());
            }
            if id == "id_a" {
                bail!("delete failed")
            }
            Ok(())
        }
    }

    fn three_tools() -> Vec<VoiceTool> {
        ["a", "b", "c"]
            .iter()
            .map(|name| VoiceTool {
                name: (*name).into(),
                description: String::new(),
                parameters: json!({}),
            })
            .collect()
    }

    #[tokio::test]
    async fn failed_tool_creation_deletes_the_tools_made_so_far() {
        let api = FakeApi::new(Some("c"), false);
        let error = create_agent_with_tools(&api, &three_tools())
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "tool c failed");
        assert_eq!(api.deleted(), vec!["id_a", "id_b"]);
    }

    #[tokio::test]
    async fn failed_agent_creation_deletes_every_tool() {
        let api = FakeApi::new(None, true);
        let error = create_agent_with_tools(&api, &three_tools())
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "agent failed");
        assert_eq!(api.deleted().len(), 3);
    }

    #[tokio::test]
    async fn success_deletes_nothing() {
        let api = FakeApi::new(None, false);
        let id = create_agent_with_tools(&api, &three_tools()).await.unwrap();
        assert_eq!(id, "agent_1");
        assert!(api.deleted().is_empty());
    }

    #[test]
    fn public_futures_are_send() {
        fn assert_send<T: Send>(_: &T) {}
        let key = SecretString::from("k");
        let config = config();
        assert_send(&create_voice_agent(&key, &config));
        assert_send(&list_voices(&key));
        assert_send(&elevenlabs_agent(&key, "agent", config.clone()));
    }
}
