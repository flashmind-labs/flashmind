//! Provider-neutral types for realtime voice sessions.
//!
//! A [`VoiceSession`] is a full-duplex conversation with a speech model:
//! the client pushes microphone audio through a [`VoiceSink`] and reads
//! [`VoiceEvent`] values (agent audio, transcripts, tool calls) from
//! [`VoiceEvents`]. Provider modules open the socket and describe their messages
//! in a `Protocol`.

use std::pin::Pin;
use std::task::{Context as TaskContext, Poll};

use anyhow::{Context, anyhow, bail};
use bytes::Bytes;
use futures_util::{SinkExt, Stream};
use serde_json::Value;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use yawc::close::CloseCode;
use yawc::{Frame, OpCode, TcpWebSocket};

use crate::http::send_websocket_messages;
use crate::websocket::CLOSE_TIMEOUT;

const COMMAND_QUEUE: usize = 64;
const EVENT_QUEUE: usize = 256;

/// A function the voice model may call.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceTool {
    /// Function name.
    pub name: String,
    /// What the function does, shown to the model.
    pub description: String,
    /// JSON Schema for the function arguments.
    pub parameters: serde_json::Value,
}

/// Settings for opening a voice session.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceSessionConfig {
    /// Provider model identifier. Empty selects the provider default.
    pub model: String,
    /// Provider voice name. `None` selects the provider default.
    pub voice: Option<String>,
    /// System instructions for the session.
    pub instructions: String,
    /// Functions the model may call.
    pub tools: Vec<VoiceTool>,
}

/// An event from a voice session.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum VoiceEvent {
    /// The session is configured and ready for audio.
    Ready,
    /// The user started speaking over the agent. The client must clear playback.
    UserSpeechStarted,
    /// Transcript of the user's speech. `done` marks the final text for the turn.
    UserTranscript { text: String, done: bool },
    /// Agent audio, signed 16-bit little-endian mono at [`VoiceSession::output_rate`].
    AgentAudio { pcm: Bytes },
    /// Transcript of the agent's speech. `done` marks the final text for the turn.
    AgentTranscript { text: String, done: bool },
    /// The model wants a function run. Answer with [`VoiceSink::tool_result`].
    ToolCall {
        call_id: String,
        name: String,
        arguments: serde_json::Value,
    },
    /// The agent finished its turn.
    TurnDone,
    /// A non-fatal problem reported by the provider.
    Warning(String),
}

/// Messages from a [`VoiceSink`] to the provider task.
#[derive(Debug)]
pub(crate) enum VoiceCommand {
    Audio(Bytes),
    ToolResult {
        call_id: String,
        output: String,
    },
    Interrupted {
        // Only providers that truncate server-side audio read this.
        #[cfg_attr(not(feature = "openai-realtime"), allow(dead_code))]
        played_ms: u32,
    },
    Close,
}

/// The events of a provider message, and the message to answer it with.
type Decoded = (Vec<VoiceEvent>, Option<Value>);

/// What differs between providers in a running session.
pub(crate) struct Protocol<S> {
    /// Names the provider in errors.
    pub(crate) service: &'static str,
    pub(crate) send_context: &'static str,
    /// The provider accepts audio already and will not say so.
    pub(crate) ready_at_start: bool,
    /// Binary frames hold JSON as text frames do. They are ignored otherwise.
    pub(crate) binary_messages: bool,
    /// Carried from one message to the next.
    pub(crate) state: S,
    pub(crate) encode: fn(VoiceCommand, &mut S) -> Vec<Value>,
    pub(crate) decode: fn(&str, &mut S) -> anyhow::Result<Decoded>,
    /// Describes a close frame that is not a normal end.
    pub(crate) close_error: fn(&Frame) -> anyhow::Error,
}

/// Runs until either side closes, then reports a failure and closes the socket.
async fn run_session<S>(
    mut socket: TcpWebSocket,
    mut commands: mpsc::Receiver<VoiceCommand>,
    events: mpsc::Sender<anyhow::Result<VoiceEvent>>,
    mut protocol: Protocol<S>,
) {
    if let Err(error) = converse(&mut socket, &mut commands, &events, &mut protocol).await {
        tracing::debug!(
            service = protocol.service,
            error = format!("{error:#}"),
            "Voice session failed"
        );
        let _ = events.send(Err(error)).await;
    }
    let _ = tokio::time::timeout(CLOSE_TIMEOUT, socket.close()).await;
}

async fn converse<S>(
    socket: &mut TcpWebSocket,
    commands: &mut mpsc::Receiver<VoiceCommand>,
    events: &mpsc::Sender<anyhow::Result<VoiceEvent>>,
    protocol: &mut Protocol<S>,
) -> anyhow::Result<()> {
    let service = protocol.service;
    loop {
        tokio::select! {
            () = events.closed() => return Ok(()),
            command = commands.recv() => {
                let command = match command {
                    None | Some(VoiceCommand::Close) => return Ok(()),
                    Some(command) => command,
                };
                let messages = (protocol.encode)(command, &mut protocol.state);
                let messages = messages.iter().map(Value::to_string);
                send_websocket_messages(socket, messages, protocol.send_context).await?;
            }
            frame = socket.next_frame() => {
                let frame = match frame {
                    Ok(frame) => frame,
                    Err(error) if error.is_closed() => bail!("the {service} connection closed"),
                    Err(error) => return Err(error).with_context(|| format!("reading from {service}")),
                };
                match frame.opcode() {
                    OpCode::Text => {}
                    OpCode::Binary if protocol.binary_messages => {}
                    OpCode::Close => {
                        if matches!(frame.close_code(), None | Some(CloseCode::Normal)) {
                            return Ok(());
                        }
                        return Err((protocol.close_error)(&frame));
                    }
                    _ => continue,
                }
                let Ok(text) = std::str::from_utf8(frame.payload()) else {
                    continue;
                };
                let (decoded, reply) = (protocol.decode)(text, &mut protocol.state)?;
                let reply = reply.iter().map(Value::to_string);
                send_websocket_messages(socket, reply, protocol.send_context).await?;
                for event in decoded {
                    if events.send(Ok(event)).await.is_err() {
                        return Ok(());
                    }
                }
            }
        }
    }
}

/// An open realtime voice session.
///
/// Call [`split`](Self::split) to get the [`VoiceSink`] and [`VoiceEvents`].
pub struct VoiceSession {
    input_rate: u32,
    output_rate: u32,
    sink: VoiceSink,
    events: VoiceEvents,
}

impl VoiceSession {
    /// Run a session on a socket that the provider accepted.
    pub(crate) fn start<S: Send + 'static>(
        socket: TcpWebSocket,
        input_rate: u32,
        output_rate: u32,
        protocol: Protocol<S>,
    ) -> Self {
        let (commands, commands_rx) = mpsc::channel(COMMAND_QUEUE);
        let (events_tx, events) = mpsc::channel(EVENT_QUEUE);
        if protocol.ready_at_start {
            // The new queue has room.
            let _ = events_tx.try_send(Ok(VoiceEvent::Ready));
        }
        let task = tokio::spawn(run_session(socket, commands_rx, events_tx, protocol));
        Self {
            input_rate,
            output_rate,
            sink: VoiceSink { commands },
            events: VoiceEvents { events, task },
        }
    }

    /// Sample rate in Hz expected by [`VoiceSink::send_audio`].
    pub fn input_rate(&self) -> u32 {
        self.input_rate
    }

    /// Sample rate in Hz of [`VoiceEvent::AgentAudio`].
    pub fn output_rate(&self) -> u32 {
        self.output_rate
    }

    /// Separate the sink from the event stream.
    pub fn split(self) -> (VoiceSink, VoiceEvents) {
        (self.sink, self.events)
    }
}

/// Sends audio and tool results to a voice session.
#[derive(Debug, Clone)]
pub struct VoiceSink {
    commands: mpsc::Sender<VoiceCommand>,
}

impl VoiceSink {
    /// Queue microphone audio, signed 16-bit little-endian mono at [`VoiceSession::input_rate`].
    pub async fn send_audio(&self, pcm: Bytes) -> anyhow::Result<()> {
        self.command(VoiceCommand::Audio(pcm)).await
    }

    /// Answer a [`VoiceEvent::ToolCall`] and let the model continue.
    pub async fn tool_result(&self, call_id: String, output: String) -> anyhow::Result<()> {
        self.command(VoiceCommand::ToolResult { call_id, output })
            .await
    }

    /// Report a barge-in with the milliseconds of agent audio actually played.
    ///
    /// Call only while this response's audio is still playing; `played_ms` is
    /// the position within it.
    ///
    /// Providers that track the playback position use it to drop unheard audio
    /// from the conversation. It is a no-op where the server handles this.
    pub async fn interrupted(&self, played_ms: u32) -> anyhow::Result<()> {
        self.command(VoiceCommand::Interrupted { played_ms }).await
    }

    /// Close the session.
    pub async fn close(self) -> anyhow::Result<()> {
        self.command(VoiceCommand::Close).await
    }

    async fn command(&self, command: VoiceCommand) -> anyhow::Result<()> {
        self.commands
            .send(command)
            .await
            .map_err(|_| anyhow!("the voice session has ended"))
    }
}

/// Incoming events from a voice session.
///
/// Ends after the session closes or the first fatal error. Dropping this
/// stream aborts the background task.
pub struct VoiceEvents {
    events: mpsc::Receiver<anyhow::Result<VoiceEvent>>,
    task: JoinHandle<()>,
}

impl Stream for VoiceEvents {
    type Item = anyhow::Result<VoiceEvent>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        self.events.poll_recv(cx)
    }
}

impl Drop for VoiceEvents {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::convert::Infallible;
    use std::sync::Mutex;
    use std::time::Duration;

    use futures_util::{SinkExt, StreamExt};
    use hyper::Request;
    use hyper::body::Incoming;
    use hyper::server::conn::http1;
    use hyper::service::service_fn;
    use hyper_util::rt::TokioIo;
    use serde_json::Value;
    use tokio::net::TcpListener;
    use tokio::sync::oneshot;
    use yawc::close::CloseCode;
    use yawc::{Frame, HttpRequestBuilder, HttpWebSocket, OpCode, TcpWebSocket, WebSocket};

    use super::*;
    use crate::websocket;

    /// A connected socket, and the provider's end of it.
    pub(crate) async fn socket_pair() -> (TcpWebSocket, HttpWebSocket) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}/", listener.local_addr().unwrap());
        let (upgrade_tx, upgrade_rx) = oneshot::channel();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            // service_fn takes an Fn, but only one request ever arrives.
            let upgrade_tx = Mutex::new(Some(upgrade_tx));
            let service = service_fn(move |mut request: Request<Incoming>| {
                let (response, upgrade) = WebSocket::upgrade(&mut request).unwrap();
                let sender = upgrade_tx.lock().unwrap().take().unwrap();
                assert!(sender.send(upgrade).is_ok());
                async move { Ok::<_, Infallible>(response) }
            });
            http1::Builder::new()
                .serve_connection(TokioIo::new(stream), service)
                .with_upgrades()
                .await
        });
        let upgrade = HttpRequestBuilder::new();
        let client = websocket::connect(url.parse().unwrap(), upgrade, "the test")
            .await
            .unwrap();
        (client, upgrade_rx.await.unwrap().await.unwrap())
    }

    /// The next message from the session, or `None` once it closed.
    pub(crate) async fn received(server: &mut HttpWebSocket) -> Option<Value> {
        loop {
            let frame = tokio::time::timeout(Duration::from_secs(20), server.next_frame())
                .await
                .expect("the session must send or close");
            match frame {
                Ok(frame) if frame.opcode() == OpCode::Text => {
                    return Some(serde_json::from_str(frame.as_str()).unwrap());
                }
                Ok(frame) if frame.opcode() != OpCode::Close => {}
                _ => return None,
            }
        }
    }

    /// Checks each way a session can end, on a new session every time.
    /// `message` is one the provider can send at any time.
    pub(crate) async fn check_endings(
        start: impl Fn(TcpWebSocket) -> VoiceSession,
        message: &'static str,
        service: &str,
        refused: &str,
    ) {
        let events_until_end = async |events: VoiceEvents| -> Option<String> {
            let events: Vec<_> = tokio::time::timeout(Duration::from_secs(20), events.collect())
                .await
                .expect("the session must end");
            let (last, before) = events.split_last()?;
            assert!(before.iter().all(Result::is_ok), "{before:?}");
            last.as_ref().err().map(|error| format!("{error:#}"))
        };

        for (closing, expected) in [
            (Frame::close(CloseCode::Normal, "done"), None),
            (
                Frame::close(CloseCode::Policy, "slow down"),
                Some(refused.to_owned()),
            ),
        ] {
            let (socket, mut server) = socket_pair().await;
            let (_sink, events) = start(socket).split();
            server.send(Frame::text(message)).await.unwrap();
            server.send(closing).await.unwrap();
            assert_eq!(events_until_end(events).await, expected);
        }

        let (socket, server) = socket_pair().await;
        let (_sink, events) = start(socket).split();
        drop(server);
        assert_eq!(
            events_until_end(events).await,
            Some(format!("the {service} connection closed"))
        );

        let (socket, mut server) = socket_pair().await;
        let (_sink, events) = start(socket).split();
        // A continuation of no message breaks the protocol.
        server.send(Frame::continuation("x")).await.unwrap();
        let error = events_until_end(events).await.unwrap();
        assert!(
            error.starts_with(&format!("reading from {service}: ")),
            "{error}"
        );

        for explicit in [true, false] {
            let (socket, mut server) = socket_pair().await;
            let (sink, events) = start(socket).split();
            if explicit {
                sink.close().await.unwrap();
            } else {
                drop(sink);
            }
            assert_eq!(received(&mut server).await, None);
            assert_eq!(events_until_end(events).await, None);
        }

        let (socket, mut server) = socket_pair().await;
        let (sink, events) = start(socket).split();
        drop(events);
        assert_eq!(received(&mut server).await, None);
        assert!(sink.send_audio(Bytes::new()).await.is_err());
    }
}
