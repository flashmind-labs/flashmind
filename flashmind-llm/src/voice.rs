//! Provider-neutral types for realtime voice sessions.
//!
//! A [`VoiceSession`] is a full-duplex conversation with a speech model:
//! the client pushes microphone audio through a [`VoiceSink`] and reads
//! [`VoiceEvent`] values (agent audio, transcripts, tool calls) from
//! [`VoiceEvents`]. Provider modules build sessions with
//! [`VoiceSession::from_parts`].

use std::pin::Pin;
use std::task::{Context as TaskContext, Poll};

use anyhow::anyhow;
use bytes::Bytes;
use futures_util::Stream;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

pub(crate) const COMMAND_QUEUE: usize = 64;
pub(crate) const EVENT_QUEUE: usize = 256;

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
    pub(crate) fn from_parts(
        input_rate: u32,
        output_rate: u32,
        commands: mpsc::Sender<VoiceCommand>,
        events: mpsc::Receiver<anyhow::Result<VoiceEvent>>,
        task: JoinHandle<()>,
    ) -> Self {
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
