//! ElevenLabs speech synthesis, voice discovery and realtime transcription
//! against `https://api.elevenlabs.io`.

#[cfg(feature = "elevenlabs-agents")]
mod agents;
mod provider;
#[cfg(feature = "elevenlabs-realtime")]
mod realtime;

#[cfg(feature = "elevenlabs-agents")]
pub use agents::{ElevenVoice, create_voice_agent, elevenlabs_agent, list_voices};
pub use provider::ElevenLabsProvider;
#[cfg(feature = "elevenlabs-realtime")]
pub use realtime::{
    AudioEncoding, AudioSink, CommitStrategy, CommittedTranscript, REALTIME_SAMPLE_RATE,
    RealtimeErrorKind, RealtimeTranscription, RealtimeTranscriptionError,
    RealtimeTranscriptionRequest, TranscriptionEvent, TranscriptionEvents, TranscriptionWord,
    TranscriptionWordKind,
};
