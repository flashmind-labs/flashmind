//! Audio tools — TTS (text-to-speech) and STT (speech-to-text / transcription).

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::image_gen::save_output;
use crate::protected::ProtectedPaths;
use crate::utils::truncate_utf8;
use flashmind_types::StreamEvent;
use flashmind_types::llm::{AudioFormat, SttRequest, TtsRequest};
use flashmind_types::model::{Model, Provider};
use flashmind_types::tool::{Tool, ToolContext, ToolResult};

pub use flashmind_types::llm::ProviderRegistry;

/// TTS audio configuration — model and default voice.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct AudioConfig {
    #[serde(default)]
    pub model: Option<Model>,
    #[serde(default)]
    pub voice: Option<String>,
}

// ============================================================================
// TTS Tool
// ============================================================================

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TtsArgs {
    text: String,
    model: Option<Model>,
    voice: Option<String>,
    output_format: Option<AudioFormat>,
}

/// Native speech formats for providers that cannot return MP3.
pub fn default_speech_format(model: &Model) -> AudioFormat {
    match &model.provider {
        Provider::Custom(name) if matches!(name.as_str(), "nvidia" | "alibaba") => AudioFormat::Wav,
        _ => AudioFormat::Mp3,
    }
}

/// Text-to-speech synthesis tool.
pub struct TtsTool {
    audio_config: AudioConfig,
    audio_dir: PathBuf,
    providers: ProviderRegistry,
}

impl TtsTool {
    pub fn new(audio_config: AudioConfig, audio_dir: PathBuf, providers: ProviderRegistry) -> Self {
        Self {
            audio_config,
            audio_dir,
            providers,
        }
    }
}

#[async_trait]
impl Tool for TtsTool {
    fn name(&self) -> &str {
        "tts"
    }

    fn description(&self) -> &str {
        "Convert text to speech. Streams audio chunks for real-time playback. After generating, ALWAYS include the file marker from the result in your response so the audio is sent to the user. For Telegram, use output_format='opus' for native voice notes.\n\nTo list available voices, use `list_voices`."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text to convert to speech"
                },
                "model": {
                    "type": "string",
                    "description": "TTS model (e.g., 'openai:tts-1', 'openai:tts-1-hd'). Uses config default if not specified. Use list_models with category tts to discover models."
                },
                "voice": {
                    "type": "string",
                    "description": "Voice ID from list_voices for the selected provider"
                },
                "output_format": {
                    "type": "string",
                    "enum": ["mp3", "wav", "opus", "aac", "flac"],
                    "description": "Output format supported by the selected provider. Omit for its default."
                }
            },
            "required": ["text"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: TtsArgs = ctx.parse_args(self.name())?;

        let model = args.model.or_else(|| self.audio_config.model.clone());
        let Some(model) = model else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "No TTS model configured. Set [llm.audio] model in config or pass model argument (e.g., 'openai:tts-1').",
            ));
        };

        let voice = args.voice.or_else(|| {
            if let Some(default) = &self.audio_config.model
                && default.provider != model.provider
            {
                return None;
            }
            self.audio_config.voice.clone()
        });
        let Some(voice) = voice else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "No voice configured. Set [llm.audio] voice in config or pass voice argument (use list_voices tool).",
            ));
        };

        let output_format = args
            .output_format
            .unwrap_or_else(|| default_speech_format(&model));

        tracing::debug!(text_len = args.text.len(), %model, %voice, %output_format, "TTS requested");

        let Some(provider) = self.providers.get(&model.provider) else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Provider '{}' not configured", model.provider),
            ));
        };

        let request = TtsRequest {
            model: model.name().to_string(),
            input: args.text,
            voice,
            response_format: output_format,
        };

        let mut stream = provider.text_to_speech(request);

        use futures_util::StreamExt;
        let mut audio_bytes = Vec::new();

        while let Some(event) = stream.next().await {
            match event {
                Ok(StreamEvent::AudioDelta { data, .. }) => {
                    audio_bytes.extend_from_slice(&data);
                }
                Ok(StreamEvent::Finished(_)) => break,
                Err(e) => {
                    return Ok(ToolResult::failure(
                        ctx.tool_call_id,
                        format!("TTS failed: {e}"),
                    ));
                }
                _ => {}
            }
        }

        if audio_bytes.is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "TTS produced no audio data.",
            ));
        }

        let output_path = save_output(
            &self.audio_dir,
            "speech",
            &output_format.to_string(),
            &audio_bytes,
        )?;

        let size_kb = audio_bytes.len() / 1024;
        tracing::debug!(path = %output_path.display(), size_kb, "TTS audio saved");

        let fname = output_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("audio");

        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!(
                "Audio saved to {} ({size_kb}KB). Include [{fname}]({}) in your response to send it.",
                output_path.display(),
                output_path.display(),
            ),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
        format!("Speaking: {}", truncate_utf8(text, 50))
    }
}

// ============================================================================
// STT (Transcribe) Tool
// ============================================================================

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TranscribeArgs {
    file_path: String,
    model: Option<Model>,
    language: Option<String>,
}

/// Speech-to-text transcription tool.
pub struct TranscribeTool {
    default_model: Option<Model>,
    providers: ProviderRegistry,
    protected: Arc<ProtectedPaths>,
}

impl TranscribeTool {
    pub fn new(
        default_model: Option<Model>,
        providers: ProviderRegistry,
        protected: Arc<ProtectedPaths>,
    ) -> Self {
        Self {
            default_model,
            providers,
            protected,
        }
    }
}

#[async_trait]
impl Tool for TranscribeTool {
    fn name(&self) -> &str {
        "transcribe"
    }

    fn description(&self) -> &str {
        "Transcribe audio to text (speech-to-text). Accepts audio files (mp3, wav, opus, flac, m4a, webm)."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the audio file to transcribe"
                },
                "model": {
                    "type": "string",
                    "description": "STT model (e.g., 'openai:whisper-1'). Uses config default if not specified. Use list_models with category stt to discover models."
                },
                "language": {
                    "type": "string",
                    "description": "Language hint (ISO 639-1, e.g., 'en', 'es', 'fr')"
                }
            },
            "required": ["file_path"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: TranscribeArgs = ctx.parse_args(self.name())?;

        let model = args.model.or_else(|| self.default_model.clone());
        let Some(model) = model else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "No STT model configured. Pass a model argument (e.g., 'openai:whisper-1').",
            ));
        };

        let Some(provider) = self.providers.get(&model.provider) else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Provider '{}' not configured", model.provider),
            ));
        };

        let path = ctx.working_dir.map_or_else(
            || PathBuf::from(&args.file_path),
            |dir| dir.join(&args.file_path),
        );
        if self.protected.is_read_protected(&path) {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Error: Cannot read protected file: {}", args.file_path),
            ));
        }
        if !path.exists() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("File not found: {}", args.file_path),
            ));
        }

        let audio = tokio::fs::read(&path).await?;
        let media_type = match path.extension().and_then(|e| e.to_str()) {
            Some("mp3") => "audio/mpeg",
            Some("wav") => "audio/wav",
            Some("opus" | "ogg") => "audio/ogg",
            Some("flac") => "audio/flac",
            Some("m4a") => "audio/mp4",
            Some("webm") => "audio/webm",
            _ => "audio/mpeg",
        }
        .to_string();

        tracing::debug!(path = %args.file_path, size_kb = audio.len() / 1024, %model, "STT requested");

        let request = SttRequest {
            model: model.name().to_string(),
            audio,
            media_type,
            language: args.language,
        };

        let mut stream = provider.transcribe(request);

        use futures_util::StreamExt;
        let mut text = String::new();

        while let Some(event) = stream.next().await {
            match event {
                Ok(StreamEvent::ContentDelta(delta)) => {
                    text.push_str(&delta);
                }
                Ok(StreamEvent::Finished(_)) => break,
                Err(e) => {
                    return Ok(ToolResult::failure(
                        ctx.tool_call_id,
                        format!("Transcription failed: {e}"),
                    ));
                }
                _ => {}
            }
        }

        if text.is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "Transcription produced no text.",
            ));
        }

        Ok(ToolResult::success(ctx.tool_call_id, text))
    }

    fn humanize(&self, args: &Value) -> String {
        let path = args.get("file_path").and_then(|v| v.as_str()).unwrap_or("");
        format!("Transcribing: {}", truncate_utf8(path, 60))
    }
}

// ============================================================================
// List Voices Tool
// ============================================================================

/// TTS voice listing tool.
pub struct ListVoicesTool {
    audio_config: AudioConfig,
    providers: ProviderRegistry,
}

impl ListVoicesTool {
    pub fn new(audio_config: AudioConfig, providers: ProviderRegistry) -> Self {
        Self {
            audio_config,
            providers,
        }
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ListVoicesArgs {
    model: Option<Model>,
}

#[async_trait]
impl Tool for ListVoicesTool {
    fn name(&self) -> &str {
        "list_voices"
    }

    fn description(&self) -> &str {
        "List available TTS voices for a model. If no model specified, uses the configured default."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "model": {
                    "type": "string",
                    "description": "TTS model (e.g., 'openai:tts-1', 'ollama:voxtral-4b-tts'). Uses config default if not specified. Use list_models with category tts to discover models."
                }
            },
            "required": []
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ListVoicesArgs = ctx.parse_args(self.name())?;

        let model = args.model.or_else(|| self.audio_config.model.clone());
        let Some(model) = model else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "No TTS model configured. Set [llm.audio] model in config or pass model argument.",
            ));
        };

        let Some(provider) = self.providers.get(&model.provider) else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Provider '{}' not configured", model.provider),
            ));
        };

        let Some(voices) = provider.list_voices(model.name()).await else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Could not list voices for {model}"),
            ));
        };
        if voices.is_empty() {
            return Ok(ToolResult::success(
                ctx.tool_call_id,
                format!("No voices found for {model}"),
            ));
        }
        let voice_list: Vec<_> = voices
            .into_iter()
            .map(|voice| {
                if voice.name.is_empty() || voice.name == voice.id {
                    voice.id
                } else {
                    format!("{} ({})", voice.id, voice.name)
                }
            })
            .collect();
        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("Available voices for {}: {}", model, voice_list.join(", ")),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let model = args
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or("default");
        format!("Listing TTS voices for model: {}", model)
    }
}
