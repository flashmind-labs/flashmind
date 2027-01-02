//! Video generation tool — generates videos via LLM provider video generation APIs.

use std::path::PathBuf;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::image_gen::save_output;
use crate::utils::truncate_utf8;
use flashmind_types::model::Model;
use flashmind_types::tool::{Tool, ToolContext, ToolResult};
use flashmind_types::{FrameImage, StreamEvent, VideoGenRequest};

pub use flashmind_types::llm::ProviderRegistry;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateVideoArgs {
    description: String,
    model: Option<Model>,
    resolution: Option<String>,
    aspect_ratio: Option<String>,
    duration: Option<u32>,
    generate_audio: Option<bool>,
    #[serde(default)]
    frame_images: Vec<FrameImageArg>,
    #[serde(default)]
    input_references: Vec<String>,
    #[serde(default)]
    audio_references: Vec<String>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FrameImageArg {
    url: String,
    frame_type: String,
}

/// Video generation tool.
pub struct GenerateVideoTool {
    default_model: Option<Model>,
    output_dir: PathBuf,
    providers: ProviderRegistry,
}

impl GenerateVideoTool {
    pub fn new(
        default_model: Option<Model>,
        output_dir: PathBuf,
        providers: ProviderRegistry,
    ) -> Self {
        Self {
            default_model,
            output_dir,
            providers,
        }
    }
}

#[async_trait]
impl Tool for GenerateVideoTool {
    fn name(&self) -> &str {
        "generate_video"
    }

    fn description(&self) -> &str {
        "Generate a video from a text description. This may take several minutes. You can provide frame_images for image_to_video (first/last frame) or input_references for style guidance. After generating, ALWAYS include the file marker from the result in your response so the video is sent to the user."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Text description of the video to generate"
                },
                "model": {
                    "type": "string",
                    "description": "Video generation model (e.g., 'openrouter:google/veo-3.1-lite'). Use list_models with category video_generation to discover models."
                },
                "resolution": {
                    "type": "string",
                    "description": "Video resolution (e.g., '720p', '1080p')"
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Aspect ratio (e.g., '16:9', '9:16', '1:1')"
                },
                "duration": {
                    "type": "integer",
                    "description": "Video duration in seconds"
                },
                "generate_audio": {
                    "type": "boolean",
                    "description": "Whether to generate audio (defaults to true)"
                },
                "frame_images": {
                    "type": "array",
                    "description": "Images for image_to_video (first/last frame)",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "properties": {
                            "url": { "type": "string", "description": "Image URL (https)" },
                            "frame_type": { "type": "string", "enum": ["first_frame", "last_frame"] }
                        },
                        "required": ["url", "frame_type"]
                    }
                },
                "input_references": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Image URLs for style/visual guidance"
                },
                "audio_references": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Audio URLs to guide the video, for models that take audio"
                }
            },
            "required": ["description"]
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        // Longer than the providers wait for a job, so that they report which one
        // was still running instead of being cut off.
        Some(40 * 60)
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: GenerateVideoArgs = ctx.parse_args(self.name())?;

        let model = args.model.or_else(|| self.default_model.clone());
        let Some(model) = model else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "No video generation model configured. Pass a model argument (e.g., 'openrouter:google/veo-3.1-lite').",
            ));
        };

        let Some(provider) = self.providers.get(&model.provider) else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Provider '{}' not configured", model.provider),
            ));
        };

        let request = VideoGenRequest {
            model: model.name().to_string(),
            description: args.description,
            resolution: args.resolution,
            aspect_ratio: args.aspect_ratio,
            duration: args.duration,
            generate_audio: args.generate_audio,
            frame_images: args
                .frame_images
                .into_iter()
                .map(|f| FrameImage {
                    url: f.url,
                    frame_type: f.frame_type,
                })
                .collect(),
            input_references: args.input_references,
            video_references: Vec::new(),
            audio_references: args.audio_references,
        };

        let mut stream = provider.generate_video(request);

        use futures_util::StreamExt;
        let mut saved_path: Option<PathBuf> = None;
        let mut progress = String::new();

        while let Some(event) = stream.next().await {
            match event {
                Ok(StreamEvent::ContentDelta(text)) => {
                    let line = text.trim();
                    if !line.is_empty() {
                        ctx.progress(line);
                    }
                    progress.push_str(&text);
                }
                Ok(StreamEvent::FileAttachment {
                    media_type, data, ..
                }) => {
                    let ext = media_type.split('/').next_back().unwrap_or("mp4");
                    let output_path = save_output(&self.output_dir, "video", ext, &data)?;

                    let size_mb = data.len() / (1024 * 1024);
                    tracing::debug!(path = %output_path.display(), size_mb, "Video saved");
                    saved_path = Some(output_path);
                }
                Ok(StreamEvent::Finished(_)) => break,
                Err(e) => {
                    return Ok(ToolResult::failure(
                        ctx.tool_call_id,
                        format!("Video generation failed: {e}"),
                    ));
                }
                _ => {}
            }
        }

        let Some(path) = saved_path else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("No video was generated.\n{progress}"),
            ));
        };

        let size_mb = std::fs::metadata(&path)
            .map(|m| m.len() / (1024 * 1024))
            .unwrap_or(0);
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("video");

        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!(
                "Video saved to {} ({size_mb}MB). Include [{fname}]({}) in your response to send it.",
                path.display(),
                path.display(),
            ),
        ))
    }

    fn humanize(&self, args: &Value) -> String {
        let desc = args
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        format!("Generating video: {}", truncate_utf8(desc, 60))
    }
}
