//! Image generation tool: generates images via dedicated image APIs.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

use crate::protected::ProtectedPaths;
use crate::utils::truncate_utf8;
use flashmind_types::llm::{ImageOutputFormat, mime_from_extension};
use flashmind_types::model::Model;
use flashmind_types::tool::{Tool, ToolContext, ToolResult};
use flashmind_types::{ImageGenRequest, StreamEvent};

pub use flashmind_types::llm::ProviderRegistry;

/// Write generated media to `dir/{prefix}_{millis}.{ext}`, creating `dir` if needed.
pub(crate) fn save_output(
    dir: &Path,
    prefix: &str,
    ext: &str,
    data: &[u8],
) -> std::io::Result<PathBuf> {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let output_path = dir.join(format!("{prefix}_{timestamp}.{ext}"));

    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent).ok();
    }

    std::fs::write(&output_path, data)?;
    Ok(output_path)
}

/// Tool output listing saved images and the file marker for each.
pub(crate) fn describe_saved_images(saved_files: &[(PathBuf, usize)]) -> String {
    let descriptions: Vec<String> = saved_files
        .iter()
        .map(|(path, size_kb)| {
            let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("image");
            format!(
                "{} ({}KB) - include [{}]({}) in your response to send it",
                path.display(),
                size_kb,
                fname,
                path.display(),
            )
        })
        .collect();

    format!(
        "Generated {} image(s):\n{}",
        saved_files.len(),
        descriptions.join("\n")
    )
}

pub(crate) struct ResolvedImageInput {
    pub(crate) url: String,
    pub(crate) bytes: Option<Vec<u8>>,
}

fn is_remote_or_data(value: &str) -> bool {
    ["http://", "https://", "data:"]
        .iter()
        .any(|prefix| value.starts_with(prefix))
}

fn guess_image_mime(path: Option<&Path>, bytes: &[u8]) -> Result<&'static str, String> {
    if let Ok(format) = image::guess_format(bytes) {
        return match format {
            image::ImageFormat::Png => Ok("image/png"),
            image::ImageFormat::Jpeg => Ok("image/jpeg"),
            image::ImageFormat::Gif => Ok("image/gif"),
            image::ImageFormat::WebP => Ok("image/webp"),
            _ => Err("Unsupported image format: expected PNG, JPEG, WebP or GIF.".to_owned()),
        };
    }

    if let Some(path) = path {
        let mime = mime_from_extension(path);
        if matches!(
            mime,
            "image/png" | "image/jpeg" | "image/gif" | "image/webp"
        ) {
            return Ok(mime);
        }
    }

    Err("Unsupported image format: expected PNG, JPEG, WebP or GIF.".to_owned())
}

/// Resolves an image reference (HTTP(S) URL, `data:` URI, or local path) into a URL or `data:` URI,
/// enforcing `ProtectedPaths` on local files and optionally loading raw bytes.
pub(crate) async fn resolve_image_input(
    value: &str,
    working_dir: Option<&Path>,
    protected: Option<&ProtectedPaths>,
    need_bytes: bool,
    require_png: bool,
) -> Result<ResolvedImageInput, String> {
    if let Some(rest) = value.strip_prefix("data:") {
        if require_png && !rest.starts_with("image/png;") {
            return Err("mask must be a PNG file or PNG data URL".to_owned());
        }

        let bytes = if need_bytes {
            let (_, encoded) = rest
                .split_once(";base64,")
                .ok_or_else(|| "data URI image must be base64 encoded".to_owned())?;
            Some(
                STANDARD
                    .decode(encoded)
                    .map_err(|_| "invalid base64 data in image data URI".to_owned())?,
            )
        } else {
            None
        };
        return Ok(ResolvedImageInput {
            url: value.to_owned(),
            bytes,
        });
    }

    if value.starts_with("http://") || value.starts_with("https://") {
        let bytes = if need_bytes {
            #[cfg(feature = "http")]
            {
                let response = reqwest::get(value)
                    .await
                    .map_err(|e| format!("Failed to fetch base image {value}: {e}"))?;
                if !response.status().is_success() {
                    return Err(format!(
                        "Failed to fetch base image {value}: HTTP {}",
                        response.status()
                    ));
                }
                let raw = response
                    .bytes()
                    .await
                    .map_err(|e| format!("Failed to read base image {value}: {e}"))?;
                Some(raw.to_vec())
            }
            #[cfg(not(feature = "http"))]
            {
                return Err(
                    "Fetching remote HTTP base images for edit_boxes requires the http feature"
                        .to_owned(),
                );
            }
        } else {
            None
        };
        return Ok(ResolvedImageInput {
            url: value.to_owned(),
            bytes,
        });
    }

    let path = working_dir.map_or_else(|| PathBuf::from(value), |dir| dir.join(value));
    if let Some(guard) = protected
        && guard.is_read_protected(&path)
    {
        return Err(format!("Error: Cannot read protected file: {value}"));
    }

    if !path.exists() {
        return Err(format!("File not found: {value}"));
    }

    let data = tokio::fs::read(&path)
        .await
        .map_err(|e| format!("Cannot read {value}: {e}"))?;
    let mime = guess_image_mime(Some(&path), &data)?;
    if require_png && mime != "image/png" {
        return Err("mask must be a PNG file or PNG data URL".to_owned());
    }

    let url = format!("data:{mime};base64,{}", STANDARD.encode(&data));
    Ok(ResolvedImageInput {
        url,
        bytes: need_bytes.then_some(data),
    })
}

pub(crate) async fn resolve_image_list(
    inputs: &[String],
    working_dir: Option<&Path>,
    protected: Option<&ProtectedPaths>,
    need_first_bytes: bool,
) -> Result<(Vec<String>, Option<Vec<u8>>), String> {
    let mut urls = Vec::with_capacity(inputs.len());
    let mut first_bytes = None;

    for (index, item) in inputs.iter().enumerate() {
        let want_bytes = need_first_bytes && index == 0;
        let resolved = if is_remote_or_data(item) && !want_bytes {
            ResolvedImageInput {
                url: item.clone(),
                bytes: None,
            }
        } else {
            resolve_image_input(item, working_dir, protected, want_bytes, false).await?
        };
        if want_bytes {
            first_bytes = resolved.bytes;
        }

        urls.push(resolved.url);
    }

    Ok((urls, first_bytes))
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateImageArgs {
    prompt: String,
    model: Option<Model>,
    size: Option<String>,
    aspect_ratio: Option<String>,
    quality: Option<String>,
    style: Option<String>,
    n: Option<u32>,
    #[serde(default)]
    reference_images: Vec<String>,
    output_format: Option<ImageOutputFormat>,
}

/// Dedicated image generation tool.
pub struct GenerateImageTool {
    default_model: Option<Model>,
    output_dir: PathBuf,
    providers: ProviderRegistry,
    protected: Arc<ProtectedPaths>,
}

impl GenerateImageTool {
    pub fn new(
        default_model: Option<Model>,
        output_dir: PathBuf,
        providers: ProviderRegistry,
    ) -> Self {
        Self {
            default_model,
            output_dir,
            providers,
            protected: Arc::new(ProtectedPaths::new("/".as_ref())),
        }
    }

    /// Attach a [`ProtectedPaths`] guard for local file references.
    pub fn with_protected(mut self, protected: Arc<ProtectedPaths>) -> Self {
        self.protected = protected;
        self
    }
}

#[async_trait]
impl Tool for GenerateImageTool {
    fn name(&self) -> &str {
        "generate_image"
    }

    fn description(&self) -> &str {
        "Generate an image from a text prompt using a dedicated image generation API. Supports optional style/subject reference images (URLs, data URIs, or local image paths). After generating, ALWAYS include the file marker from the result in your response so the image is sent to the user."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text description of the image to generate"
                },
                "model": {
                    "type": "string",
                    "description": "Image generation model (e.g., 'openai:gpt-image-2.6-flare', 'openrouter:google/gemini-nano-banana-3'). Use list_models with category image_generation to discover models."
                },
                "size": {
                    "type": "string",
                    "description": "Image size or resolution tier (e.g., '1024x1024', '1K', '2K')"
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Aspect ratio (e.g., '1:1', '16:9', '9:16')"
                },
                "quality": {
                    "type": "string",
                    "description": "Image quality preset (e.g., 'standard', 'hd', 'high')"
                },
                "style": {
                    "type": "string",
                    "description": "Image style preset (e.g., 'natural', 'vivid')"
                },
                "n": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Number of images to generate (default 1)"
                },
                "reference_images": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Optional reference images as URLs, data URIs, or local file paths"
                },
                "output_format": {
                    "type": "string",
                    "enum": ["png", "jpeg", "webp"],
                    "description": "Requested output image format, when supported by the provider"
                }
            },
            "required": ["prompt"]
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        Some(120)
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: GenerateImageArgs = ctx.parse_args(self.name())?;

        let model = args.model.or_else(|| self.default_model.clone());
        let Some(model) = model else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "No image generation model configured. Pass a model argument (e.g., 'openai:gpt-image-2.6-flare').",
            ));
        };

        let Some(provider) = self.providers.get(&model.provider) else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Provider '{}' not configured", model.provider),
            ));
        };

        let (input_references, _) = match resolve_image_list(
            &args.reference_images,
            ctx.working_dir.map(PathBuf::as_path),
            Some(&self.protected),
            false,
        )
        .await
        {
            Ok(resolved) => resolved,
            Err(reason) => return Ok(ToolResult::failure(ctx.tool_call_id, reason)),
        };

        let request = ImageGenRequest {
            output_format: args.output_format,
            model: model.capability_name().to_owned(),
            prompt: args.prompt,
            size: args.size,
            aspect_ratio: args.aspect_ratio,
            quality: args.quality,
            style: args.style,
            n: args.n,
            input_references,
        };

        let mut stream = provider.generate_image(request);

        use futures_util::StreamExt;
        let mut saved_files = Vec::new();

        while let Some(event) = stream.next().await {
            match event {
                Ok(StreamEvent::FileAttachment {
                    media_type, data, ..
                }) => {
                    let ext = media_type.split('/').next_back().unwrap_or("png");
                    let output_path = save_output(&self.output_dir, "image", ext, &data)?;

                    let size_kb = data.len() / 1024;
                    tracing::debug!(
                        path = %output_path.display(),
                        size_kb,
                        media_type = %media_type,
                        "Image saved"
                    );
                    saved_files.push((output_path, size_kb));
                }
                Ok(StreamEvent::Finished(_)) => break,
                Err(e) => {
                    return Ok(ToolResult::failure(
                        ctx.tool_call_id,
                        format!("Image generation failed: {e}"),
                    ));
                }
                _ => {}
            }
        }

        if saved_files.is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "No images were generated.",
            ));
        }

        Ok(
            ToolResult::success(ctx.tool_call_id, describe_saved_images(&saved_files))
                .with_files(saved_files.into_iter().map(|(path, _)| path).collect()),
        )
    }

    fn humanize(&self, args: &Value) -> String {
        let prompt = args.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        format!("Generating image: {}", truncate_utf8(prompt, 60))
    }
}
