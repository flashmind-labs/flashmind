//! Image edit tool: edits or transforms images via native image-edit APIs or multimodal chat models.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::image_gen::{
    describe_saved_images, resolve_image_input, resolve_image_list, save_output,
};
use crate::protected::ProtectedPaths;
use crate::utils::truncate_utf8;
use flashmind_types::llm::{
    EDIT_BOX_SCALE, EditBox, ImageGenConfig, ImageOutputFormat, MAX_EDIT_BOXES, Modality,
    validate_edit_boxes,
};
use flashmind_types::model::Model;
#[cfg(feature = "image-edit")]
#[cfg_attr(docsrs, doc(cfg(feature = "image-edit")))]
pub use flashmind_types::stitch_edit_boxes;
use flashmind_types::tool::{Tool, ToolContext, ToolResult};
use flashmind_types::{CompletionRequest, ImageEditRequest, Provider, StreamEvent};

pub use flashmind_types::llm::ProviderRegistry;

fn uses_native_edit(provider: &Provider) -> bool {
    matches!(provider, Provider::OpenAi | Provider::OpenRouter)
        || matches!(
            provider,
            Provider::Custom(name) if matches!(name.as_str(), "google" | "fal" | "venice" | "xai" | "bfl" | "runway" | "kling" | "alibaba" | "minimax" | "minimax-token-plan")
        )
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageEditArgs {
    prompt: String,
    model: Option<Model>,
    #[serde(default)]
    reference_images: Vec<String>,
    size: Option<String>,
    aspect_ratio: Option<String>,
    quality: Option<String>,
    mask: Option<String>,
    output_format: Option<ImageOutputFormat>,
    #[serde(default)]
    edit_boxes: Vec<EditBox>,
}

/// Image editing tool supporting multi-reference visual cues, masks, and `edit_boxes` pixel locking.
pub struct ImageEditTool {
    default_model: Option<Model>,
    output_dir: PathBuf,
    providers: ProviderRegistry,
    protected: Arc<ProtectedPaths>,
}

impl ImageEditTool {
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

    /// Attach a [`ProtectedPaths`] guard for local file references and masks.
    pub fn with_protected(mut self, protected: Arc<ProtectedPaths>) -> Self {
        self.protected = protected;
        self
    }
}

#[async_trait]
impl Tool for ImageEditTool {
    fn name(&self) -> &str {
        "image_edit"
    }

    fn description(&self) -> &str {
        "Edit or combine images using an image editing model (such as Qwen-Image-3.5, Nano Banana 3, FLUX.2, or GPT-Image). \
         Pass input images in `reference_images` (local file paths, data URIs, or URLs) and refer to them in order as `image 1`, `image 2` in `prompt`. \
         For targeted region edits, pass the clean base image first (`image 1`) and an optional color-boxed guide second (`image 2`), \
         state only the requested operations, end with a positive preservation clause (`Keep everything outside those regions identical to image 1.`), \
         and pass `edit_boxes` (normalized 0..1000 bounds) when untouched pixels must stay locked. \
         After generating, ALWAYS include the file marker from the result in your response so the image is sent to the user."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Specific edit operations on `image 1` (referring to `image 2` colored regions when present) plus a positive clause keeping unmarked parts identical to `image 1`"
                },
                "model": {
                    "type": "string",
                    "description": "Image editing model (e.g., 'fal:alibaba/qwen-image-3.5/edit', 'venice:qwen-image-3-5-edit', 'openrouter:qwen/qwen-image-3', 'openrouter:google/gemini-nano-banana-3'). Uses config default if omitted. Use list_models with category image_editing to discover models."
                },
                "reference_images": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Input images in order (`image 1`, `image 2`, ...) as local file paths, data URIs, or URLs: clean base image first, optional color-marked guide second"
                },
                "size": {
                    "type": "string",
                    "description": "Output resolution tier or pixel size (e.g., '1K', '2K', '1024x1024'). Leave out for fal edit models, which size from image 1"
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "Output aspect ratio (e.g., '1:1', '16:9', '9:16'). Leave out for fal edit models"
                },
                "quality": {
                    "type": "string",
                    "description": "Provider quality tier (e.g., 'low', 'medium', 'high'). Leave out for fal edit models"
                },
                "mask": {
                    "type": "string",
                    "description": "Optional PNG mask (local .png path, PNG data URI, or URL) where transparent pixels indicate editable areas (OpenAI only)"
                },
                "output_format": {
                    "type": "string",
                    "enum": ["png", "jpeg", "webp"],
                    "description": "Requested output image format, when supported by the provider"
                },
                "edit_boxes": {
                    "type": "array",
                    "maxItems": MAX_EDIT_BOXES,
                    "description": "Normalized 0..1000 rectangles on `image 1` whose interiors may change; pixels outside these feathered boxes stay identical to `image 1`. Use for local region edits, omit for whole-image lighting or style changes",
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["ymin", "xmin", "ymax", "xmax"],
                        "properties": {
                            "ymin": { "type": "integer", "minimum": 0, "maximum": EDIT_BOX_SCALE },
                            "xmin": { "type": "integer", "minimum": 0, "maximum": EDIT_BOX_SCALE },
                            "ymax": { "type": "integer", "minimum": 0, "maximum": EDIT_BOX_SCALE },
                            "xmax": { "type": "integer", "minimum": 0, "maximum": EDIT_BOX_SCALE }
                        }
                    }
                }
            },
            "required": ["prompt"]
        })
    }

    fn timeout_secs(&self) -> Option<u64> {
        Some(180)
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ImageEditArgs = ctx.parse_args(self.name())?;

        if !args.edit_boxes.is_empty() {
            if args.reference_images.is_empty() {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    "edit_boxes requires at least one base image in `reference_images`.",
                ));
            }

            if let Err(reason) = validate_edit_boxes(&args.edit_boxes) {
                return Ok(ToolResult::failure(ctx.tool_call_id, reason));
            }
        }

        let model = args.model.or_else(|| self.default_model.clone());
        let Some(model) = model else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "No image editing model configured. Pass a model argument (e.g., 'openrouter:google/gemini-nano-banana-3').",
            ));
        };

        let Some(provider) = self.providers.get(&model.provider) else {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Provider '{}' not configured", model.provider),
            ));
        };

        let native_edit = uses_native_edit(&model.provider);
        #[cfg(not(feature = "image-edit"))]
        if !native_edit && !args.edit_boxes.is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "edit_boxes pixel locking requires the `image-edit` cargo feature.",
            ));
        }

        let need_fallback_bytes = !native_edit && !args.edit_boxes.is_empty();
        let (images, fallback_base_bytes) = match resolve_image_list(
            &args.reference_images,
            ctx.working_dir.map(PathBuf::as_path),
            Some(&self.protected),
            need_fallback_bytes,
        )
        .await
        {
            Ok(resolved) => resolved,
            Err(reason) => return Ok(ToolResult::failure(ctx.tool_call_id, reason)),
        };

        let mask = match &args.mask {
            Some(raw) => match resolve_image_input(
                raw,
                ctx.working_dir.map(PathBuf::as_path),
                Some(&self.protected),
                false,
                true,
            )
            .await
            {
                Ok(resolved) => Some(resolved.url),
                Err(reason) => return Ok(ToolResult::failure(ctx.tool_call_id, reason)),
            },
            None => None,
        };

        let edit_boxes = args.edit_boxes;
        let locked_count = edit_boxes.len();
        let requested_format = args.output_format;

        let mut stream = if native_edit {
            provider.edit_image(ImageEditRequest {
                model: model.capability_name().to_owned(),
                prompt: args.prompt,
                images,
                resolution: args.size,
                aspect_ratio: args.aspect_ratio,
                quality: args.quality,
                mask,
                output_format: requested_format,
                edit_boxes: edit_boxes.clone(),
                ..Default::default()
            })
        } else {
            let image_config = ImageGenConfig {
                aspect_ratio: args.aspect_ratio,
                size: args.size,
            };

            let message = if images.is_empty() {
                flashmind_types::Message::user(&args.prompt)
            } else {
                use flashmind_types::message::ContentPart;
                let parts = images
                    .into_iter()
                    .map(|url| ContentPart::ImageUrl { url })
                    .collect();
                flashmind_types::Message::user_with_parts(&args.prompt, parts)
            };

            let request = CompletionRequest {
                model: model.clone(),
                messages: vec![message],
                tools: vec![],
                max_tokens: Some(4096),
                reasoning: flashmind_types::model::ReasoningLevel::Off,
                reasoning_summary: None,
                sampling: Default::default(),
                modalities: vec![Modality::Image, Modality::Text],
                audio_config: None,
                image_config: Some(image_config),
                user: ctx.llm.and_then(|llm| llm.user.clone()),
                provider_preferences: ctx.llm.and_then(|llm| llm.provider_preferences.clone()),
                session_id: None,
            };

            provider.complete(request)
        };

        use futures_util::StreamExt;
        let mut saved_files = Vec::new();

        while let Some(event) = stream.next().await {
            match event {
                Ok(StreamEvent::FileAttachment {
                    filename,
                    mut media_type,
                    mut data,
                }) => {
                    #[cfg(feature = "image-edit")]
                    if let Some(base) = &fallback_base_bytes {
                        use anyhow::Context;
                        let base_copy = base.clone();
                        let boxes_copy = edit_boxes.clone();
                        let stitched = tokio::task::spawn_blocking(move || {
                            stitch_edit_boxes(&base_copy, &data, &boxes_copy, requested_format)
                        })
                        .await
                        .context("edit_boxes stitch task failed")?;
                        match stitched {
                            Ok((bytes, mime)) => {
                                data = bytes;
                                media_type = mime.to_owned();
                            }
                            Err(error) => {
                                return Ok(ToolResult::failure(
                                    ctx.tool_call_id,
                                    format!("Pixel-lock compositing failed: {error:#}"),
                                ));
                            }
                        }
                    }
                    #[cfg(not(feature = "image-edit"))]
                    let _ = (
                        &fallback_base_bytes,
                        &edit_boxes,
                        requested_format,
                        &mut media_type,
                        &mut data,
                    );

                    let ext = match media_type.as_str() {
                        "image/jpeg" => "jpg",
                        _ => media_type.split('/').next_back().unwrap_or("png"),
                    };
                    let output_path = save_output(&self.output_dir, "image", ext, &data)?;

                    let size_kb = data.len() / 1024;
                    tracing::debug!(
                        path = %output_path.display(),
                        size_kb,
                        media_type = %media_type,
                        orig_filename = %filename,
                        locked_boxes = locked_count,
                        "Image saved"
                    );
                    saved_files.push((output_path, size_kb));
                }
                Ok(StreamEvent::Finished(_)) => break,
                Err(e) => {
                    return Ok(ToolResult::failure(
                        ctx.tool_call_id,
                        format!("Image edit failed: {e}"),
                    ));
                }
                _ => {}
            }
        }

        if saved_files.is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "No images were generated. The model may not support image editing.",
            ));
        }

        Ok(
            ToolResult::success(ctx.tool_call_id, describe_saved_images(&saved_files))
                .with_files(saved_files.into_iter().map(|(path, _)| path).collect()),
        )
    }

    fn humanize(&self, args: &Value) -> String {
        let prompt = args.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        format!("Editing image: {}", truncate_utf8(prompt, 60))
    }
}

#[cfg(all(test, feature = "image-edit"))]
mod tests {
    use std::io::Cursor;

    use super::*;
    use image::{ImageBuffer, ImageFormat, Rgba};

    fn solid_png(width: u32, height: u32, color: [u8; 4]) -> Vec<u8> {
        let img = ImageBuffer::from_pixel(width, height, Rgba(color));
        let mut out = Vec::new();
        img.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .unwrap();
        out
    }

    #[test]
    fn stitch_edit_boxes_preserves_unmarked_pixels_and_applies_interior() {
        let base = solid_png(200, 200, [10, 20, 30, 255]);
        let edited = solid_png(200, 200, [240, 180, 60, 255]);
        let boxes = [EditBox {
            ymin: 400,
            xmin: 400,
            ymax: 600,
            xmax: 600,
        }];
        let (stitched, mime) =
            stitch_edit_boxes(&base, &edited, &boxes, Some(ImageOutputFormat::Png)).unwrap();
        assert_eq!(mime, "image/png");
        let decoded = image::load_from_memory(&stitched).unwrap().to_rgba8();
        assert_eq!(decoded.get_pixel(5, 5).0, [10, 20, 30, 255]);
        assert_eq!(decoded.get_pixel(195, 195).0, [10, 20, 30, 255]);
        assert_eq!(decoded.get_pixel(100, 100).0, [240, 180, 60, 255]);
    }

    #[cfg(feature = "http")]
    #[tokio::test]
    async fn image_edit_executes_natively_and_blocks_protected_files() {
        use std::net::Ipv4Addr;

        use base64::Engine;
        use flashmind_llm::image_edit::{ImageEditBackend, ImageEditProvider};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let base_png = solid_png(200, 200, [15, 25, 35, 255]);
        let edited_png = solid_png(200, 200, [220, 90, 40, 255]);

        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("base.png");
        let secret_path = dir.path().join("private.png");
        std::fs::write(&base_path, &base_png).unwrap();
        std::fs::write(&secret_path, &base_png).unwrap();

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let base_url =
            url::Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let data_uri = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&edited_png)
        );
        let serve = async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut headers = Vec::new();
            while !headers.ends_with(b"\r\n\r\n") {
                headers.push(socket.read_u8().await.unwrap());
            }
            let reply = json!({"images": [{"url": data_uri}]}).to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
        };

        let guard = Arc::new(ProtectedPaths::new(dir.path()).with_private([secret_path.clone()]));
        let fal_provider = ImageEditProvider::new(
            ImageEditBackend::Fal,
            "example-key",
            Some(base_url),
            serde_json::Map::new(),
        )
        .unwrap();
        let providers: ProviderRegistry = Arc::new(
            [(
                Provider::Custom("fal".into()),
                Arc::new(fal_provider) as Arc<dyn flashmind_types::LlmProvider>,
            )]
            .into(),
        );

        let tool = ImageEditTool::new(
            Some("fal:alibaba/qwen-image-3.5/edit".parse().unwrap()),
            dir.path().to_path_buf(),
            providers.clone(),
        )
        .with_protected(guard.clone());

        let (result, ()) = tokio::join!(
            crate::tests::execute_tool(
                &tool,
                "edit-1",
                json!({
                    "prompt": "Paint center orange. Keep everything outside identical to image 1.",
                    "reference_images": [base_path],
                    "edit_boxes": [{"ymin": 400, "xmin": 400, "ymax": 600, "xmax": 600}],
                }),
            ),
            serve
        );
        let result = result.unwrap();
        assert!(result.is_success(), "{}", result.output());
        assert_eq!(result.files().len(), 1);
        let saved = image::open(&result.files()[0]).unwrap().to_rgba8();
        assert_eq!(saved.get_pixel(4, 4).0, [15, 25, 35, 255]);
        assert_eq!(saved.get_pixel(100, 100).0, [220, 90, 40, 255]);

        let blocked = crate::tests::execute_tool(
            &tool,
            "edit-2",
            json!({
                "prompt": "Leak it",
                "reference_images": [secret_path],
            }),
        )
        .await
        .unwrap();
        assert!(!blocked.is_success());
        assert!(
            blocked.output().contains("protected"),
            "{}",
            blocked.output()
        );

        let gen_tool = crate::image_gen::GenerateImageTool::new(
            Some("fal:fal-ai/flux-2".parse().unwrap()),
            dir.path().to_path_buf(),
            providers,
        )
        .with_protected(guard);
        let gen_blocked = crate::tests::execute_tool(
            &gen_tool,
            "gen-1",
            json!({
                "prompt": "Style transfer",
                "reference_images": [dir.path().join(".env")],
            }),
        )
        .await
        .unwrap();
        assert!(!gen_blocked.is_success());
        assert!(
            gen_blocked.output().contains("protected"),
            "{}",
            gen_blocked.output()
        );
    }
}
