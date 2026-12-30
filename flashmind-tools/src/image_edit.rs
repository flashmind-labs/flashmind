//! Image edit tool: edits or transforms images via native image-edit APIs or multimodal chat models.

use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Context;
use async_trait::async_trait;
use serde_json::{Value, json};

use crate::image_gen::{
    describe_saved_images, resolve_image_input, resolve_image_list, save_output,
};
use crate::protected::ProtectedPaths;
use crate::utils::truncate_utf8;
use flashmind_types::llm::{
    EDIT_BOX_SCALE, EditBox, ImageGenConfig, ImageOutputFormat, MAX_EDIT_BOXES, Modality,
};
use flashmind_types::model::Model;
use flashmind_types::tool::{Tool, ToolContext, ToolResult};
use flashmind_types::{CompletionRequest, ImageEditRequest, Provider, StreamEvent};

pub use flashmind_types::llm::ProviderRegistry;

/// Composites `edited_bytes` onto `base_bytes` inside `boxes` (normalized `0..=1000`) with
/// padding and smoothstep feathering, keeping untouched pixels outside `boxes` identical
/// to `base_bytes`.
pub fn stitch_edit_boxes(
    base_bytes: &[u8],
    edited_bytes: &[u8],
    boxes: &[EditBox],
    output_format: Option<ImageOutputFormat>,
) -> anyhow::Result<(Vec<u8>, &'static str)> {
    use image::{DynamicImage, ImageFormat, imageops::FilterType};

    for (index, region) in boxes.iter().enumerate() {
        region.validate(index).map_err(anyhow::Error::msg)?;
    }

    let base = image::load_from_memory(base_bytes)
        .context("could not decode base image for edit_boxes")?
        .to_rgba8();
    let (width, height) = base.dimensions();
    let edited_raw = image::load_from_memory(edited_bytes)
        .context("could not decode edited image for edit_boxes")?
        .to_rgba8();
    let edited = if edited_raw.dimensions() == (width, height) {
        edited_raw
    } else {
        image::imageops::resize(&edited_raw, width, height, FilterType::Lanczos3)
    };

    let max_dim = width.max(height) as f32;
    let pad = (max_dim * 0.025).max(8.0);
    let feather = (max_dim * 0.035).max(12.0);
    let scale = f32::from(EDIT_BOX_SCALE);

    struct PixelBounds {
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
    }

    let pixel_boxes: Vec<PixelBounds> = boxes
        .iter()
        .map(|b| PixelBounds {
            x0: (f32::from(b.xmin) / scale) * (width as f32) - pad,
            y0: (f32::from(b.ymin) / scale) * (height as f32) - pad,
            x1: (f32::from(b.xmax) / scale) * (width as f32) + pad,
            y1: (f32::from(b.ymax) / scale) * (height as f32) + pad,
        })
        .collect();

    let mut out = base;

    for (x, y, base_px) in out.enumerate_pixels_mut() {
        let fx = x as f32 + 0.5;
        let fy = y as f32 + 0.5;
        let mut alpha = 0.0_f32;

        for region in &pixel_boxes {
            let dx = (region.x0 - fx).max(0.0).max(fx - region.x1);
            let dy = (region.y0 - fy).max(0.0).max(fy - region.y1);
            let dist = dx.hypot(dy);

            if dist <= 0.0 {
                alpha = 1.0;
                break;
            }

            if dist < feather {
                let t = dist / feather;
                let smooth = 1.0 - t * t * (3.0 - 2.0 * t);
                alpha = alpha.max(smooth);
            }
        }

        if alpha <= 0.0 {
            continue;
        }

        let ed_px = edited.get_pixel(x, y);

        if alpha >= 1.0 {
            *base_px = *ed_px;
            continue;
        }

        for ch in 0..4 {
            let b = f32::from(base_px.0[ch]);
            let e = f32::from(ed_px.0[ch]);
            base_px.0[ch] = (b + (e - b) * alpha).round().clamp(0.0, 255.0) as u8;
        }
    }

    let chosen = output_format.unwrap_or(ImageOutputFormat::Png);
    let mut encoded = Vec::new();
    match chosen {
        ImageOutputFormat::Png => {
            out.write_to(&mut Cursor::new(&mut encoded), ImageFormat::Png)
                .context("could not encode stitched PNG")?;
            Ok((encoded, "image/png"))
        }
        ImageOutputFormat::Jpeg => {
            DynamicImage::ImageRgba8(out)
                .to_rgb8()
                .write_to(&mut Cursor::new(&mut encoded), ImageFormat::Jpeg)
                .context("could not encode stitched JPEG")?;
            Ok((encoded, "image/jpeg"))
        }
        ImageOutputFormat::Webp => {
            out.write_to(&mut Cursor::new(&mut encoded), ImageFormat::WebP)
                .context("could not encode stitched WebP")?;
            Ok((encoded, "image/webp"))
        }
    }
}

fn uses_native_edit(provider: &Provider) -> bool {
    matches!(provider, Provider::OpenAi | Provider::OpenRouter)
        || matches!(
            provider,
            Provider::Custom(name) if matches!(name.as_str(), "google" | "fal" | "venice")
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

            if args.edit_boxes.len() > MAX_EDIT_BOXES {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("At most {MAX_EDIT_BOXES} edit_boxes are allowed."),
                ));
            }

            for (index, region) in args.edit_boxes.iter().enumerate() {
                if let Err(reason) = region.validate(index) {
                    return Ok(ToolResult::failure(ctx.tool_call_id, reason));
                }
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

        let need_base_bytes = !args.edit_boxes.is_empty();
        let (images, base_bytes) = match resolve_image_list(
            &args.reference_images,
            ctx.working_dir.map(PathBuf::as_path),
            Some(&self.protected),
            need_base_bytes,
        )
        .await
        {
            Ok(resolved) => resolved,
            Err(reason) => return Ok(ToolResult::failure(ctx.tool_call_id, reason)),
        };

        let mask = match &args.mask {
            Some(raw) => {
                match resolve_image_input(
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
                }
            }
            None => None,
        };

        let edit_boxes = args.edit_boxes;
        let requested_format = args.output_format;

        let mut stream = if uses_native_edit(&model.provider) {
            provider.edit_image(ImageEditRequest {
                model: model.capability_name().to_owned(),
                prompt: args.prompt,
                images,
                resolution: args.size,
                aspect_ratio: args.aspect_ratio,
                quality: args.quality,
                mask,
                output_format: requested_format,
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
                    if let Some(base) = &base_bytes {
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
                        locked_boxes = edit_boxes.len(),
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

#[cfg(test)]
mod tests {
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

    struct FixedEditProvider {
        output_png: Vec<u8>,
    }

    #[async_trait]
    impl flashmind_types::LlmProvider for FixedEditProvider {
        fn name(&self) -> &str {
            "fixed"
        }

        fn provider(&self) -> Provider {
            Provider::Custom("fal".into())
        }

        fn complete(&self, _req: CompletionRequest) -> flashmind_types::CompletionStream {
            unreachable!("fal uses native edit_image")
        }

        fn edit_image(&self, req: ImageEditRequest) -> flashmind_types::CompletionStream {
            assert_eq!(req.images.len(), 1);
            assert!(req.images[0].starts_with("data:image/png;base64,"));
            let data = self.output_png.clone();
            Box::pin(futures_util::stream::iter([
                Ok(StreamEvent::FileAttachment {
                    filename: "edited.png".into(),
                    media_type: "image/png".into(),
                    data,
                }),
                Ok(StreamEvent::Finished(flashmind_types::FinishReason::Stop)),
            ]))
        }
    }

    #[tokio::test]
    async fn image_edit_executes_with_local_file_and_edit_boxes_and_blocks_protected_files() {
        let dir = tempfile::tempdir().unwrap();
        let base_path = dir.path().join("base.png");
        let secret_path = dir.path().join("private.png");
        let base_png = solid_png(200, 200, [15, 25, 35, 255]);
        let edited_png = solid_png(200, 200, [220, 90, 40, 255]);
        std::fs::write(&base_path, &base_png).unwrap();
        std::fs::write(&secret_path, &base_png).unwrap();

        let guard = Arc::new(ProtectedPaths::new(dir.path()).with_private([secret_path.clone()]));
        let providers: ProviderRegistry = Arc::new(
            [(
                Provider::Custom("fal".into()),
                Arc::new(FixedEditProvider {
                    output_png: edited_png,
                }) as Arc<dyn flashmind_types::LlmProvider>,
            )]
            .into(),
        );

        let tool = ImageEditTool::new(
            Some("fal:alibaba/qwen-image-3.5/edit".parse().unwrap()),
            dir.path().to_path_buf(),
            providers.clone(),
        )
        .with_protected(guard.clone());

        let result = crate::tests::execute_tool(
            &tool,
            "edit-1",
            json!({
                "prompt": "Paint the center square orange. Keep everything outside identical to image 1.",
                "reference_images": [base_path],
                "edit_boxes": [{"ymin": 400, "xmin": 400, "ymax": 600, "xmax": 600}],
            }),
        )
        .await
        .unwrap();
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
