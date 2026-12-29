//! Image reading tool for vision models and text-only models.

use std::sync::Arc;

use async_trait::async_trait;
use base64::Engine;
use futures_util::StreamExt;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use tracing::debug;

use flashmind_types::llm::{CompletionRequest, LlmProvider, ProviderRegistry, StreamEvent};
use flashmind_types::message::{ContentPart, Message};
use flashmind_types::model::{AgentLlmConfig, Model, ReasoningLevel, SamplingParams};
use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use crate::file_ops::{expand_tilde, resolve_path};

const OCR_SYSTEM_PROMPT: &str = "You are an image description assistant. Describe the image in detail, including any text, objects, colors, layout, and notable features. Be thorough but concise.";

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageArgs {
    path: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    media_type: Option<String>,
}

fn mime_type(path: &str) -> &'static str {
    flashmind_types::llm::mime_from_extension(std::path::Path::new(path))
}

/// The MIME type to send for an image: what its first bytes say, or
/// `declared` for a format that is not checked here. An error when it is
/// declared as a common format and is none of them. A provider would reject
/// the whole request for it.
pub(crate) fn image_media_type<'a>(declared: &'a str, bytes: &[u8]) -> Result<&'a str, String> {
    let found = match bytes {
        [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n', ..] => "image/png",
        [0xff, 0xd8, 0xff, ..] => "image/jpeg",
        [b'G', b'I', b'F', b'8', ..] => "image/gif",
        [
            b'R',
            b'I',
            b'F',
            b'F',
            _,
            _,
            _,
            _,
            b'W',
            b'E',
            b'B',
            b'P',
            ..,
        ] => "image/webp",
        _ => {
            return match declared {
                "image/png" | "image/jpeg" | "image/jpg" | "image/gif" | "image/webp" => {
                    Err(format!(
                        "This file is not a PNG, JPEG, GIF or WebP image, although its name or type says {declared}. Check the file. If it is another image format, set media_type."
                    ))
                }
                _ => Ok(declared),
            };
        }
    };
    Ok(found)
}

async fn find_vision_model(providers: &ProviderRegistry) -> Option<(Model, Arc<dyn LlmProvider>)> {
    for (provider_type, provider) in providers.iter() {
        let models = provider.list_models().await.unwrap_or_default();
        for m in &models {
            let model: Model = match format!("{provider_type}:{}", m.id).parse() {
                Ok(m) => m,
                Err(_) => continue,
            };
            let caps = provider.capabilities(&model).await;
            if caps.images {
                return Some((model, Arc::clone(provider)));
            }
        }
    }
    None
}

async fn describe_image(
    provider: &dyn LlmProvider,
    model: &Model,
    media_type: &str,
    data: &str,
    agent: Option<&AgentLlmConfig>,
) -> anyhow::Result<String> {
    let image_part = ContentPart::Image {
        media_type: media_type.to_string(),
        data: data.to_string(),
    };

    let messages = vec![
        Message::system(OCR_SYSTEM_PROMPT),
        Message::user_with_parts("Please describe this image in detail.", vec![image_part]),
    ];

    let request = CompletionRequest {
        model: model.clone(),
        messages,
        tools: vec![],
        max_tokens: Some(4096),
        reasoning: ReasoningLevel::Off,
        reasoning_summary: None,
        sampling: SamplingParams {
            temperature: Some(Decimal::new(7, 1)),
            ..Default::default()
        },
        modalities: vec![],
        audio_config: None,
        image_config: None,
        user: agent.and_then(|llm| llm.user.clone()),
        provider_preferences: agent.and_then(|llm| llm.provider_preferences.clone()),
        session_id: None,
    };

    let mut stream = provider.complete(request);
    let mut description = String::new();

    while let Some(result) = stream.next().await {
        match result {
            Ok(StreamEvent::ContentDelta(text)) => description.push_str(&text),
            Ok(StreamEvent::Finished(_)) => break,
            Err(e) => return Err(e),
            _ => {}
        }
    }

    Ok(description)
}

/// Image reading and OCR tool.
pub struct ImageReadTool {
    pub providers: ProviderRegistry,
    pub ocr_model: Option<Model>,
}

#[async_trait]
impl Tool for ImageReadTool {
    fn name(&self) -> &str {
        "image_read"
    }

    fn description(&self) -> &str {
        "Read an image file and return its content for analysis. Vision-capable models receive the image directly; other models get an OCR text description."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the image file to read"
                },
                "model": {
                    "type": "string",
                    "description": "Optional model to use (provider/model format, e.g. 'ollama/llava'). Defaults to configured OCR model."
                }
            },
            "required": ["path"]
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: ImageArgs = ctx.parse_args(self.name())?;

        let path_str = expand_tilde(&args.path);
        let resolved_path = resolve_path(&path_str, ctx.working_dir);

        debug!(path = %resolved_path.display(), "image_read requested");

        let bytes = match tokio::fs::read(&resolved_path).await {
            Ok(b) => b,
            Err(e) => {
                debug!(path = %resolved_path.display(), error = %e, "image_read failed");
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("Error reading image: {}", e),
                ));
            }
        };

        let mime = args
            .media_type
            .as_deref()
            .unwrap_or_else(|| mime_type(args.path.as_str()));
        let mime = match image_media_type(mime, &bytes) {
            Ok(mime) => mime,
            Err(error) => return Ok(ToolResult::failure(ctx.tool_call_id, error)),
        };
        let base64_data = base64::engine::general_purpose::STANDARD.encode(&bytes);

        if let (Some(llm), Some(provider)) = (ctx.llm, &ctx.provider)
            && args.model.is_none()
            && provider.capabilities(&llm.model).await.images
        {
            return Ok(ToolResult::success(
                ctx.tool_call_id,
                format!("Image loaded: {}", args.path),
            )
            .with_parts(vec![ContentPart::Image {
                media_type: mime.to_string(),
                data: base64_data,
            }])
            .with_files(vec![resolved_path]));
        }

        let (model, provider) = if let Some(model_str) = &args.model {
            let model = model_str.parse::<Model>()?;
            let provider = self
                .providers
                .get(&model.provider)
                .ok_or_else(|| anyhow::anyhow!("No provider available for model: {model_str}"))?;
            (model, Arc::clone(provider))
        } else if let Some(model) = &self.ocr_model {
            let provider = self
                .providers
                .get(&model.provider)
                .ok_or_else(|| anyhow::anyhow!("No provider available for model: {model}"))?;
            (model.clone(), Arc::clone(provider))
        } else {
            match find_vision_model(&self.providers).await {
                Some(found) => found,
                None => {
                    return Ok(ToolResult::failure(
                        ctx.tool_call_id,
                        "No vision-capable model found. Configure a vision model or specify one with the model parameter.",
                    ));
                }
            }
        };
        if !provider.capabilities(&model).await.images {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Model {model} does not support images."),
            ));
        }
        let description =
            describe_image(provider.as_ref(), &model, mime, &base64_data, ctx.llm).await?;
        if description.trim().is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "Vision model returned an empty description.",
            ));
        }
        Ok(ToolResult::success(ctx.tool_call_id, description).with_files(vec![resolved_path]))
    }

    fn max_output_bytes(&self) -> usize {
        usize::MAX
    }

    fn max_output_lines(&self) -> usize {
        usize::MAX
    }

    fn humanize(&self, args: &serde_json::Value) -> String {
        let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Reading image {}", path)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    /// The bytes every PNG file starts with.
    pub(crate) const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

    #[test]
    fn the_bytes_decide_the_type_of_a_common_image() {
        let jpeg = b"\xff\xd8\xff\xe0";
        for (declared, bytes, expected) in [
            ("image/png", PNG, "image/png"),
            ("image/png", jpeg, "image/jpeg"),
            ("application/octet-stream", b"GIF89a", "image/gif"),
            ("image/jpeg", b"RIFF\0\0\0\0WEBPVP8 ", "image/webp"),
            // Other formats go to the provider as they are.
            ("image/heic", b"\0\0\0\x18ftypheic", "image/heic"),
            ("image/bmp", b"BM", "image/bmp"),
        ] {
            assert_eq!(image_media_type(declared, bytes), Ok(expected));
        }
        for bytes in [&b"<html>not found</html>"[..], b""] {
            for declared in ["image/png", "image/jpeg", "image/gif", "image/webp"] {
                let error = image_media_type(declared, bytes).unwrap_err();
                assert!(error.contains("media_type"), "{error}");
            }
        }
    }

    #[tokio::test]
    async fn a_file_that_is_no_image_is_an_error_and_not_an_attachment() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("page.png"), "<html>").unwrap();
        let cwd = dir.path().to_path_buf();
        let token = CancellationToken::new();
        let llm = AgentLlmConfig::new("ollama:test".parse().unwrap());
        let reader = || ImageReadTool {
            providers: Arc::new(Default::default()),
            ocr_model: None,
        };
        let attach = crate::attach::AttachTool {
            protected: Arc::new(crate::protected::ProtectedPaths::new(dir.path())),
            image_reader: reader(),
        };
        for tool in [&attach as &dyn Tool, &reader()] {
            let context = ToolContext::new("call", json!({"path": "page.png"}), Some(&cwd), &token)
                .with_llm(&llm)
                .with_provider(Arc::new(VisionProvider));
            let result = tool.execute(context).await.unwrap();
            assert!(!result.is_success(), "{}", tool.name());
        }
    }

    #[test]
    fn image_args_rejects_unknown_fields() {
        let error = serde_json::from_value::<ImageArgs>(json!({"unexpected_parameter": true}))
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("unknown field `unexpected_parameter`")
        );
    }

    use super::*;
    use std::collections::HashMap;

    use flashmind_types::{
        AgentLlmConfig, CompletionStream, FinishReason, ModelCapabilities, Provider,
    };
    use tokio_util::sync::CancellationToken;

    #[tokio::test]
    async fn explicit_model_is_used_even_with_a_vision_parent() {
        let dir = tempfile::tempdir().unwrap();
        tokio::fs::write(dir.path().join("sample.png"), PNG)
            .await
            .unwrap();
        let cwd = dir.path().to_path_buf();
        let token = CancellationToken::new();
        let llm = AgentLlmConfig::new("ollama:parent".parse().unwrap());
        let mut providers = HashMap::new();
        providers.insert(
            Provider::Ollama,
            Arc::new(VisionProvider) as Arc<dyn LlmProvider>,
        );
        let tool = ImageReadTool {
            providers: Arc::new(providers),
            ocr_model: None,
        };
        let context = ToolContext::new(
            "call",
            json!({"path":"sample.png", "model":"ollama:explicit"}),
            Some(&cwd),
            &token,
        )
        .with_llm(&llm)
        .with_provider(Arc::new(VisionProvider));
        let result = tool.execute(context).await.unwrap();
        assert_eq!(result.output(), "A test image");
    }

    struct VisionProvider;
    struct TextProvider;

    #[async_trait]
    impl LlmProvider for VisionProvider {
        fn name(&self) -> &str {
            "test"
        }
        fn provider(&self) -> Provider {
            Provider::Ollama
        }
        fn complete(&self, _: CompletionRequest) -> CompletionStream {
            Box::pin(futures_util::stream::iter([
                Ok(StreamEvent::ContentDelta("A test image".into())),
                Ok(StreamEvent::Finished(FinishReason::Stop)),
            ]))
        }
    }

    #[async_trait]
    impl LlmProvider for TextProvider {
        fn name(&self) -> &str {
            "text"
        }
        fn provider(&self) -> Provider {
            Provider::Ollama
        }
        async fn capabilities(&self, _: &Model) -> ModelCapabilities {
            ModelCapabilities {
                images: false,
                ..Default::default()
            }
        }
        fn complete(&self, _: CompletionRequest) -> CompletionStream {
            Box::pin(futures_util::stream::empty())
        }
    }

    #[tokio::test]
    async fn text_model_receives_description_from_vision_model() {
        let dir = tempfile::tempdir().unwrap();
        tokio::fs::write(dir.path().join("sample.png"), PNG)
            .await
            .unwrap();
        let cwd = dir.path().to_path_buf();
        let token = CancellationToken::new();
        let llm = AgentLlmConfig::new("ollama:text".parse().unwrap());
        let mut providers = HashMap::new();
        providers.insert(
            Provider::Ollama,
            Arc::new(VisionProvider) as Arc<dyn LlmProvider>,
        );
        let tool = ImageReadTool {
            providers: Arc::new(providers),
            ocr_model: Some("ollama:vision".parse().unwrap()),
        };
        let context = ToolContext::new("call", json!({"path": "sample.png"}), Some(&cwd), &token)
            .with_llm(&llm)
            .with_provider(Arc::new(TextProvider));
        let result = tool.execute(context).await.unwrap();
        assert_eq!(result.output(), "A test image");
        assert!(
            result
                .content()
                .iter()
                .all(|part| matches!(part, ContentPart::Text { .. }))
        );
    }

    #[tokio::test]
    async fn vision_model_receives_image_content_instead_of_base64_text() {
        let dir = tempfile::tempdir().unwrap();
        tokio::fs::write(dir.path().join("sample.png"), PNG)
            .await
            .unwrap();
        let cwd = dir.path().to_path_buf();
        let token = CancellationToken::new();
        let llm = AgentLlmConfig::new("ollama:test".parse().unwrap());
        let tool = ImageReadTool {
            providers: Arc::new(Default::default()),
            ocr_model: None,
        };
        let context = ToolContext::new("call", json!({"path": "sample.png"}), Some(&cwd), &token)
            .with_llm(&llm)
            .with_provider(Arc::new(VisionProvider));
        let result = tool.execute(context).await.unwrap();
        assert!(result.is_success());
        assert!(!result.output().contains("iVBORw0KGgo="));
        assert!(
            result.content().iter().any(|part| matches!(part, ContentPart::Image { media_type, data } if media_type == "image/png" && data == "iVBORw0KGgo="))
        );
    }
}
