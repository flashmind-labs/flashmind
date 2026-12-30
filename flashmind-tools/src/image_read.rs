//! Descriptions of images by a vision model, for a model that cannot see them.

use std::path::PathBuf;
use std::sync::Arc;

use base64::Engine;
use futures_util::StreamExt;
use rust_decimal::Decimal;
use tracing::debug;

use flashmind_types::llm::{CompletionRequest, LlmProvider, ProviderRegistry, StreamEvent};
use flashmind_types::message::{ContentPart, Message};
use flashmind_types::model::{AgentLlmConfig, Model, ReasoningLevel, SamplingParams};
use flashmind_types::tool::{ToolContext, ToolResult};

const OCR_SYSTEM_PROMPT: &str = "You are an image description assistant. Describe the image in detail, including any text, objects, colors, layout, and notable features. Be thorough but concise.";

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

/// Answers `ctx` with a description of the image at `path`, which is declared
/// as `media_type`. The vision model is `model`, else `ocr_model`, else the
/// first of `providers` that takes images.
pub(crate) async fn read_image(
    ctx: ToolContext<'_>,
    path: PathBuf,
    media_type: &str,
    model: Option<&str>,
    ocr_model: Option<&Model>,
    providers: &ProviderRegistry,
) -> anyhow::Result<ToolResult> {
    debug!(path = %path.display(), "image_read requested");

    let bytes = match tokio::fs::read(&path).await {
        Ok(bytes) => bytes,
        Err(error) => {
            debug!(path = %path.display(), %error, "image_read failed");
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                format!("Error reading image: {error}"),
            ));
        }
    };
    let mime = match image_media_type(media_type, &bytes) {
        Ok(mime) => mime,
        Err(error) => return Ok(ToolResult::failure(ctx.tool_call_id, error)),
    };

    let chosen = match model {
        Some(name) => Some((name.parse::<Model>()?, name.to_owned())),
        None => ocr_model.map(|model| (model.clone(), model.to_string())),
    };
    let (model, provider) = if let Some((model, name)) = chosen {
        let provider = providers
            .get(&model.provider)
            .ok_or_else(|| anyhow::anyhow!("No provider available for model: {name}"))?;
        (model, Arc::clone(provider))
    } else {
        match find_vision_model(providers).await {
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
    let data = base64::engine::general_purpose::STANDARD.encode(&bytes);
    let description = describe_image(provider.as_ref(), &model, mime, &data, ctx.llm).await?;
    if description.trim().is_empty() {
        return Ok(ToolResult::failure(
            ctx.tool_call_id,
            "Vision model returned an empty description.",
        ));
    }
    Ok(ToolResult::success(ctx.tool_call_id, description).with_files(vec![path]))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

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
}
