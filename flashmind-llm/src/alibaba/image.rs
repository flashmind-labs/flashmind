//! Alibaba DashScope Qwen Image generation and editing via `/services/aigc/multimodal-generation/generation`.

use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use flashmind_types::{
    CompletionStream, FinishReason, ImageEditRequest, ImageGenRequest, StreamEvent,
};
use reqwest::RequestBuilder;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;

use crate::http::{add_extra_args, http_client_builder};
use crate::media_download::load_image;

const IMAGE_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(120);

/// Generate one or more images with Qwen Image models on DashScope.
pub(crate) fn generate(
    builder: RequestBuilder,
    request: ImageGenRequest,
    extra: Map<String, Value>,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        let payload = build_generation_payload(request, &extra)?;
        let urls = send_multimodal_image_request(builder, &payload).await?;
        let client = http_client_builder().timeout(IMAGE_DOWNLOAD_TIMEOUT).build()?;
        for url in urls {
            let image = load_image(&client, &url)
                .await
                .context("cannot download Alibaba image")?;
            yield StreamEvent::FileAttachment {
                filename: String::new(),
                media_type: image.media_type,
                data: image.data,
            };
        }
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

/// Edit an image (or combine multiple input images) with Qwen Image Edit / 2.0+ models on DashScope.
pub(crate) fn edit(
    builder: RequestBuilder,
    request: ImageEditRequest,
    extra: Map<String, Value>,
) -> CompletionStream {
    Box::pin(async_stream::try_stream! {
        if request.markup.is_some() {
            Err(anyhow::anyhow!("Alibaba image editing does not support markup overlays"))?;
        }
        if !request.image_edit_details.is_empty() {
            Err(anyhow::anyhow!("Alibaba image editing does not support image_edit_details"))?;
        }
        let payload = build_edit_payload(request, &extra)?;
        let urls = send_multimodal_image_request(builder, &payload).await?;
        let client = http_client_builder().timeout(IMAGE_DOWNLOAD_TIMEOUT).build()?;
        for url in urls {
            let image = load_image(&client, &url)
                .await
                .context("cannot download Alibaba edited image")?;
            yield StreamEvent::FileAttachment {
                filename: String::new(),
                media_type: image.media_type,
                data: image.data,
            };
        }
        yield StreamEvent::Finished(FinishReason::Stop);
    })
}

#[derive(Deserialize)]
struct MultimodalResponse {
    output: Option<MultimodalOutput>,
    code: Option<String>,
    message: Option<String>,
}

#[derive(Deserialize)]
struct MultimodalOutput {
    #[serde(default)]
    choices: Vec<MultimodalChoice>,
}

#[derive(Deserialize)]
struct MultimodalChoice {
    message: MultimodalMessage,
}

#[derive(Deserialize)]
struct MultimodalMessage {
    #[serde(default)]
    content: Vec<MultimodalContent>,
}

#[derive(Deserialize)]
struct MultimodalContent {
    image: Option<String>,
}

fn build_generation_payload(request: ImageGenRequest, extra: &Map<String, Value>) -> Result<Value> {
    check_protected_extra(extra)?;
    ensure!(
        request.style.is_none(),
        "Alibaba image generation does not support --style"
    );
    ensure!(
        request.quality.is_none(),
        "Alibaba image generation does not support --quality"
    );
    ensure!(
        request.output_format.is_none(),
        "Alibaba image generation does not support --format"
    );
    if let Some(n) = request.n {
        let max_outputs = if is_wan27_image(&request.model) { 4 } else { 6 };
        ensure!(
            (1..=max_outputs).contains(&n),
            "Alibaba image generation supports 1 to {max_outputs} images for this model"
        );
    }
    check_image_count(&request.model, request.input_references.len())?;
    for reference in &request.input_references {
        validate_input_image(reference)?;
    }

    let size = resolve_image_size(
        &request.model,
        request.size.as_deref(),
        request.aspect_ratio.as_deref(),
    )?;
    let mut content = Vec::with_capacity(request.input_references.len() + 1);
    for image in request.input_references {
        content.push(json!({"image": image}));
    }
    content.push(json!({"text": request.prompt}));

    let mut parameters = Map::new();
    if let Some(size) = size {
        parameters.insert("size".into(), json!(size));
    }
    if let Some(n) = request.n {
        parameters.insert("n".into(), json!(n));
    }
    finalize_payload(request.model, content, parameters, extra)
}

fn build_edit_payload(request: ImageEditRequest, extra: &Map<String, Value>) -> Result<Value> {
    check_protected_extra(extra)?;
    ensure!(
        !request.images.is_empty(),
        "at least one input image is required"
    );
    ensure!(
        request.mask.is_none(),
        "Alibaba image editing does not support --mask"
    );
    ensure!(
        request.quality.is_none(),
        "Alibaba image editing does not support --quality"
    );
    ensure!(
        request.output_format.is_none(),
        "Alibaba image editing does not support --format"
    );
    check_image_count(&request.model, request.images.len())?;
    for image in &request.images {
        validate_input_image(image)?;
    }

    let size = resolve_image_size(
        &request.model,
        request.resolution.as_deref(),
        request.aspect_ratio.as_deref(),
    )?;
    let mut content = Vec::with_capacity(request.images.len() + 1);
    for image in request.images {
        content.push(json!({"image": image}));
    }
    content.push(json!({"text": request.prompt}));

    let mut parameters = Map::new();
    if let Some(size) = size {
        parameters.insert("size".into(), json!(size));
    }
    finalize_payload(request.model, content, parameters, extra)
}

fn finalize_payload(
    model: String,
    content: Vec<Value>,
    parameters: Map<String, Value>,
    extra: &Map<String, Value>,
) -> Result<Value> {
    let mut body = json!({
        "model": model,
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": content,
                }
            ]
        }
    });
    if !parameters.is_empty() {
        body["parameters"] = Value::Object(parameters);
    }
    add_extra_args(body, extra)
}

fn check_protected_extra(extra: &Map<String, Value>) -> Result<()> {
    for key in ["model", "input"] {
        ensure!(
            !extra.contains_key(key),
            "{key} is controlled by the image command"
        );
    }
    if let Some(params) = extra.get("parameters").and_then(Value::as_object) {
        for key in ["size", "n"] {
            ensure!(
                !params.contains_key(key),
                "parameters.{key} is controlled by the image command"
            );
        }
    }
    Ok(())
}

pub(crate) fn validate_input_image(value: &str) -> Result<()> {
    if let Some(rest) = value.strip_prefix("data:") {
        let Some((meta, _)) = rest.split_once(',') else {
            bail!("invalid image data URI");
        };
        let Some(mime) = meta.strip_suffix(";base64") else {
            bail!("expected a base64 image data URI");
        };
        ensure!(
            matches!(
                mime,
                "image/png" | "image/jpeg" | "image/webp" | "image/bmp"
            ),
            "unsupported input image MIME type: {mime}"
        );
        return Ok(());
    }
    let url = Url::parse(value).context("invalid input image URL")?;
    ensure!(url.scheme() == "https", "input image URL must use HTTPS");
    Ok(())
}

fn is_wan27_image(model: &str) -> bool {
    matches!(model, "wan2.7-image" | "wan2.7-image-pro")
}

fn check_image_count(model: &str, count: usize) -> Result<()> {
    let max = match model {
        "qwen-image-3.5" | "qwen-image-2.1-pro" | "qwen-image-2.1-turbo" => 10,
        "qwen-image-3.0" | "qwen-image-3.0-pro" => 3,
        "wan2.7-image" | "wan2.7-image-pro" => 9,
        _ => return Ok(()),
    };
    ensure!(count <= max, "{model} supports up to {max} input images");
    Ok(())
}

fn resolve_image_size(
    model: &str,
    size: Option<&str>,
    aspect_ratio: Option<&str>,
) -> Result<Option<String>> {
    ensure!(
        !(size.is_some() && aspect_ratio.is_some()),
        "pass either --size or --aspect-ratio for Alibaba image, not both"
    );
    if let Some(raw) = size {
        let trimmed = raw.trim();
        if is_wan27_image(model) {
            let tier = trimmed.to_ascii_uppercase();
            if matches!(tier.as_str(), "1K" | "2K") || (model == "wan2.7-image-pro" && tier == "4K")
            {
                return Ok(Some(tier));
            }
        }
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Some("auto".into()));
        }
        if trimmed.eq_ignore_ascii_case("1k") {
            return Ok(Some("1024*1024".into()));
        }
        if trimmed.eq_ignore_ascii_case("2k") {
            return Ok(Some("2048*2048".into()));
        }
        let Some((width, height)) = trimmed.split_once(['x', 'X', '*']) else {
            bail!("Alibaba image size must be WIDTHxHEIGHT, WIDTH*HEIGHT, 1K, 2K, or auto");
        };
        let (Ok(w), Ok(h)) = (width.parse::<u32>(), height.parse::<u32>()) else {
            bail!("Alibaba image size dimensions must be positive integers");
        };
        ensure!(
            w > 0 && h > 0,
            "Alibaba image size dimensions must be positive integers"
        );
        return Ok(Some(format!("{w}*{h}")));
    }
    if let Some(ratio) = aspect_ratio {
        let mapped = match ratio.trim() {
            "1:1" => "1328*1328",
            "16:9" => "1664*928",
            "9:16" => "928*1664",
            "4:3" => "1472*1104",
            "3:4" => "1104*1472",
            "3:2" => "1584*1056",
            "2:3" => "1056*1584",
            "21:9" => "2016*864",
            other => bail!(
                "unsupported Alibaba image aspect ratio '{other}'; supported ratios: 1:1, 16:9, 9:16, 4:3, 3:4, 3:2, 2:3, 21:9"
            ),
        };
        return Ok(Some(mapped.into()));
    }
    Ok(None)
}

async fn send_multimodal_image_request(
    builder: RequestBuilder,
    payload: &Value,
) -> Result<Vec<String>> {
    let response = builder
        .json(payload)
        .send()
        .await
        .context("Alibaba image request failed")?;
    let status = response.status();
    let bytes = response
        .bytes()
        .await
        .context("cannot read Alibaba image response")?;
    if !status.is_success() {
        bail!(
            "Alibaba image request failed ({status}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    let parsed: MultimodalResponse =
        serde_json::from_slice(&bytes).context("invalid Alibaba image response")?;
    if let Some(code) = parsed.code.filter(|code| !code.is_empty()) {
        let message = parsed.message.unwrap_or_default();
        bail!("Alibaba image failed ({code}): {message}");
    }
    let urls: Vec<String> = parsed
        .output
        .into_iter()
        .flat_map(|out| out.choices)
        .flat_map(|choice| choice.message.content)
        .filter_map(|item| item.image)
        .filter(|url| !url.is_empty())
        .collect();
    ensure!(!urls.is_empty(), "Alibaba image returned no image");
    Ok(urls)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_server::{files, last_error, serve_one};
    use flashmind_types::ImageOutputFormat;
    use futures_util::StreamExt;

    #[tokio::test]
    async fn generates_qwen_images_and_converts_dimensions() {
        let reply = json!({
            "output": {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": [{"image": "data:image/png;base64,YQ=="}]
                    }
                }]
            },
            "request_id": "req-1"
        });
        let server = serve_one(200, "application/json", reply.to_string()).await;
        let url = format!(
            "{}/api/v1/services/aigc/multimodal-generation/generation",
            server.url
        );
        let client = reqwest::Client::new();
        let request = ImageGenRequest {
            model: "qwen-image-3.5".into(),
            prompt: "a quiet mountain lake".into(),
            size: Some("1536x1024".into()),
            aspect_ratio: None,
            quality: None,
            style: None,
            n: Some(1),
            input_references: vec!["https://example.com/ref.png".into()],
            output_format: None,
        };
        let events: Vec<_> = generate(
            client.post(&url).bearer_auth("example-key"),
            request,
            Map::new(),
        )
        .collect()
        .await;
        let sent = server.request().await;
        assert!(
            sent.headers
                .starts_with("post /api/v1/services/aigc/multimodal-generation/generation ")
        );
        assert!(sent.headers.contains("authorization: bearer example-key"));
        assert_eq!(sent.body["model"], "qwen-image-3.5");
        assert_eq!(
            sent.body["input"]["messages"][0]["content"],
            json!([
                {"image": "https://example.com/ref.png"},
                {"text": "a quiet mountain lake"}
            ])
        );
        assert_eq!(sent.body["parameters"]["size"], "1536*1024");
        assert_eq!(sent.body["parameters"]["n"], 1);
        assert_eq!(files(&events), [("image/png", b"a".as_slice())]);
    }

    #[tokio::test]
    async fn edits_wan_images_with_multiple_inputs_and_resolution_tier() {
        let reply = json!({
            "output": {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": [{"image": "data:image/webp;base64,Yg=="}]
                    }
                }]
            }
        });
        let server = serve_one(200, "application/json", reply.to_string()).await;
        let url = format!(
            "{}/api/v1/services/aigc/multimodal-generation/generation",
            server.url
        );
        let client = reqwest::Client::new();
        let request = ImageEditRequest {
            edit_boxes: Vec::new(),
            model: "wan2.7-image-pro".into(),
            prompt: "blend the lighting".into(),
            images: vec![
                "data:image/png;base64,YQ==".into(),
                "https://example.com/style.jpg".into(),
            ],
            resolution: Some("2k".into()),
            aspect_ratio: None,
            quality: None,
            mask: None,
            output_format: None,
            ..Default::default()
        };
        let events: Vec<_> = edit(client.post(&url), request, Map::new()).collect().await;
        let sent = server.request().await;
        assert_eq!(
            sent.body["input"]["messages"][0]["content"],
            json!([
                {"image": "data:image/png;base64,YQ=="},
                {"image": "https://example.com/style.jpg"},
                {"text": "blend the lighting"}
            ])
        );
        assert_eq!(sent.body["model"], "wan2.7-image-pro");
        assert_eq!(sent.body["parameters"]["size"], "2K");
        assert_eq!(files(&events), [("image/webp", b"b".as_slice())]);
    }

    #[tokio::test]
    async fn rejects_insecure_downloads_and_unsupported_image_options() {
        let insecure = json!({
            "output": {
                "choices": [{
                    "message": {"content": [{"image": "http://example.com/out.png"}]}
                }]
            }
        });
        let server = serve_one(200, "application/json", insecure.to_string()).await;
        let client = reqwest::Client::new();
        let request = ImageGenRequest {
            model: "qwen-image-2.0".into(),
            prompt: "chair".into(),
            size: None,
            aspect_ratio: None,
            quality: None,
            style: None,
            n: None,
            input_references: vec![],
            output_format: None,
        };
        let events: Vec<_> = generate(client.post(&server.url), request.clone(), Map::new())
            .collect()
            .await;
        let _ = server.request().await;
        assert!(last_error(&events).contains("must use HTTPS"));

        for invalid in [
            ImageGenRequest {
                style: Some("vivid".into()),
                ..request.clone()
            },
            ImageGenRequest {
                quality: Some("hd".into()),
                ..request.clone()
            },
            ImageGenRequest {
                output_format: Some(ImageOutputFormat::Png),
                ..request.clone()
            },
            ImageGenRequest {
                n: Some(7),
                ..request.clone()
            },
            ImageGenRequest {
                input_references: vec!["http://example.com/in.png".into()],
                ..request
            },
        ] {
            assert!(build_generation_payload(invalid, &Map::new()).is_err());
        }
    }
}
