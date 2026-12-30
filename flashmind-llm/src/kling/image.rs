//! Kling Image 4.0 text-to-image and reference-based editing.

use anyhow::{Result, ensure};
use flashmind_types::{ImageEditRequest, ImageGenRequest, ModelCategory, ModelInfo};
use serde_json::{Map, Value, json};

use super::{PreparedRequest, encode_image_input, request_body};

const SLUG: &str = "kling-4.0";
const MAX_REFERENCES: u32 = 10;
const RESOLUTIONS: &[&str] = &["2k", "4k", "8k"];
const ASPECT_RATIOS: &[&str] = &[
    "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9", "auto",
];

pub(super) fn add_capabilities(model: &mut ModelInfo) {
    if model.id == SLUG {
        model
            .categories
            .extend([ModelCategory::ImageGeneration, ModelCategory::ImageEditing]);
        model.capabilities.image_generation = true;
        model.image.editing = true;
        model.image.style_references = Some(true);
        model.image.max_edit_images = Some(MAX_REFERENCES);
    }
}

pub(super) fn prepare(
    request: ImageGenRequest,
    extra: &Map<String, Value>,
) -> Result<PreparedRequest> {
    ensure!(
        request.model == SLUG,
        "Kling image generation and editing use {SLUG}"
    );
    ensure!(
        !request.prompt.trim().is_empty(),
        "Kling image prompt is required"
    );
    ensure!(
        request.input_references.len() <= MAX_REFERENCES as usize,
        "Kling supports up to {MAX_REFERENCES} reference images"
    );
    ensure!(
        request.quality.is_none() && request.style.is_none() && request.output_format.is_none(),
        "Kling does not support image quality, style or output format overrides"
    );

    let mut contents = vec![json!({"type": "prompt", "text": request.prompt})];
    for (index, image) in request.input_references.iter().enumerate() {
        contents.push(json!({
            "type": "refer_image",
            "url": encode_image_input(image)?,
            "id": format!("image_{}", index + 1),
        }));
    }

    let mut settings = Map::new();
    if let Some(size) = request.size {
        let size = size.to_ascii_lowercase();
        ensure!(
            RESOLUTIONS.contains(&size.as_str()),
            "Kling image resolution must be 2K, 4K or 8K"
        );
        settings.insert("resolution".into(), json!(size));
    }
    if let Some(ratio) = request.aspect_ratio {
        ensure!(
            ASPECT_RATIOS.contains(&ratio.as_str()),
            "unsupported Kling image aspect ratio '{ratio}'"
        );
        settings.insert("aspect_ratio".into(), json!(ratio));
    }
    if let Some(count) = request.n {
        ensure!(
            (1..=9).contains(&count),
            "Kling image count must be between 1 and 9"
        );
        settings.insert("result_type".into(), json!("single"));
        settings.insert("n".into(), json!(count));
    }

    Ok(PreparedRequest {
        route: "image-generation",
        slug: SLUG,
        body: request_body(
            Map::from_iter([("contents".into(), json!(contents))]),
            settings,
            extra,
        )?,
    })
}

pub(super) fn prepare_edit(
    request: ImageEditRequest,
    extra: &Map<String, Value>,
) -> Result<PreparedRequest> {
    ensure!(
        !request.images.is_empty(),
        "Kling image editing requires an input image"
    );
    ensure!(
        request.mask.is_none(),
        "Kling image editing does not support masks"
    );
    ensure!(
        !request.prompt.trim().is_empty(),
        "Kling image prompt is required"
    );
    prepare(
        ImageGenRequest {
            model: request.model,
            prompt: format!(
                "Edit @image_1 according to these instructions:\n{}",
                request.prompt
            ),
            size: request.resolution,
            aspect_ratio: request.aspect_ratio,
            quality: request.quality,
            style: None,
            n: None,
            input_references: request.images,
            output_format: request.output_format,
        },
        extra,
    )
}
