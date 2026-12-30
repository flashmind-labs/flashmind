//! Known model capabilities, context windows, and media catalog entries for Alibaba DashScope.

use flashmind_types::llm::ImageModelCapabilities;
use flashmind_types::{ModelCapabilities, ModelCategory, ModelInfo, ModelPricing};

use crate::fal_media::media_model;

pub(crate) struct AlibabaModelDefaults {
    pub context_length: u32,
    pub capabilities: ModelCapabilities,
}

/// Fallback context windows and capability flags for DashScope commercial and Coding Plan models.
pub(crate) fn model_defaults(id: &str) -> Option<AlibabaModelDefaults> {
    let lower = id.to_ascii_lowercase();
    let slug = lower.rsplit('/').next().unwrap_or(&lower);

    if slug.starts_with("qwen3.6") || slug.starts_with("qwen3.5") {
        let multimodal = !slug.contains("coder");
        return Some(AlibabaModelDefaults {
            context_length: if slug.contains("plus") || slug.contains("max") {
                1_000_000
            } else {
                262_144
            },
            capabilities: ModelCapabilities {
                tool_calling: true,
                images: multimodal,
                documents: multimodal,
                video: multimodal,
                reasoning: true,
                ..Default::default()
            },
        });
    }
    if slug.starts_with("qwen3-coder") || slug.starts_with("qwen-coder") {
        return Some(AlibabaModelDefaults {
            context_length: 262_144,
            capabilities: ModelCapabilities {
                tool_calling: true,
                reasoning: slug.contains("plus") || slug.contains("32b"),
                ..Default::default()
            },
        });
    }
    if slug.starts_with("qwen3-max")
        || slug.starts_with("qwen-max")
        || slug.starts_with("qwen-plus")
        || slug.starts_with("qwen-flash")
        || slug.starts_with("qwen-turbo")
    {
        let context_length =
            if slug.contains("plus") || slug.contains("flash") || slug.contains("turbo") {
                1_000_000
            } else {
                262_144
            };
        return Some(AlibabaModelDefaults {
            context_length,
            capabilities: ModelCapabilities {
                tool_calling: true,
                reasoning: true,
                ..Default::default()
            },
        });
    }
    if slug.starts_with("qwen3-vl") || slug.starts_with("qwen-vl") || slug.starts_with("qvq") {
        return Some(AlibabaModelDefaults {
            context_length: 131_072,
            capabilities: ModelCapabilities {
                tool_calling: !slug.starts_with("qvq"),
                images: true,
                documents: true,
                video: true,
                reasoning: slug.starts_with("qvq")
                    || slug.contains("thinking")
                    || slug.starts_with("qwen3-vl"),
                ..Default::default()
            },
        });
    }
    if slug.starts_with("qwq") {
        return Some(AlibabaModelDefaults {
            context_length: 131_072,
            capabilities: ModelCapabilities {
                tool_calling: true,
                reasoning: true,
                ..Default::default()
            },
        });
    }
    // Partner models proxied by Alibaba Coding Plan.
    if slug.starts_with("glm-5") || slug.starts_with("glm-4.7") || slug.starts_with("kimi-k2.5") {
        return Some(AlibabaModelDefaults {
            context_length: 200_000,
            capabilities: ModelCapabilities {
                tool_calling: true,
                images: true,
                documents: true,
                reasoning: true,
                ..Default::default()
            },
        });
    }
    if slug.starts_with("minimax-m2") {
        return Some(AlibabaModelDefaults {
            context_length: 200_000,
            capabilities: ModelCapabilities {
                tool_calling: true,
                reasoning: true,
                ..Default::default()
            },
        });
    }
    None
}

/// Curated DashScope Qwen Image and Wan video models not listed by `/compatible-mode/v1/models`.
pub(crate) fn media_catalog_models() -> Vec<ModelInfo> {
    let mut models = Vec::new();
    for (id, name, generation, editing, max_edit_images) in [
        (
            "qwen-image-2.0-pro",
            "Qwen Image 2.0 Pro",
            true,
            true,
            Some(6),
        ),
        ("qwen-image-2.0", "Qwen Image 2.0", true, true, Some(6)),
        ("qwen-image-max", "Qwen Image Max", true, false, None),
        ("qwen-image-plus", "Qwen Image Plus", true, false, None),
        (
            "qwen-image-edit-max",
            "Qwen Image Edit Max",
            false,
            true,
            Some(3),
        ),
        (
            "qwen-image-edit-plus",
            "Qwen Image Edit Plus",
            false,
            true,
            Some(3),
        ),
    ] {
        let mut categories = Vec::new();
        if generation {
            categories.push(ModelCategory::ImageGeneration);
        }
        if editing {
            categories.push(ModelCategory::ImageEditing);
        }
        if generation && editing {
            categories.push(ModelCategory::StyleReference);
        }
        models.push(ModelInfo {
            id: id.into(),
            name: Some(name.into()),
            created_at: None,
            context_length: None,
            max_completion_tokens: None,
            capabilities: ModelCapabilities {
                image_generation: generation,
                ..Default::default()
            },
            categories,
            pricing: ModelPricing::default(),
            image: ImageModelCapabilities {
                editing,
                style_references: Some(generation && editing),
                max_edit_images,
                parameters: Default::default(),
            },
        });
    }

    for (id, name, categories) in [
        (
            "wan2.7-t2v",
            "Wan 2.7 Text-to-Video",
            vec![ModelCategory::VideoGeneration],
        ),
        (
            "wan2.7-i2v",
            "Wan 2.7 Image-to-Video",
            vec![ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
        ),
        (
            "wan2.7-r2v",
            "Wan 2.7 Reference-to-Video",
            vec![ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
        ),
        (
            "wan2.6-t2v",
            "Wan 2.6 Text-to-Video",
            vec![ModelCategory::VideoGeneration],
        ),
        (
            "wan2.6-i2v",
            "Wan 2.6 Image-to-Video",
            vec![ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
        ),
        (
            "wan2.6-i2v-flash",
            "Wan 2.6 Image-to-Video Flash",
            vec![ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
        ),
        (
            "wan2.6-r2v",
            "Wan 2.6 Reference-to-Video",
            vec![ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
        ),
        (
            "wan2.2-kf2v-flash",
            "Wan 2.2 First-Last-Frame Video Flash",
            vec![ModelCategory::VideoGeneration, ModelCategory::ImageToVideo],
        ),
    ] {
        models.push(media_model(id.into(), Some(name.into()), categories));
    }

    models
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_commercial_qwen_and_coding_plan_defaults() {
        let plus = model_defaults("qwen3.5-plus").unwrap();
        assert_eq!(plus.context_length, 1_000_000);
        assert!(
            plus.capabilities.tool_calling
                && plus.capabilities.images
                && plus.capabilities.reasoning
        );

        let coder = model_defaults("qwen3-coder-plus").unwrap();
        assert_eq!(coder.context_length, 262_144);
        assert!(coder.capabilities.tool_calling && !coder.capabilities.images);

        assert!(model_defaults("unknown-custom-model").is_none());
    }

    #[test]
    fn media_catalog_exposes_image_edit_and_video_categories() {
        let catalog = media_catalog_models();
        let qwen_img = catalog
            .iter()
            .find(|m| m.id == "qwen-image-2.0-pro")
            .unwrap();
        assert!(ModelCategory::ImageGeneration.matches(qwen_img));
        assert!(ModelCategory::ImageEditing.matches(qwen_img));
        assert!(ModelCategory::StyleReference.matches(qwen_img));

        let wan_i2v = catalog.iter().find(|m| m.id == "wan2.7-i2v").unwrap();
        assert!(ModelCategory::VideoGeneration.matches(wan_i2v));
        assert!(ModelCategory::ImageToVideo.matches(wan_i2v));
    }
}
