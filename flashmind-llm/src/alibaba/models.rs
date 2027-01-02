//! Known model capabilities, context windows, and media catalog entries for Alibaba DashScope.

use flashmind_types::llm::ImageModelCapabilities;
use flashmind_types::{ModelCapabilities, ModelCategory, ModelInfo, ModelPricing};
use reqwest::RequestBuilder;
use serde::Deserialize;
use url::Url;

use crate::fal_media::media_model;
use crate::http::send_with_retry;
use crate::openai_compat::models::CatalogModel;

pub(crate) struct AlibabaModelDefaults {
    pub context_length: u32,
    pub capabilities: ModelCapabilities,
}

/// Fallback context windows and capability flags for DashScope commercial and Coding Plan models.
pub(crate) fn model_defaults(id: &str) -> Option<AlibabaModelDefaults> {
    let (context_length, images, video, reasoning) = match id {
        "qwen3.5-plus" | "qwen3.5-flash" | "qwen3.6-plus" | "qwen3.6-flash" | "qwen3.7-plus"
        | "qwen3.7-flash" => (1_000_000, true, true, true),
        "qwen-plus" | "qwen-flash" | "qwen3-coder-flash" => (1_000_000, false, false, true),
        "qwen-max" => (32_768, false, false, false),
        "qwen3-coder-plus" => (1_000_000, false, false, false),
        "qwen3-coder-next" => (262_144, false, false, false),
        _ => return None,
    };
    Some(AlibabaModelDefaults {
        context_length,
        capabilities: ModelCapabilities {
            tool_calling: true,
            images,
            video,
            reasoning,
            ..Default::default()
        },
    })
}

pub(crate) fn workspace_catalog_url(url: &Url) -> Option<Url> {
    let host = url.host_str()?;
    if url.scheme() != "https" || !host.ends_with(".maas.aliyuncs.com") {
        return None;
    }
    let mut base = url.clone();
    base.set_path(url.path().strip_suffix("/models")?);
    Some(super::dashscope_api_url(&base, "models"))
}

pub(crate) async fn fetch_workspace_models(
    url: Url,
    request: impl Fn(Url) -> RequestBuilder,
) -> Option<Vec<ModelInfo>> {
    let mut entries = Vec::new();
    for page_number in 1..=10 {
        let mut page_url = url.clone();
        page_url
            .query_pairs_mut()
            .append_pair("page_no", &page_number.to_string())
            .append_pair("page_size", "100");
        let response = send_with_retry(|| request(page_url.clone())).await.ok()?;
        let page = response
            .error_for_status()
            .ok()?
            .json::<WorkspaceResponse>()
            .await
            .ok()?;
        let page = page.success.then_some(page.output)??;
        if page.models.is_empty() && entries.len() < page.total {
            return None;
        }
        entries.extend(page.models);
        if entries.len() >= page.total {
            let media = media_catalog_models();
            return Some(
                entries
                    .into_iter()
                    .filter_map(|entry| entry.into_info(&media))
                    .collect(),
            );
        }
    }
    None
}

#[derive(Deserialize)]
struct WorkspaceResponse {
    success: bool,
    output: Option<WorkspacePage>,
}

#[derive(Deserialize)]
struct WorkspacePage {
    total: usize,
    models: Vec<WorkspaceModel>,
}

#[derive(Deserialize)]
struct WorkspaceModel {
    model: String,
    name: Option<String>,
    features: Option<Vec<String>>,
    inference_metadata: Option<Modalities>,
    model_info: Option<TokenLimits>,
}

#[derive(Deserialize)]
struct Modalities {
    request_modality: Vec<String>,
    response_modality: Vec<String>,
}

#[derive(Default, Deserialize)]
struct TokenLimits {
    context_window: Option<u32>,
    max_output_tokens: Option<u32>,
    max_reasoning_tokens: Option<u32>,
}

impl WorkspaceModel {
    fn into_info(self, media: &[ModelInfo]) -> Option<ModelInfo> {
        let limits = self.model_info.unwrap_or_default();
        if let Some(known) = media.iter().find(|entry| entry.id == self.model) {
            let mut info = known.clone();
            info.name = self.name.or(info.name);
            info.context_length = limits.context_window;
            info.max_completion_tokens = limits.max_output_tokens;
            return Some(info);
        }
        let modalities = self.inference_metadata?;
        if !modalities
            .response_modality
            .iter()
            .any(|kind| kind == "Text")
        {
            return None;
        }
        let capabilities = ModelCapabilities {
            tool_calling: self
                .features
                .iter()
                .flatten()
                .any(|feature| feature == "function-calling"),
            images: modalities
                .request_modality
                .iter()
                .any(|kind| kind == "Image"),
            video: modalities
                .request_modality
                .iter()
                .any(|kind| kind == "Video"),
            audio: modalities
                .request_modality
                .iter()
                .any(|kind| kind == "Audio"),
            reasoning: limits.max_reasoning_tokens.is_some_and(|tokens| tokens > 0),
            ..Default::default()
        };
        Some(ModelInfo {
            video: Default::default(),
            id: self.model,
            name: self.name,
            created_at: None,
            context_length: limits.context_window,
            max_completion_tokens: limits.max_output_tokens,
            categories: capabilities.categories(),
            capabilities,
            pricing: ModelPricing::default(),
            image: ImageModelCapabilities::default(),
        })
    }
}

pub(crate) fn add_compatible_media(models: &mut Vec<CatalogModel>) {
    for mut info in media_catalog_models() {
        if let Some(existing) = models.iter_mut().find(|entry| entry.info.id == info.id) {
            info.name = existing.info.name.take().or(info.name);
            info.created_at = existing.info.created_at;
            info.context_length = existing.info.context_length;
            info.max_completion_tokens = existing.info.max_completion_tokens;
            existing.info = info;
        } else {
            models.push(CatalogModel {
                info,
                reasoning_efforts: Vec::new(),
            });
        }
    }
}

/// Published DashScope media models supported by the native request handlers.
fn media_catalog_models() -> Vec<ModelInfo> {
    let mut models = Vec::new();
    for (id, name, generation, editing, max_edit_images) in [
        ("qwen-image-3.5", "Qwen Image 3.5", true, true, Some(10)),
        (
            "qwen-image-3.0-pro",
            "Qwen Image 3.0 Pro",
            true,
            true,
            Some(3),
        ),
        ("qwen-image-3.0", "Qwen Image 3.0", true, true, Some(3)),
        (
            "qwen-image-2.1-pro",
            "Qwen Image 2.1 Pro",
            true,
            true,
            Some(10),
        ),
        (
            "qwen-image-2.1-turbo",
            "Qwen Image 2.1 Turbo",
            true,
            true,
            Some(10),
        ),
        ("wan2.7-image-pro", "Wan 2.7 Image Pro", true, true, Some(9)),
        ("wan2.7-image", "Wan 2.7 Image", true, true, Some(9)),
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
            video: Default::default(),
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

    let mut speech = media_model(
        super::speech::MODEL.into(),
        Some("Qwen3 TTS Flash".into()),
        vec![ModelCategory::Tts],
    );
    speech.capabilities.audio_output = true;
    models.push(speech);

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
        assert_eq!(coder.context_length, 1_000_000);
        assert!(coder.capabilities.tool_calling && !coder.capabilities.images);
        assert!(!coder.capabilities.reasoning);
        assert!(model_defaults("qwen3-coder-32b").is_none());
        assert!(model_defaults("qwen3-coder-plus-custom").is_none());
        assert!(model_defaults("qwen-plus-character").is_none());

        assert!(model_defaults("unknown-custom-model").is_none());
    }

    #[tokio::test]
    async fn workspace_catalog_uses_documented_metadata_across_pages() {
        use crate::test_server::serve;
        use serde_json::json;

        let workspace = Url::parse(
            "https://ws-example.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1/models",
        )
        .unwrap();
        assert_eq!(
            workspace_catalog_url(&workspace).unwrap().path(),
            "/api/v1/models"
        );
        let page = |model| {
            (
                200,
                "application/json",
                json!({
                    "success": true,
                    "output": {"total": 2, "models": [model]}
                })
                .to_string(),
            )
        };
        let server = serve(vec![
            page(json!({
                "model": "qwen3.5-plus",
                "features": [],
                "inference_metadata": {"request_modality": ["Text"], "response_modality": ["Text"]},
                "model_info": {"context_window": 24_000, "max_output_tokens": 2_000}
            })),
            page(json!({
                "model": "new-model",
                "features": ["function-calling"],
                "inference_metadata": {
                    "request_modality": ["Text", "Image", "Video"],
                    "response_modality": ["Text"]
                },
                "model_info": {"max_reasoning_tokens": 4_000}
            })),
        ])
        .await;
        let url = Url::parse(&format!("{}/api/v1/models", server.url)).unwrap();
        let client = reqwest::Client::new();
        let models = fetch_workspace_models(url, |url| client.get(url).bearer_auth("example-key"))
            .await
            .unwrap();
        let requests = server.requests().await;
        assert!(
            requests[0]
                .headers
                .starts_with("get /api/v1/models?page_no=1&page_size=100 ")
        );
        assert!(
            requests[1]
                .headers
                .starts_with("get /api/v1/models?page_no=2&page_size=100 ")
        );
        assert!(
            requests[0]
                .headers
                .contains("authorization: bearer example-key")
        );
        assert_eq!(models[0].context_length, Some(24_000));
        assert_eq!(models[0].max_completion_tokens, Some(2_000));
        assert!(!models[0].capabilities.reasoning && !models[0].capabilities.images);
        let caps = models[1].capabilities;
        assert!(caps.reasoning && caps.images && caps.video && caps.tool_calling);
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
