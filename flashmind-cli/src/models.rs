use std::sync::Arc;

use anyhow::Result;
use flashmind_llm::openrouter::{ModelEndpoint, fetch_model_endpoints};
use flashmind_tools::{ToolBuilder, list_models::list_models};
use flashmind_types::{ApiKey, ModelCategory, ModelInfo, Provider, ProviderRegistry};

use crate::config::Config;
use crate::provider::{build_provider, configured_providers};

/// What a listed model's output has to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum Output {
    /// Text only: no images, video, audio or 3D.
    Text,
}

impl Output {
    fn matches(self, model: &ModelInfo) -> bool {
        match self {
            Self::Text => !MEDIA_OUTPUT.iter().any(|media| media.matches(model)),
        }
    }
}

/// The categories whose models make more than text.
const MEDIA_OUTPUT: [ModelCategory; 6] = [
    ModelCategory::ImageGeneration,
    ModelCategory::ImageEditing,
    ModelCategory::ImageToVideo,
    ModelCategory::VideoGeneration,
    ModelCategory::Tts,
    ModelCategory::ThreeD,
];

pub(crate) async fn run(
    filter: Option<&Provider>,
    feature: Option<ModelCategory>,
    output: Option<Output>,
    config: &Config,
) -> Result<()> {
    let registry = catalogs(filter, config)?;
    let mut models = list_models(&registry, feature, filter, None).await?;
    if let Some(output) = output {
        models.retain(|model| output.matches(model));
    }
    // Newest first, as the interactive model picker orders them.
    models.sort_by(|a, b| {
        b.created_at
            .cmp(&a.created_at)
            .then_with(|| a.id.cmp(&b.id))
    });
    for model in models {
        println!("{}", model.id);
    }
    Ok(())
}

pub(crate) async fn run_providers(model: &str, json: bool, config: &Config) -> Result<()> {
    let endpoints = match config.api_key_for(&Provider::OpenRouter) {
        Some(key) => {
            crate::provider::openrouter_provider(key, config)
                .model_endpoints(model)
                .await?
        }
        None => fetch_model_endpoints(model).await?,
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&endpoints)?);
        return Ok(());
    }
    for line in format_endpoints(&endpoints) {
        println!("{line}");
    }
    Ok(())
}

fn format_endpoints(endpoints: &[ModelEndpoint]) -> Vec<String> {
    if endpoints.is_empty() {
        return Vec::new();
    }
    let tag_w = endpoints
        .iter()
        .map(|e| e.tag.len())
        .max()
        .unwrap_or(0)
        .max(3);
    let prov_w = endpoints
        .iter()
        .map(|e| e.provider_name.len())
        .max()
        .unwrap_or(0)
        .max(8);
    let quant_w = endpoints
        .iter()
        .map(|e| e.quantization.as_deref().unwrap_or("-").len())
        .max()
        .unwrap_or(0)
        .max(5);
    let mut lines = Vec::with_capacity(endpoints.len() + 1);
    lines.push(format!(
        "{:<tag_w$}  {:<prov_w$}  {:<quant_w$}  IN/OUT ($/M)",
        "TAG", "PROVIDER", "QUANT"
    ));
    for e in endpoints {
        let quant = e.quantization.as_deref().unwrap_or("-");
        let price =
            format_in_out_price(e.pricing.prompt.as_deref(), e.pricing.completion.as_deref());
        lines.push(format!(
            "{:<tag_w$}  {:<prov_w$}  {:<quant_w$}  {price}",
            e.tag, e.provider_name, quant
        ));
    }
    lines
}

fn format_in_out_price(prompt: Option<&str>, completion: Option<&str>) -> String {
    match (per_million(prompt), per_million(completion)) {
        (Some(p), Some(c)) => format!("${p} / ${c}"),
        _ => "-".to_owned(),
    }
}

fn per_million(per_token: Option<&str>) -> Option<String> {
    let raw: f64 = per_token?.parse().ok()?;
    let per_m = raw * 1_000_000.0;
    let formatted = format!("{per_m:.4}");
    Some(
        formatted
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned(),
    )
}

fn catalogs(filter: Option<&Provider>, config: &Config) -> Result<ProviderRegistry> {
    let providers: Vec<_> = match filter {
        Some(provider) => vec![provider.clone()],
        None => configured_providers(config)
            .into_iter()
            .map(|(_, provider)| provider)
            .collect(),
    };
    let mut registry = ToolBuilder::new()
        .media(
            |kind| match kind {
                ApiKey::Meshy | ApiKey::Tripo => config
                    .api_key_for(&Provider::Custom(kind.to_string()))
                    .map(str::to_owned),
                _ => None,
            },
            Default::default(),
        )
        .providers()
        .as_ref()
        .clone();
    let media = ["runway", "kling", "bfl"]
        .into_iter()
        .map(|name| Provider::Custom(name.into()))
        .filter(|provider| filter.is_none() && config.api_key_for(provider).is_some());
    for provider in providers.into_iter().chain(media) {
        if registry.contains_key(&provider) {
            continue;
        }
        match build_provider(&provider, config) {
            Ok(llm) => {
                registry.insert(provider, llm);
            }
            Err(error) if filter.is_none() => eprintln!("{provider}: {error:#}"),
            Err(error) => return Err(error),
        }
    }
    Ok(Arc::new(registry))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn cli_catalog_uses_configured_three_d_keys() {
        let config: Config = crate::config::parse_config(
            "meshy_api_key = 'example-meshy-key'\ntripo_api_key = 'example-tripo-key'\n",
        )
        .unwrap();
        for provider in ["meshy", "tripo"] {
            let provider: Provider = provider.parse().unwrap();
            let registry = catalogs(Some(&provider), &config).unwrap();
            let models = list_models(
                &registry,
                Some(ModelCategory::ThreeD),
                Some(&provider),
                None,
            )
            .await
            .unwrap();
            assert_eq!(models.len(), 4);
            assert!(
                models
                    .iter()
                    .all(|model| model.id.starts_with(&format!("{provider}:")))
            );
        }
    }

    #[tokio::test]
    async fn cli_catalog_lists_bfl_generation_and_editing_models() {
        let config: Config =
            crate::config::parse_config("bfl_api_key = 'example-bfl-key'\n").unwrap();
        let bfl: Provider = "bfl".parse().unwrap();
        let registry = catalogs(None, &config).unwrap();
        for (category, expected_id) in [
            (ModelCategory::ImageGeneration, "bfl:flux-2-pro"),
            (ModelCategory::ImageEditing, "bfl:flux-3.1-image"),
            (ModelCategory::ImageEditing, "bfl:flux-pro-1.0-fill"),
        ] {
            let models = list_models(&registry, Some(category), Some(&bfl), None)
                .await
                .unwrap();
            assert!(
                models.iter().any(|model| model.id == expected_id),
                "missing {expected_id} in {category}"
            );
            assert!(models.iter().all(|model| !Output::Text.matches(model)));
        }
    }

    #[tokio::test]
    async fn upstream_providers_come_from_the_configured_openrouter_url() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let config: Config = toml::from_str(&format!(
            "[providers.openrouter]\napi_key = 'example-key'\nurl = 'http://{}/v1'\n",
            listener.local_addr().unwrap()
        ))
        .unwrap();
        let server = async {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = vec![0; 4096];
            let read = socket.read(&mut request).await.unwrap();
            let body = r#"{"data":{"endpoints":[]}}"#;
            let answer = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(answer.as_bytes()).await.unwrap();
            String::from_utf8_lossy(&request[..read]).to_lowercase()
        };
        let (result, request) = tokio::join!(
            run_providers("openrouter:example/model", true, &config),
            server
        );
        result.unwrap();
        assert!(
            request.starts_with("get /v1/models/example/model"),
            "{request}"
        );
        assert!(request.contains("bearer example-key"), "{request}");
    }

    #[test]
    fn text_output_drops_models_that_make_media() {
        let model = |capabilities| ModelInfo {
            video: Default::default(),
            id: "example".into(),
            name: None,
            created_at: None,
            context_length: None,
            max_completion_tokens: None,
            capabilities,
            categories: vec![],
            pricing: Default::default(),
            image: Default::default(),
        };
        assert!(Output::Text.matches(&model(Default::default())));
        let images = flashmind_types::ModelCapabilities {
            image_generation: true,
            ..Default::default()
        };
        assert!(!Output::Text.matches(&model(images)));
    }

    #[test]
    fn format_endpoints_prints_aligned_tags_and_per_million_prices() {
        let lines = format_endpoints(&[ModelEndpoint {
            tag: "google-vertex/global".into(),
            provider_name: "Google".into(),
            quantization: Some("unknown".into()),
            pricing: flashmind_llm::openrouter::ModelEndpointPricing {
                prompt: Some("0.000004".into()),
                completion: Some("0.00002".into()),
                ..Default::default()
            },
            ..Default::default()
        }]);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("TAG") && lines[0].contains("IN/OUT ($/M)"));
        assert!(lines[1].contains("google-vertex/global"));
        assert!(lines[1].contains("$4 / $20"));
    }

    #[tokio::test]
    async fn cli_catalog_lists_kling_video_models_and_hides_them_from_text_output() {
        let kling: Provider = "kling".parse().unwrap();
        assert!(catalogs(Some(&kling), &Config::default()).is_err());

        let config: Config =
            crate::config::parse_config("kling_api_key = 'example-kling-key'\n").unwrap();
        for filter in [None, Some(&kling)] {
            let registry = catalogs(filter, &config).unwrap();
            let models = list_models(
                &registry,
                Some(ModelCategory::VideoGeneration),
                Some(&kling),
                None,
            )
            .await
            .unwrap();
            assert!(models.iter().any(|m| m.id == "kling:kling-4.0"));
            assert!(models.iter().any(|m| m.id == "kling:kling-3.0-omni"));
            assert!(models.iter().all(|m| !Output::Text.matches(m)));
        }
    }
}
