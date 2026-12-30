use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};

use flashmind_core::Agent;
use flashmind_llm::image_edit::{ImageEditBackend, ImageEditProvider};
use flashmind_llm::{
    AnthropicProvider, ElevenLabsProvider, MistralProvider, OllamaProvider, OpenAiCompatProfile,
    OpenAiProvider, OpenRouterProvider,
};
use flashmind_memory::session::SessionSummary;
use flashmind_types::{CompletionRequest, LlmProvider, Model, ModelPricing, Provider, StreamEvent};
use futures_util::StreamExt;

use crate::Cli;
use crate::config::Config;
use crate::shell_completion::COMPATIBLE_PROVIDERS;

pub fn resolve_model(cli: &Cli, config: &Config) -> Result<Model> {
    let raw = cli
        .model
        .as_deref()
        .or(config.model.as_deref())
        .unwrap_or("ollama:llama3.2");
    raw.parse()
        .with_context(|| format!("invalid model string: {raw}"))
}

/// An OpenRouter client for `key` that sends it only to the configured URL.
pub(crate) fn openrouter_provider(key: &str, config: &Config) -> OpenRouterProvider {
    let provider = OpenRouterProvider::new(key.to_owned());
    let url = config.endpoint_override.url.as_ref().or_else(|| {
        config
            .compatible_provider("openrouter")
            .and_then(|entry| entry.url.as_ref())
    });
    match url {
        Some(url) => provider.with_base_url(url.clone()),
        None => provider,
    }
}

pub fn build_provider(provider: &Provider, config: &Config) -> Result<Arc<dyn LlmProvider>> {
    let extra = &config.endpoint_override.extra_args;
    if !extra.is_empty()
        && !matches!(
            provider,
            Provider::OpenRouter | Provider::OpenAi | Provider::Custom(_)
        )
    {
        bail!("--extra-args is only supported for OpenRouter and OpenAI-compatible providers");
    }
    match provider {
        Provider::Ollama => {
            let p = OllamaProvider::new(config.ollama_url.clone(), None)?;
            Ok(Arc::new(p))
        }
        Provider::OpenRouter => {
            let key = config
                .api_key_for(provider)
                .context("providers.openrouter.api_key required for OpenRouter models")?;
            let mut provider = openrouter_provider(key, config);
            if !extra.is_empty() {
                provider = provider.with_extra_args(extra.clone());
            }
            if let Some(routing) = &config.openrouter.routing {
                provider = provider.with_provider_preferences(routing.clone());
            }
            provider =
                provider.with_model_quantizations(config.openrouter.model_quantizations.clone());
            provider = provider.with_model_routing(
                config
                    .settings
                    .iter()
                    .filter_map(|(model, settings)| {
                        settings
                            .routing
                            .clone()
                            .map(|routing| (model.clone(), routing))
                    })
                    .collect(),
            );
            if let Some(seconds) = config.openrouter.stream_start_timeout_secs {
                provider = provider.with_stream_start_timeout(Duration::from_secs(seconds.get()));
            }
            if let Some(seconds) = config.openrouter.stream_idle_timeout_secs {
                provider = provider.with_stream_idle_timeout(Duration::from_secs(seconds.get()));
            }
            Ok(Arc::new(provider))
        }
        Provider::Anthropic => {
            let key = config
                .api_key_for(provider)
                .context("providers.anthropic.api_key required for Anthropic models")?;
            Ok(Arc::new(AnthropicProvider::new(key.to_owned())))
        }
        Provider::OpenAi => {
            if config
                .providers
                .get("openai")
                .is_some_and(|provider| provider.chat_auth.is_some())
            {
                if !extra.is_empty()
                    || config.endpoint_override.url.is_some()
                    || config.endpoint_override.api_key.is_some()
                {
                    bail!("Endpoint overrides are not supported for ChatGPT plan chat");
                }
                #[cfg(not(feature = "openai-login"))]
                bail!("ChatGPT plan login requires the openai-login feature");
                #[cfg(feature = "openai-login")]
                return Ok(Arc::new(flashmind_llm::responses::ResponsesProvider::new(
                    Arc::new(crate::openai_login::PlanTokens),
                )));
            }
            let key = config
                .api_key_for(provider)
                .context("providers.openai.api_key required for OpenAI models")?;
            let base = config
                .endpoint_override
                .url
                .as_ref()
                .or_else(|| {
                    config
                        .providers
                        .get("openai")
                        .and_then(|entry| entry.url.as_ref())
                })
                .map(|url| url.as_str())
                .or(config.openai_base_url.as_deref())
                .unwrap_or("https://api.openai.com/v1");
            let mut builder = OpenAiProvider::builder(base)
                .profile(OpenAiCompatProfile::OpenAi)
                .api_key(key);
            if !extra.is_empty() {
                builder = builder.extra_args(extra.clone());
            }
            let p = builder.build()?;
            if extra.is_empty() && base.trim_end_matches('/') == "https://api.openai.com/v1" {
                return Ok(Arc::new(
                    flashmind_llm::responses::ResponsesProvider::with_api_key(
                        key.to_owned(),
                        Arc::new(p),
                    ),
                ));
            }
            Ok(Arc::new(p))
        }
        Provider::Mistral => {
            let key = config
                .api_key_for(provider)
                .context("providers.mistral.api_key required for Mistral models")?;
            Ok(Arc::new(MistralProvider::new(key.to_owned())))
        }
        Provider::Custom(name) if name == "elevenlabs" => {
            let key = config
                .api_key_for(provider)
                .context("set ELEVENLABS_API_KEY or providers.elevenlabs.api_key")?;
            let mut elevenlabs = ElevenLabsProvider::new(key.to_owned())?;
            if let Some(url) = config.endpoint_override.url.as_ref().or_else(|| {
                config
                    .compatible_provider(name)
                    .and_then(|entry| entry.url.as_ref())
            }) {
                elevenlabs = elevenlabs.with_base_url(url.clone());
            }
            if !extra.is_empty() {
                elevenlabs = elevenlabs.with_extra_args(extra.clone());
            }
            Ok(Arc::new(elevenlabs))
        }
        Provider::Custom(name) if name == "google" || name == "fal" => {
            let key = config
                .api_key_for(provider)
                .with_context(|| format!("API key required for {name}"))?;
            let backend = if name == "google" {
                ImageEditBackend::Google
            } else {
                ImageEditBackend::Fal
            };
            let base = config.endpoint_override.url.clone().or_else(|| {
                config
                    .compatible_provider(name)
                    .and_then(|entry| entry.url.clone())
            });
            Ok(Arc::new(ImageEditProvider::new(
                backend,
                key.to_owned(),
                base,
                extra.clone(),
            )?))
        }
        Provider::Custom(name) => {
            let default_endpoint = crate::config::OpenAiCompatConfig::default();
            let endpoint = match config.compatible_provider(name) {
                Some(endpoint) => endpoint,
                None if COMPATIBLE_PROVIDERS.iter().any(|(_, known)| known == name) => {
                    &default_endpoint
                }
                None => bail!("provider '{name}' is not configured; add [providers.{name}]"),
            };
            let default_profile = endpoint
                .profile
                .or_else(|| name.parse::<OpenAiCompatProfile>().ok())
                .or_else(|| (name == "kimi-code").then_some(OpenAiCompatProfile::Moonshot));
            let url = config
                .endpoint_override
                .url
                .as_ref()
                .or(endpoint.url.as_ref())
                .map(|url| url.as_str())
                .or_else(|| (name == "kimi-code").then_some("https://api.kimi.ai/coding/v1"))
                .or_else(|| default_profile.and_then(OpenAiCompatProfile::default_url))
                .with_context(|| {
                    format!("URL required for custom provider '{name}'; set providers.{name}.url")
                })?;
            let key = config.api_key_for(provider).with_context(|| match name
                .parse::<flashmind_types::ApiKey>(
            ) {
                Ok(env) => format!(
                    "API key required; set {} or providers.{name}.api_key",
                    env.env_var()
                ),
                Err(_) => format!("API key required; set providers.{name}.api_key"),
            })?;
            let mut builder = OpenAiProvider::builder(url)
                .name(name)
                .provider(provider.clone())
                .api_key(key);
            if !extra.is_empty() {
                builder = builder.extra_args(extra.clone());
            }
            if let Some(profile) = default_profile {
                builder = builder.profile(profile);
            }
            if let Some(enabled) = endpoint.cache_routing {
                builder = builder.cache_routing(enabled);
            }
            let provider = builder.build()?;
            Ok(Arc::new(provider))
        }
        other => bail!("unsupported provider: {other}"),
    }
}

pub async fn fetch_pricing(provider: &Arc<dyn LlmProvider>, model: &Model) -> ModelPricing {
    let name = model.capability_name();
    let providers = Arc::new([(model.provider.clone(), provider.clone())].into());
    let models = flashmind_tools::list_models::list_models(&providers, None, None, None)
        .await
        .unwrap_or_default();
    let mut pricing = models
        .iter()
        .find(|m| m.id == format!("{}:{name}", model.provider))
        .map(|m| m.pricing.clone())
        .or_else(|| {
            matches!(&model.provider, Provider::Custom(provider) if provider == "subq")
                .then(|| flashmind_llm::openai_compat::subq_pricing(name))
                .flatten()
        })
        .unwrap_or_default();
    if pricing.prompt.is_none() || pricing.completion.is_none() {
        pricing.reference = crate::reference_prices::lookup(model).await;
    }
    pricing
}

pub(crate) fn configured_providers(config: &Config) -> Vec<(&str, Provider)> {
    let mut providers = Vec::new();
    if config.ollama_url.is_some() || cfg!(target_os = "macos") || cfg!(target_os = "linux") {
        providers.push(("Ollama", Provider::Ollama));
    }
    if config.api_key_for(&Provider::OpenRouter).is_some() {
        providers.push(("OpenRouter", Provider::OpenRouter));
    }
    if config.api_key_for(&Provider::Anthropic).is_some() {
        providers.push(("Anthropic", Provider::Anthropic));
    }
    if config.api_key_for(&Provider::OpenAi).is_some()
        || config
            .providers
            .get("openai")
            .is_some_and(|entry| entry.chat_auth.is_some())
    {
        providers.push(("OpenAI", Provider::OpenAi));
    }
    if config.api_key_for(&Provider::Mistral).is_some() {
        providers.push(("Mistral", Provider::Mistral));
    }
    let elevenlabs = Provider::Custom("elevenlabs".into());
    if config.api_key_for(&elevenlabs).is_some()
        && config.compatible_provider("elevenlabs").is_none()
    {
        providers.push(("ElevenLabs", elevenlabs));
    }
    for (label, name) in COMPATIBLE_PROVIDERS {
        let provider = Provider::Custom(name.into());
        if config.api_key_for(&provider).is_some() && config.compatible_provider(name).is_none() {
            providers.push((label, provider));
        }
    }
    providers.extend(
        config
            .compatible_providers()
            .filter(|(name, _)| matches!(name.parse::<Provider>(), Ok(Provider::Custom(_))))
            .map(|(name, _)| (name.as_str(), Provider::Custom(name.clone()))),
    );
    providers
}

/// The active model with what the session needs to know about it.
pub(crate) struct ModelChoice {
    pub(crate) model: Model,
    pub(crate) pricing: ModelPricing,
    pub(crate) context_window: Option<u32>,
}

pub(crate) fn resume_model(
    cli: &crate::Cli,
    config: &Config,
    session: &SessionSummary,
) -> Result<Model> {
    if cli.model.is_some() {
        return resolve_model(cli, config);
    }
    match session.model.as_deref().map(str::parse).transpose()? {
        Some(model) => Ok(model),
        None => resolve_model(cli, config),
    }
}

/// Parse a `provider:name` model string, swap the agent's provider/model, and
/// return the new model with its pricing and context window. Shared by the
/// `/model` command and agent switching.
pub(crate) async fn apply_model(
    agent: &mut Agent,
    model_str: &str,
    config: &Config,
) -> Result<ModelChoice> {
    let model: Model = model_str
        .parse()
        .with_context(|| format!("invalid model format: {model_str}"))?;
    let provider = if model.provider == agent.provider().provider() {
        agent.provider_arc().clone()
    } else {
        build_provider(&model.provider, config)?
    };
    let pricing = fetch_pricing(&provider, &model).await;
    let context_window = agent.switch_model(provider, model.clone()).await;
    crate::autocompact::apply_settings(agent, config);

    Ok(ModelChoice {
        model,
        pricing,
        context_window,
    })
}

/// Run a one-off completion and return its text with surrounding whitespace
/// and quotes removed. Stream errors are skipped.
pub(crate) async fn complete_text(
    provider: &Arc<dyn LlmProvider>,
    request: CompletionRequest,
) -> String {
    let stream = provider.complete(request);
    tokio::pin!(stream);

    let mut text = String::new();
    while let Some(event) = stream.next().await {
        if let Ok(StreamEvent::ContentDelta(delta)) = event {
            text.push_str(&delta);
        }
    }

    text.trim().trim_matches('"').trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use clap::builder::TypedValueParser;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    const CONFIG: &str = r#"
        model = "first:example-model"
        [openrouter.openai_compat.first]
        url = "https://first.example/v1"
        api_key = "first-key"
        [openrouter.openai_compat.second]
        url = "https://second.example/v1"
        api_key = "second-key"
    "#;

    #[test]
    fn chatgpt_auth_does_not_fall_back_to_api_key() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let config: Config = toml::from_str(
            "[providers.openai]\napi_key = 'example-key'\n[providers.openai.chat_auth]\n",
        )
        .unwrap();
        #[cfg(feature = "openai-login")]
        {
            let provider = build_provider(&Provider::OpenAi, &config).unwrap();
            assert_eq!(provider.name(), "openai");
        }
        #[cfg(not(feature = "openai-login"))]
        assert!(matches!(
            build_provider(&Provider::OpenAi, &config),
            Err(error) if error.to_string().contains("openai-login feature")
        ));
        assert_eq!(config.api_key_for(&Provider::OpenAi), Some("example-key"));
    }

    #[test]
    fn elevenlabs_uses_its_own_provider_and_configured_key() {
        let config: Config =
            toml::from_str("[providers.elevenlabs]\napi_key = \"example-key\"\n").unwrap();
        let provider: Provider = "elevenlabs".parse().unwrap();
        assert_eq!(
            build_provider(&provider, &config).unwrap().provider(),
            provider
        );
        assert!(build_provider(&provider, &Config::default()).is_err());
    }

    #[test]
    fn known_providers_need_only_an_api_key() {
        for name in [
            "venice",
            "groq",
            "together",
            "fireworks",
            "deepseek",
            "openai",
            "openrouter",
            "anthropic",
            "mistral",
            "moonshot",
            "zai",
            "boundless",
            "subq",
        ] {
            let config: Config =
                toml::from_str(&format!("[providers.{name}]\napi_key = \"example-key\"\n"))
                    .unwrap();
            let provider: Provider = name.parse().unwrap();
            assert!(build_provider(&provider, &config).is_ok(), "{name}");
        }
        let config: Config =
            toml::from_str("[providers.custom]\napi_key = \"example-key\"\n").unwrap();
        assert!(build_provider(&Provider::Custom("custom".into()), &config).is_err());
        assert!(toml::from_str::<Config>("[providers.custom]\nprofile = \"unknown\"\n").is_err());
    }

    #[test]
    fn compatible_providers_work_with_only_an_environment_key() {
        for name in [
            "venice",
            "groq",
            "together",
            "fireworks",
            "deepseek",
            "subq",
        ] {
            let provider: Provider = name.parse().unwrap();
            let mut config = Config::default();
            assert!(build_provider(&provider, &config).is_err(), "{name}");
            config
                .env_keys
                .insert(name.into(), crate::ApiKey("example-key".into()));
            assert_eq!(
                build_provider(&provider, &config).unwrap().provider(),
                provider,
                "{name}"
            );
            assert!(
                configured_providers(&config)
                    .iter()
                    .any(|(_, configured)| *configured == provider),
                "{name}"
            );
        }
    }

    #[test]
    fn the_model_picker_lists_known_providers_first_then_the_sections_of_the_file() {
        let labels = |config: &Config| -> Vec<String> {
            configured_providers(config)
                .iter()
                .map(|(label, _)| (*label).to_owned())
                .filter(|label| label != "Ollama")
                .collect()
        };
        let mut config = Config::default();
        for name in crate::shell_completion::providers()
            .possible_values()
            .unwrap()
        {
            let name = name.get_name().to_owned();
            config
                .env_keys
                .insert(name, crate::ApiKey("example-key".into()));
        }
        assert_eq!(
            labels(&config),
            [
                "OpenRouter",
                "Anthropic",
                "OpenAI",
                "Mistral",
                "ElevenLabs",
                "Moonshot",
                "Kimi Code",
                "Z.ai",
                "Boundless",
                "SubQ",
                "Venice",
                "Groq",
                "Together",
                "Fireworks",
                "DeepSeek",
            ]
        );

        // Old spellings: a top-level key is no section, `openai_compat` is one.
        let config: Config = toml::from_str(
            r#"
            moonshot_api_key = "a"
            zai_api_key = "b"
            google_api_key = "c"
            [openrouter.openai_compat.first]
            [openrouter.openai_compat.zai]
            [providers.venice]
            "#,
        )
        .unwrap();
        assert_eq!(labels(&config), ["Moonshot", "venice", "first", "zai"]);
    }

    #[test]
    fn key_only_providers_work_without_provider_sections() {
        let config: Config =
            toml::from_str(
                "moonshot_api_key = 'example-key'\nzai_api_key = 'example-key'\nboundless_api_key = 'example-key'\nsubq_api_key = 'example-key'\n",
            )
            .unwrap();
        for name in ["moonshot", "zai", "boundless", "subq"] {
            let provider: Provider = name.parse().unwrap();
            assert_eq!(
                build_provider(&provider, &config).unwrap().provider(),
                provider
            );
        }
    }

    #[test]
    fn kimi_code_uses_a_separate_subscription_key() {
        let config: Config = toml::from_str(
            "moonshot_api_key = 'api-key'\nkimi_code_api_key = 'subscription-key'\n",
        )
        .unwrap();
        let provider = Provider::Custom("kimi-code".into());
        assert_eq!(config.api_key_for(&provider), Some("subscription-key"));
        assert_eq!(
            build_provider(&provider, &config).unwrap().provider(),
            provider
        );
        let api_only: Config = toml::from_str("moonshot_api_key = 'api-key'\n").unwrap();
        assert!(build_provider(&provider, &api_only).is_err());
    }

    #[test]
    fn named_providers_round_trip_and_keep_their_identity() {
        let config: Config = toml::from_str(CONFIG).unwrap();
        let config: Config = toml::from_str(&toml::to_string(&config).unwrap()).unwrap();
        for name in ["first", "second"] {
            let raw = format!("{name}:example-model");
            let cli = Cli::try_parse_from(["flsh", "--model", &raw]).unwrap();
            let model = resolve_model(&cli, &config).unwrap();
            let provider = build_provider(&model.provider, &config).unwrap();
            assert_eq!(provider.name(), name);
            assert_eq!(provider.provider(), model.provider);
            assert_eq!(model.name(), "example-model");
        }
        let cli = Cli::try_parse_from(["flsh"]).unwrap();
        assert_eq!(
            resolve_model(&cli, &config).unwrap().to_string(),
            "first:example-model"
        );
        let error = build_provider(&Provider::Custom("missing".into()), &config)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("[providers.missing]"));
    }

    #[tokio::test]
    async fn named_providers_use_their_own_endpoint_and_key_with_cli_overrides() {
        for name in ["first", "second"] {
            for override_flags in [false, true] {
                let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let url = format!("http://{}/v1", listener.local_addr().unwrap());
                let mut config: Config = toml::from_str(CONFIG).unwrap();
                let model = format!("{name}:example-model");
                let mut args = vec!["flsh", "--model", &model];
                if override_flags {
                    args.extend(["--base-url", &url, "--key", "override-key"]);
                } else {
                    config.openrouter.openai_compat.get_mut(name).unwrap().url =
                        Some(url.parse().unwrap());
                }
                let cli = Cli::try_parse_from(args).unwrap();
                let config = cli.apply_provider_overrides(config);
                let provider =
                    build_provider(&resolve_model(&cli, &config).unwrap().provider, &config)
                        .unwrap();
                let serve = async {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    let mut request = Vec::new();
                    while !request.ends_with(b"\r\n\r\n") {
                        request.push(stream.read_u8().await.unwrap());
                        assert!(request.len() < 8192);
                    }
                    let request = String::from_utf8(request).unwrap();
                    assert!(request.starts_with("GET /v1/models HTTP/1.1\r\n"));
                    let key = if override_flags {
                        "override-key".into()
                    } else {
                        format!("{name}-key")
                    };
                    assert!(
                        request
                            .to_ascii_lowercase()
                            .contains(&format!("authorization: bearer {key}\r\n"))
                    );
                    let body = r#"{"data":[{"id":"example-model"}]}"#;
                    stream.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
                };
                let (models, ()) = tokio::time::timeout(Duration::from_secs(5), async {
                    tokio::join!(provider.list_models(), serve)
                })
                .await
                .expect("The local endpoint should receive the request.");
                assert_eq!(models.unwrap()[0].id, "example-model");
            }
        }
    }

    /// Without a network, a request must not look like one the model refused.
    #[tokio::test(start_paused = true)]
    async fn an_unreachable_provider_leaves_attachments_in_the_conversation() {
        use flashmind_core::{AgentRun, CancellationToken, Conversation};
        use flashmind_types::{AgentInput, ContentPart};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        let provider = flashmind_llm::OpenAiProvider::builder(url).build().unwrap();
        let mut agent = Agent::builder(Arc::new(provider)).build_sync();
        let mut conversation = Conversation::new();
        let input = AgentInput::User {
            content: "What is this?".into(),
            context: None,
            parts: Some(vec![ContentPart::Image {
                media_type: "image/png".into(),
                data: "cG5n".into(),
            }]),
        };
        let mut run = AgentRun::new(&mut conversation, input, None);
        let cancel = CancellationToken::new();
        loop {
            let mut step = run.advance(&mut agent, &mut conversation, &cancel);
            while step.next().await.is_some() {}
            if step.take_result().unwrap().is_err() {
                break;
            }
        }
        let sent = serde_json::to_string(&conversation.to_messages()).unwrap();
        assert!(sent.contains("cG5n"), "{sent}");
    }
}
