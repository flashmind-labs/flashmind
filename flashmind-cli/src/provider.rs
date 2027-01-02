pub(crate) mod minimax;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};

use flashmind_core::Agent;
use flashmind_llm::image_edit::{ImageEditBackend, ImageEditProvider};
use flashmind_llm::{
    AnthropicProvider, BflProvider, CopilotProvider, ElevenLabsProvider, MistralProvider,
    OllamaProvider, OpenAiCompatProfile, OpenAiProvider, OpenRouterProvider, RunwayProvider,
    XaiProvider,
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

/// Build an `XaiProvider` using either subscription auth (`https://cli-chat-proxy.grok.com/v1`)
/// or an xAI API key (`https://api.x.ai/v1`), never silently falling back between them.
pub(crate) fn xai_provider(config: &Config) -> Result<XaiProvider> {
    let extra = &config.endpoint_override.extra_args;
    let url = config.endpoint_override.url.as_ref().or_else(|| {
        config
            .compatible_provider("xai")
            .and_then(|entry| entry.url.as_ref())
    });
    if config.has_xai_subscription() {
        if config.endpoint_override.api_key.is_some() {
            bail!(
                "--api-key cannot be combined with xAI subscription auth; \
                 unset XAI_SUBSCRIPTION_TOKEN and [providers.xai.chat_auth] to use an API key"
            );
        }
        let tokens = crate::xai_login::subscription_token_source(config)?;
        let mut xai = XaiProvider::with_subscription(tokens);
        if let Some(url) = url {
            xai = xai.with_base_url(url.clone())?;
        }
        if !extra.is_empty() {
            xai = xai.with_extra_args(extra.clone());
        }
        return Ok(xai);
    }

    let key = config
        .api_key_for(&Provider::Custom("xai".into()))
        .context("API key required; set XAI_API_KEY or providers.xai.api_key")?;
    let mut xai = XaiProvider::new(key.to_owned());
    if let Some(url) = url {
        xai = xai.with_base_url(url.clone())?;
    }
    if !extra.is_empty() {
        xai = xai.with_extra_args(extra.clone());
    }
    Ok(xai)
}

pub(crate) fn is_interactive_only_provider(provider: &Provider, config: &Config) -> bool {
    let Provider::Custom(name) = provider else {
        return false;
    };
    if name == "alibaba-coding" {
        return true;
    }
    let endpoint = config.compatible_provider(name);
    if endpoint
        .and_then(|entry| entry.profile)
        .is_some_and(|profile| profile == OpenAiCompatProfile::AlibabaCoding)
    {
        return true;
    }
    config
        .endpoint_override
        .url
        .as_ref()
        .or_else(|| endpoint.and_then(|entry| entry.url.as_ref()))
        .is_some_and(|url| OpenAiCompatProfile::for_url(url) == OpenAiCompatProfile::AlibabaCoding)
}

pub(crate) fn ensure_non_interactive_allowed(provider: &Provider, config: &Config) -> Result<()> {
    if is_interactive_only_provider(provider, config) {
        bail!("{}", flashmind_llm::alibaba::CODING_PLAN_INTERACTIVE_ONLY);
    }
    Ok(())
}

pub(crate) async fn login_copilot(config: &Config) -> Result<()> {
    if !flashmind_llm::copilot::login(copilot_cli_path(config)).await? {
        eprintln!(
            "Copilot CLI login completed. This runtime does not report authentication status."
        );
    }
    Ok(())
}

fn copilot_cli_path(config: &Config) -> &Path {
    config
        .compatible_provider("copilot")
        .and_then(|entry| entry.cli_path.as_deref())
        .or(config.env_copilot_cli_path.as_deref())
        .unwrap_or_else(|| Path::new("copilot"))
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
        Provider::Custom(name) if name == "xai" => Ok(Arc::new(xai_provider(config)?)),
        Provider::Custom(name) if name == "copilot" => {
            if !extra.is_empty() {
                bail!("--extra-args is not supported for GitHub Copilot");
            }
            let entry = config.compatible_provider(name);
            let mut builder = CopilotProvider::builder().cli_path(copilot_cli_path(config));
            if let Some(url) = config
                .endpoint_override
                .url
                .as_ref()
                .or_else(|| entry.and_then(|entry| entry.url.as_ref()))
            {
                builder = builder.server_url(url.clone())?;
            }
            if let Some(token) = config.api_key_for(provider) {
                builder = builder.auth_token(token)?;
            }
            Ok(Arc::new(builder.build()?))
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
        Provider::Custom(name) if name == "runway" => {
            let key = config
                .api_key_for(provider)
                .context("set RUNWAYML_API_SECRET or providers.runway.api_key")?;
            let mut runway = RunwayProvider::new(key.to_owned())?;
            if let Some(url) = config.endpoint_override.url.as_ref().or_else(|| {
                config
                    .compatible_provider(name)
                    .and_then(|entry| entry.url.as_ref())
            }) {
                runway = runway.with_base_url(url.clone());
            }
            if !extra.is_empty() {
                runway = runway.with_extra_args(extra.clone());
            }
            Ok(Arc::new(runway))
        }
        Provider::Custom(name) if name == "kling" => {
            let key = config
                .api_key_for(provider)
                .context("set KLING_API_KEY or providers.kling.api_key")?;
            let base = config.endpoint_override.url.clone().or_else(|| {
                config
                    .compatible_provider(name)
                    .and_then(|entry| entry.url.clone())
            });
            Ok(Arc::new(flashmind_llm::KlingProvider::new(
                key.to_owned(),
                base,
                extra.clone(),
            )?))
        }
        Provider::Custom(name) if name == "bfl" => {
            let key = config
                .api_key_for(provider)
                .context("set BFL_API_KEY or providers.bfl.api_key")?;
            let mut bfl = BflProvider::new(key.to_owned())?;
            if let Some(url) = config.endpoint_override.url.as_ref().or_else(|| {
                config
                    .compatible_provider(name)
                    .and_then(|entry| entry.url.as_ref())
            }) {
                bfl = bfl.with_base_url(url.clone());
            }
            if !extra.is_empty() {
                bfl = bfl.with_extra_args(extra.clone());
            }
            Ok(Arc::new(bfl))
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
            if name == minimax::NAME && config.api_key_for(provider).is_none() {
                let endpoint = config.endpoint_override.url.as_ref().or_else(|| {
                    config
                        .compatible_provider(name)
                        .and_then(|entry| entry.url.as_ref())
                });
                if let Some(provider) = minimax::oauth_provider(extra, endpoint)? {
                    return Ok(Arc::new(provider));
                }
                bail!("Run flsh login minimax-token-plan or set MINIMAX_TOKEN_PLAN_API_KEY");
            }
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
                .or_else(|| (name == "minimax-token-plan").then_some(OpenAiCompatProfile::MiniMax));
            let url = config
                .endpoint_override
                .url
                .as_ref()
                .or(endpoint.url.as_ref())
                .map(|url| url.as_str())
                .or_else(|| default_profile.and_then(OpenAiCompatProfile::default_url))
                .with_context(|| {
                    format!("URL required for custom provider '{name}'; set providers.{name}.url")
                })?;
            if name == "minimax-token-plan"
                && let Ok(parsed_url) = url::Url::parse(url)
                && flashmind_llm::openai_compat::is_minimax_us_payg_host(&parsed_url)
            {
                bail!(
                    "MiniMax US hosting (api-us.minimax.io) supports pay-as-you-go keys only, not Token Plan keys"
                );
            }
            let key = config.api_key_for(provider).with_context(|| match name
                .parse::<flashmind_types::ApiKey>(
            ) {
                Ok(_) if name == "kimi-code" => "Create an API key in the Kimi Code Console and set KIMI_CODE_API_KEY or providers.kimi-code.api_key".to_owned(),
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
    let copilot = Provider::Custom("copilot".into());
    if (config.api_key_for(&copilot).is_some() || config.env_copilot_cli_path.is_some())
        && config.compatible_provider("copilot").is_none()
    {
        providers.push(("GitHub Copilot", copilot));
    }
    let elevenlabs = Provider::Custom("elevenlabs".into());
    if config.api_key_for(&elevenlabs).is_some()
        && config.compatible_provider("elevenlabs").is_none()
    {
        providers.push(("ElevenLabs", elevenlabs));
    }
    for (label, name) in COMPATIBLE_PROVIDERS {
        let provider = Provider::Custom(name.into());
        let has_creds = config.api_key_for(&provider).is_some()
            || (name == "xai" && config.has_xai_subscription())
            || (name == minimax::NAME && minimax::has_credentials());
        if has_creds && config.compatible_provider(name).is_none() {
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
    fn runway_routes_configured_and_override_credentials_to_its_provider() {
        let provider: Provider = "runway".parse().unwrap();
        assert!(build_provider(&provider, &Config::default()).is_err());

        for source in [
            "[providers.runway]\napi_key = 'section-key'\n",
            "runway_api_key = 'top-level-key'\n",
        ] {
            let config: Config = crate::config::parse_config(source).unwrap();
            let built = build_provider(&provider, &config).unwrap();
            assert_eq!(built.name(), "runway");
            assert_eq!(built.provider(), provider);
        }

        let mut env_config = Config::default();
        env_config
            .env_keys
            .insert("runway".into(), crate::ApiKey("env-key".into()));
        let cli = Cli::try_parse_from([
            "flsh",
            "-m",
            "runway:gen4_image",
            "--base-url",
            "http://127.0.0.1:9999/v1",
            "-e",
            "seed=7",
        ])
        .unwrap();
        let overridden = cli.apply_provider_overrides(env_config);
        let built = build_provider(&provider, &overridden).unwrap();
        assert_eq!(built.provider(), provider);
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

    #[tokio::test]
    async fn bfl_routes_generation_and_editing_with_configured_or_overridden_endpoints() {
        use flashmind_types::{ImageEditRequest, ImageGenRequest};

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let provider_id: Provider = "bfl".parse().unwrap();
        assert!(build_provider(&provider_id, &Config::default()).is_err());

        for config in [
            crate::config::parse_config("[providers.bfl]\napi_key = 'cfg-key'\n").unwrap(),
            crate::config::parse_config("bfl_api_key = 'legacy-key'\n").unwrap(),
            {
                let mut cfg = Config::default();
                cfg.env_keys
                    .insert("bfl".into(), crate::ApiKey("env-key".into()));
                cfg
            },
        ] {
            let built = build_provider(&provider_id, &config).unwrap();
            assert_eq!(built.name(), "bfl");
            assert_eq!(built.provider(), provider_id);
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let cli = Cli::try_parse_from([
            "flsh",
            "image",
            "-m",
            "bfl:flux-2-pro",
            "--base-url",
            &base,
            "--key",
            "cli-bfl-key",
            "-e",
            "seed=7",
            "a mountain cabin",
        ])
        .unwrap();
        let config = cli.apply_provider_overrides(Config::default());
        let provider = build_provider(&provider_id, &config).unwrap();

        let read_http = |mut socket: tokio::net::TcpStream| async move {
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                head.push(socket.read_u8().await.unwrap());
                assert!(head.len() < 8192);
            }
            let head_str = String::from_utf8(head).unwrap();
            let len = head_str
                .to_ascii_lowercase()
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .map_or(0usize, |v| v.trim().parse().unwrap());
            let mut body = vec![0; len];
            socket.read_exact(&mut body).await.unwrap();
            (
                socket,
                head_str,
                String::from_utf8_lossy(&body).into_owned(),
            )
        };

        let serve = async {
            for expected_path in ["/v1/flux-2-pro", "/v1/flux-3.1-image"] {
                let (s1, _) = listener.accept().await.unwrap();
                let (mut s1, head1, body1) = read_http(s1).await;
                assert!(
                    head1.starts_with(&format!("POST {expected_path} HTTP/1.1\r\n")),
                    "{head1}"
                );
                assert!(
                    head1
                        .to_ascii_lowercase()
                        .contains("x-key: cli-bfl-key\r\n")
                );
                assert!(body1.contains("\"seed\":7"), "{body1}");
                let submit = format!(
                    r#"{{"id":"cli-job","polling_url":"{base}/v1/get_result?id=cli-job"}}"#
                );
                s1.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{submit}",
                        submit.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();

                let (s2, _) = listener.accept().await.unwrap();
                let (mut s2, head2, _) = read_http(s2).await;
                assert!(head2.starts_with("GET /v1/get_result?id=cli-job HTTP/1.1\r\n"));
                assert!(
                    head2
                        .to_ascii_lowercase()
                        .contains("x-key: cli-bfl-key\r\n")
                );
                let ready = r#"{"id":"cli-job","status":"Ready","result":{"sample":"data:image/png;base64,YQ=="}}"#;
                s2.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ready}",
                        ready.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            }
        };

        let generation = ImageGenRequest {
            model: "flux-2-pro".into(),
            prompt: "a mountain cabin".into(),
            size: Some("1024x1024".into()),
            aspect_ratio: None,
            quality: None,
            style: None,
            n: None,
            input_references: vec![],
            output_format: None,
        };
        let edit = ImageEditRequest {
            edit_boxes: Vec::new(),
            model: "flux-3.1-image".into(),
            prompt: "add snow on the roof".into(),
            images: vec!["data:image/png;base64,YQ==".into()],
            resolution: Some("2K".into()),
            aspect_ratio: Some("16:9".into()),
            quality: Some("fast".into()),
            mask: None,
            output_format: None,
        };
        let client_work = async {
            let gen_events: Vec<_> = provider.generate_image(generation).collect().await;
            let edit_events: Vec<_> = provider.edit_image(edit).collect().await;
            (gen_events, edit_events)
        };
        let ((gen_events, edit_events), ()) =
            tokio::time::timeout(Duration::from_secs(10), async {
                tokio::join!(client_work, serve)
            })
            .await
            .unwrap();
        for events in [gen_events, edit_events] {
            assert!(events.iter().any(|e| matches!(
                e,
                Ok(StreamEvent::FileAttachment { media_type, data, .. })
                    if media_type == "image/png" && data == b"a"
            )));
        }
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
            "kimi-code",
            "zai",
            "minimax",
            "minimax-token-plan",
            "alibaba",
            "alibaba-coding",
            "boundless",
            "subq",
            "xai",
            "nvidia",
            "cerebras",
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
            "kimi-code",
            "subq",
            "xai",
            "nvidia",
            "minimax",
            "minimax-token-plan",
            "cerebras",
            "alibaba",
            "alibaba-coding",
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
                "MiniMax",
                "MiniMax Token Plan",
                "Alibaba",
                "Alibaba Coding",
                "Boundless",
                "SubQ",
                "Venice",
                "Groq",
                "Cerebras",
                "Together",
                "Fireworks",
                "DeepSeek",
                "xAI",
                "NVIDIA",
            ]
        );

        // Old spellings: a top-level key is no section, `openai_compat` is one.
        let config: Config = crate::config::parse_config(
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
            crate::config::parse_config(
                "moonshot_api_key = 'example-key'\nzai_api_key = 'example-key'\nalibaba_api_key = 'example-key'\nalibaba_coding_api_key = 'example-key'\nboundless_api_key = 'example-key'\nsubq_api_key = 'example-key'\n",
            )
            .unwrap();
        for name in [
            "moonshot",
            "zai",
            "alibaba",
            "alibaba-coding",
            "boundless",
            "subq",
        ] {
            let provider: Provider = name.parse().unwrap();
            assert_eq!(
                build_provider(&provider, &config).unwrap().provider(),
                provider
            );
        }
    }

    #[test]
    fn xai_subscription_routes_to_cli_chat_proxy_without_api_key_fallback() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let api_cfg: Config =
            toml::from_str("[providers.xai]\napi_key = 'example-xai-key'\n").unwrap();
        let api = xai_provider(&api_cfg).unwrap();
        assert!(!api.is_subscription());
        assert_eq!(api.base_url().as_str(), "https://api.x.ai/v1");

        let sub_cfg: Config = toml::from_str(
            "[providers.xai]\napi_key = 'example-xai-key'\n[providers.xai.chat_auth]\naccess_token = 'example-sub-token'\n",
        )
        .unwrap();
        let sub = xai_provider(&sub_cfg).unwrap();
        assert!(sub.is_subscription());
        assert_eq!(
            sub.base_url().as_str(),
            "https://cli-chat-proxy.grok.com/v1"
        );

        let cli = Cli::try_parse_from(["flsh", "--key", "override-key"]).unwrap();
        let mixed = cli.apply_provider_overrides(sub_cfg);
        assert!(xai_provider(&mixed).is_err());
    }

    #[test]
    fn alibaba_and_coding_plan_keep_separate_keys_and_enforce_interactive_only() {
        let config: Config = crate::config::parse_config(
            "alibaba_api_key = 'dashscope-key'\nalibaba_coding_api_key = 'coding-plan-key'\n",
        )
        .unwrap();
        let alibaba = Provider::Custom("alibaba".into());
        let coding = Provider::Custom("alibaba-coding".into());
        assert_eq!(config.api_key_for(&alibaba), Some("dashscope-key"));
        assert_eq!(config.api_key_for(&coding), Some("coding-plan-key"));
        assert!(build_provider(&alibaba, &config).is_ok());
        assert!(build_provider(&coding, &config).is_ok());

        let dashscope_only: Config =
            crate::config::parse_config("alibaba_api_key = 'dashscope-key'\n").unwrap();
        assert!(build_provider(&coding, &dashscope_only).is_err());
        let coding_only: Config =
            crate::config::parse_config("alibaba_coding_api_key = 'coding-plan-key'\n").unwrap();
        assert!(build_provider(&alibaba, &coding_only).is_err());

        assert!(ensure_non_interactive_allowed(&alibaba, &config).is_ok());
        assert!(ensure_non_interactive_allowed(&coding, &config).is_err());

        let custom_coding: Config = toml::from_str(
            "[providers.my-coding]\napi_key = 'k'\nurl = 'https://coding-intl.dashscope.aliyuncs.com/v1'\n",
        )
        .unwrap();
        assert!(
            ensure_non_interactive_allowed(&Provider::Custom("my-coding".into()), &custom_coding)
                .is_err()
        );
    }

    #[tokio::test]
    async fn kimi_code_uses_a_separate_subscription_key_and_coding_profile() {
        let config: Config = crate::config::parse_config(
            "moonshot_api_key = 'api-key'\nkimi_code_api_key = 'subscription-key'\n",
        )
        .unwrap();
        let provider = Provider::Custom("kimi-code".into());
        assert_eq!(config.api_key_for(&provider), Some("subscription-key"));
        assert_eq!(
            build_provider(&provider, &config).unwrap().provider(),
            provider
        );
        let api_only: Config =
            crate::config::parse_config("moonshot_api_key = 'api-key'\n").unwrap();
        assert!(build_provider(&provider, &api_only).is_err());
    }

    #[tokio::test]
    async fn minimax_token_plan_uses_separate_key_and_rejects_us_payg_host() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let config: Config = toml::from_str(
            r#"
            [providers.minimax]
            api_key = "sk-api-payg"
            [providers.minimax-token-plan]
            api_key = "sk-cp-plan"
            "#,
        )
        .unwrap();
        let minimax = Provider::Custom("minimax".into());
        let token_plan = Provider::Custom("minimax-token-plan".into());
        assert_eq!(config.api_key_for(&minimax), Some("sk-api-payg"));
        assert_eq!(config.api_key_for(&token_plan), Some("sk-cp-plan"));
        assert_eq!(
            build_provider(&minimax, &config).unwrap().provider(),
            minimax
        );
        assert_eq!(
            build_provider(&token_plan, &config).unwrap().provider(),
            token_plan
        );

        // Pay-as-you-go key must not silently satisfy minimax-token-plan, and vice versa.
        let payg_only: Config =
            toml::from_str("[providers.minimax]\napi_key = 'sk-api-payg'\n").unwrap();
        assert!(build_provider(&token_plan, &payg_only).is_err());
        let plan_only: Config =
            toml::from_str("[providers.minimax-token-plan]\napi_key = 'sk-cp-plan'\n").unwrap();
        assert!(build_provider(&minimax, &plan_only).is_err());

        // US hosting is documented as pay-as-you-go only.
        let us_plan: Config = toml::from_str(
            "[providers.minimax-token-plan]\napi_key = 'sk-cp-plan'\nurl = 'https://api-us.minimax.io/v1'\n",
        )
        .unwrap();
        let err = match build_provider(&token_plan, &us_plan) {
            Ok(_) => panic!("expected US host error for Token Plan"),
            Err(error) => error.to_string(),
        };
        assert!(err.contains("api-us.minimax.io"), "{err}");

        // End-to-end mock completion routed through CLI config for minimax-token-plan.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let mock_cfg: Config = toml::from_str(&format!(
            "[providers.minimax-token-plan]\napi_key = 'sk-cp-mock'\nurl = '{url}'\n"
        ))
        .unwrap();
        let built = build_provider(&token_plan, &mock_cfg).unwrap();
        let serve = async {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            while !buf.ends_with(b"\r\n\r\n") {
                buf.push(stream.read_u8().await.unwrap());
            }
            let head = String::from_utf8(buf).unwrap().to_ascii_lowercase();
            assert!(head.starts_with("post /v1/chat/completions http/1.1\r\n"));
            assert!(head.contains("authorization: bearer sk-cp-mock\r\n"));
            let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"pong\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                sse.len()
            );
            stream.write_all(reply.as_bytes()).await.unwrap();
        };
        let req = CompletionRequest::new(
            "minimax-token-plan:MiniMax-M4".parse().unwrap(),
            vec![flashmind_types::Message::user("ping")],
        );
        let (answer, ()) = tokio::join!(complete_text(&built, req), serve);
        assert_eq!(answer, "pong");

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/coding/v1", listener.local_addr().unwrap());
        let cli = Cli::try_parse_from([
            "flsh",
            "--model",
            "kimi-code:k3.2-flash",
            "--base-url",
            &url,
        ])
        .unwrap();
        let mut config = Config::default();
        config
            .env_keys
            .insert("kimi-code".into(), crate::ApiKey("sk-kimi-env".into()));
        let config = cli.apply_provider_overrides(config);
        let model = resolve_model(&cli, &config).unwrap();
        let built = build_provider(&model.provider, &config).unwrap();

        let serve = async {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut raw = Vec::new();
            while !raw.ends_with(b"\r\n\r\n") {
                raw.push(stream.read_u8().await.unwrap());
                assert!(raw.len() < 8192);
            }
            let head = String::from_utf8(raw).unwrap();
            assert!(head.starts_with("POST /coding/v1/chat/completions HTTP/1.1\r\n"));
            assert!(
                head.to_ascii_lowercase()
                    .contains("authorization: bearer sk-kimi-env\r\n")
            );
            let length: usize = head
                .lines()
                .find_map(|line| {
                    line.to_ascii_lowercase()
                        .strip_prefix("content-length: ")
                        .and_then(|v| v.trim().parse().ok())
                })
                .unwrap();
            let mut body = vec![0; length];
            stream.read_exact(&mut body).await.unwrap();
            let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(payload["model"], "k3.2-flash");
            assert_eq!(payload["reasoning_effort"], "max");
            assert!(payload.get("temperature").is_none());
            let sse = "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                        sse.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
        };

        let mut request =
            CompletionRequest::new(model, vec![flashmind_types::Message::user("ping")]);
        request.reasoning = flashmind_types::ReasoningLevel::XHigh;
        request.sampling.temperature = Some("0.7".parse().unwrap());
        let (reply, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(complete_text(&built, request), serve)
        })
        .await
        .unwrap();
        assert_eq!(reply, "ok");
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

    #[tokio::test]
    async fn nvidia_routes_with_env_key_and_streams_completions() {
        use flashmind_types::{Message, ReasoningLevel};

        let missing = build_provider(&Provider::Custom("nvidia".into()), &Config::default())
            .err()
            .unwrap()
            .to_string();
        assert!(missing.contains("NVIDIA_API_KEY"), "{missing}");
        assert!(missing.contains("providers.nvidia.api_key"), "{missing}");

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let mut config: Config =
            toml::from_str(&format!("[providers.nvidia]\nurl = '{url}'\n")).unwrap();
        config
            .env_keys
            .insert("nvidia".into(), crate::ApiKey("example-nvidia-key".into()));
        let cli = Cli::try_parse_from([
            "flsh",
            "-m",
            "nvidia:nvidia/nemotron-3-super-120b-a12b",
            "-e",
            "seed=7",
        ])
        .unwrap();
        let config = cli.apply_provider_overrides(config);
        let model = resolve_model(&cli, &config).unwrap();
        let provider = build_provider(&model.provider, &config).unwrap();
        assert_eq!(provider.name(), "nvidia");

        let serve = async {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut header_end = None;
            while header_end.is_none() {
                buf.push(stream.read_u8().await.unwrap());
                if buf.ends_with(b"\r\n\r\n") {
                    header_end = Some(buf.len());
                }
            }
            let headers = String::from_utf8_lossy(&buf).to_ascii_lowercase();
            assert!(headers.starts_with("post /v1/chat/completions http/1.1\r\n"));
            assert!(headers.contains("authorization: bearer example-nvidia-key\r\n"));
            let len: usize = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            let mut body = vec![0u8; len];
            stream.read_exact(&mut body).await.unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(json["model"], "nvidia/nemotron-3-super-120b-a12b");
            assert_eq!(json["reasoning_effort"], "high");
            assert_eq!(json["seed"], 7);
            assert!(json.get("stream_options").is_none());
            assert!(json.get("parallel_tool_calls").is_none());

            let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"nim ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                        sse.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
        };

        let mut req = CompletionRequest::new(model, vec![Message::user("ping")]);
        req.reasoning = ReasoningLevel::High;
        let (answer, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(complete_text(&provider, req), serve)
        })
        .await
        .unwrap();
        assert_eq!(answer, "nim ok");
    }

    #[tokio::test(start_paused = true)]
    async fn kling_provider_routes_cli_config_and_extra_args_to_mock_server() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");

        let config: Config = toml::from_str(&format!(
            "[providers.kling]\napi_key = 'configured-kling-key'\nurl = '{base}'\n"
        ))
        .unwrap();
        let cli = Cli::try_parse_from([
            "flsh",
            "--model",
            "kling:kling-4.0",
            "-e",
            r#"options={"watermark_info":{"enabled":false}}"#,
        ])
        .unwrap();
        let config = cli.apply_provider_overrides(config);
        let model = resolve_model(&cli, &config).unwrap();
        let provider = build_provider(&model.provider, &config).unwrap();
        assert_eq!(provider.name(), "kling");
        assert_eq!(provider.provider(), Provider::Custom("kling".into()));
        assert!(build_provider(&Provider::Custom("kling".into()), &Config::default()).is_err());

        let reply = |body: &str, content_type: &str| {
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
        };
        let serve = async {
            let mut seen = Vec::new();
            for (body, content_type) in [
                (
                    r#"{"code":0,"data":{"id":"job-7","status":"submitted"}}"#.to_owned(),
                    "application/json",
                ),
                (
                    format!(
                        r#"{{"code":0,"data":[{{"id":"job-7","status":"succeeded","outputs":[{{"type":"video","url":"{base}/cdn/out.mp4"}}]}}]}}"#
                    ),
                    "application/json",
                ),
                ("cli-mp4".to_owned(), "video/mp4"),
            ] {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = vec![0; 4096];
                let n = socket.read(&mut buf).await.unwrap();
                seen.push(String::from_utf8_lossy(&buf[..n]).into_owned());
                socket
                    .write_all(reply(&body, content_type).as_bytes())
                    .await
                    .unwrap();
            }
            seen
        };

        let request = flashmind_types::VideoGenRequest {
            audio_references: Vec::new(),
            model: model.capability_name().to_owned(),
            description: "a paper boat".into(),
            resolution: Some("720p".into()),
            aspect_ratio: Some("16:9".into()),
            duration: Some(5),
            generate_audio: None,
            frame_images: vec![],
            input_references: vec![],
            video_references: vec![],
        };
        let collect = async {
            let mut stream = provider.generate_video(request);
            let mut bytes = Vec::new();
            while let Some(event) = stream.next().await {
                if let StreamEvent::FileAttachment { data, .. } = event.unwrap() {
                    bytes = data;
                }
            }
            bytes
        };

        let (video_bytes, requests) = tokio::join!(collect, serve);
        assert_eq!(video_bytes, b"cli-mp4");
        assert!(requests[0].starts_with("POST /text-to-video/kling-4.0 HTTP/1.1\r\n"));
        assert!(
            requests[0]
                .to_ascii_lowercase()
                .contains("authorization: bearer configured-kling-key\r\n")
        );
        assert!(requests[0].contains(r#""watermark_info":{"enabled":false}"#));
        assert!(requests[1].starts_with("GET /tasks?task_ids=job-7 HTTP/1.1\r\n"));
        assert!(requests[2].starts_with("GET /cdn/out.mp4 HTTP/1.1\r\n"));
        assert!(!requests[2].to_ascii_lowercase().contains("authorization:"));
    }

    #[tokio::test]
    async fn copilot_routes_subscription_chat_and_rejects_classic_pats() {
        use flashmind_types::Message;
        use serde_json::{Value, json};
        use tokio::io::BufReader;

        // Default subscription mode requires no API key or config section.
        let copilot_provider: Provider = "copilot".parse().unwrap();
        let default_built = build_provider(&copilot_provider, &Config::default()).unwrap();
        assert_eq!(default_built.name(), "copilot");
        assert_eq!(default_built.provider(), copilot_provider);

        // Classic `ghp_` PATs are rejected at startup.
        let bad_config: Config =
            toml::from_str("[providers.copilot]\napi_key = 'ghp_classic_example'\n").unwrap();
        assert!(build_provider(&copilot_provider, &bad_config).is_err());

        // End-to-end CLI routing (`copilot:gpt-4.1`) over a mock Copilot JSON-RPC listener.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("tcp://{}", listener.local_addr().unwrap());
        let cli = Cli::try_parse_from([
            "flsh",
            "--model",
            "copilot:gpt-4.1",
            "--base-url",
            &url,
            "--key",
            "github_pat_example_token",
        ])
        .unwrap();
        let config = cli.apply_provider_overrides(Config::default());
        let model = resolve_model(&cli, &config).unwrap();
        let provider = build_provider(&model.provider, &config).unwrap();

        let serve = async {
            let (stream, _) = listener.accept().await.unwrap();
            let (read_half, mut write_half) = stream.into_split();
            let mut reader = BufReader::new(read_half);

            async fn read_frame<R: tokio::io::AsyncRead + Unpin>(
                reader: &mut BufReader<R>,
            ) -> Option<Value> {
                use tokio::io::AsyncBufReadExt;
                let mut length = None;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).await.ok()? == 0 {
                        return None;
                    }
                    let trimmed = line.trim_end_matches(['\r', '\n']);
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = trimmed.split_once(':')
                        && k.trim().eq_ignore_ascii_case("content-length")
                    {
                        length = v.trim().parse::<usize>().ok();
                    }
                }
                let mut body = vec![0u8; length?];
                reader.read_exact(&mut body).await.ok()?;
                serde_json::from_slice::<Value>(&body).ok()
            }

            while let Some(frame) = read_frame(&mut reader).await {
                let id = frame["id"].as_u64().unwrap();
                match frame["method"].as_str().unwrap() {
                    "connect" => {
                        let reply = serde_json::to_vec(&json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "protocolVersion": 4 }
                        }))
                        .unwrap();
                        write_half
                            .write_all(
                                format!("Content-Length: {}\r\n\r\n", reply.len()).as_bytes(),
                            )
                            .await
                            .unwrap();
                        write_half.write_all(&reply).await.unwrap();
                    }
                    "session.create" => {
                        assert_eq!(frame["params"]["model"], "gpt-4.1");
                        assert_eq!(
                            frame["params"]["github"]["token"],
                            "github_pat_example_token"
                        );
                        let sid = frame["params"]["sessionId"].as_str().unwrap();
                        let reply = serde_json::to_vec(&json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "sessionId": sid }
                        }))
                        .unwrap();
                        write_half
                            .write_all(
                                format!("Content-Length: {}\r\n\r\n", reply.len()).as_bytes(),
                            )
                            .await
                            .unwrap();
                        write_half.write_all(&reply).await.unwrap();
                    }
                    "session.send" => {
                        let sid = frame["params"]["sessionId"].as_str().unwrap();
                        for payload in [
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": { "messageId": "m-cli" }
                            }),
                            json!({
                                "jsonrpc": "2.0",
                                "method": "session.event",
                                "params": {
                                    "sessionId": sid,
                                    "event": {
                                        "id": "e1",
                                        "timestamp": "2026-01-01T00:00:00Z",
                                        "parentId": Value::Null,
                                        "type": "assistant.message_delta",
                                        "data": { "messageId": "m1", "deltaContent": "Hello from Copilot" }
                                    }
                                }
                            }),
                            json!({
                                "jsonrpc": "2.0",
                                "method": "session.event",
                                "params": {
                                    "sessionId": sid,
                                    "event": {
                                        "id": "e2",
                                        "timestamp": "2026-01-01T00:00:00Z",
                                        "parentId": Value::Null,
                                        "type": "session.idle",
                                        "data": {}
                                    }
                                }
                            }),
                        ] {
                            let bytes = serde_json::to_vec(&payload).unwrap();
                            write_half
                                .write_all(
                                    format!("Content-Length: {}\r\n\r\n", bytes.len()).as_bytes(),
                                )
                                .await
                                .unwrap();
                            write_half.write_all(&bytes).await.unwrap();
                        }
                    }
                    "session.delete" => {
                        let reply = serde_json::to_vec(&json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "success": true }
                        }))
                        .unwrap();
                        write_half
                            .write_all(
                                format!("Content-Length: {}\r\n\r\n", reply.len()).as_bytes(),
                            )
                            .await
                            .unwrap();
                        write_half.write_all(&reply).await.unwrap();
                        break;
                    }
                    other => panic!("unexpected RPC: {other}"),
                }
            }
        };

        let request = CompletionRequest::new(model, vec![Message::user("ping")]);
        let (reply, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(complete_text(&provider, request), serve)
        })
        .await
        .unwrap();
        assert_eq!(reply, "Hello from Copilot");
    }

    #[tokio::test]
    async fn cerebras_cli_routing_applies_profile_and_streams_text_and_tools() {
        use flashmind_types::{FinishReason, Message, ToolDefinition};

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let cli = Cli::try_parse_from([
            "flsh",
            "--model",
            "cerebras:gpt-oss-120b",
            "--base-url",
            &url,
        ])
        .unwrap();
        let mut config = Config::default();
        config
            .env_keys
            .insert("cerebras".into(), crate::ApiKey("mock-cerebras-key".into()));
        let config = cli.apply_provider_overrides(config);

        let model = resolve_model(&cli, &config).unwrap();
        assert_eq!(model.provider, Provider::Custom("cerebras".into()));
        assert_eq!(model.name(), "gpt-oss-120b");

        let provider = build_provider(&model.provider, &config).unwrap();
        assert_eq!(provider.name(), "cerebras");

        let serve = async {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut raw = Vec::new();
            let header_end = loop {
                raw.push(stream.read_u8().await.unwrap());
                assert!(raw.len() < 16_384);
                if let Some(idx) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    break idx + 4;
                }
            };
            let headers = String::from_utf8_lossy(&raw[..header_end]).to_ascii_lowercase();
            assert!(headers.starts_with("post /v1/chat/completions http/1.1\r\n"));
            assert!(headers.contains("authorization: bearer mock-cerebras-key\r\n"));
            let content_len: usize = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            let mut body_bytes = vec![0u8; content_len];
            stream.read_exact(&mut body_bytes).await.unwrap();
            let body: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
            assert_eq!(body["model"], "gpt-oss-120b");
            assert_eq!(body["stream"], true);
            assert!(body.get("stream_options").is_none());
            assert_eq!(body["parallel_tool_calls"], true);
            assert_eq!(body["reasoning_effort"], "low");
            assert_eq!(body["reasoning_format"], "hidden");

            let sse = concat!(
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Checking \"}}]}\n\n",
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"ping\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n",
                "data: [DONE]\n\n",
            );
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                sse.len()
            );
            stream.write_all(reply.as_bytes()).await.unwrap();
        };

        let mut req = CompletionRequest::new(model, vec![Message::user("ping")]);
        req.tools = vec![ToolDefinition {
            namespace: None,
            name: "ping".into(),
            description: "Ping check".into(),
            parameters: serde_json::json!({"type": "object", "properties": {}}),
            deferred: false,
        }];

        let (events, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(provider.complete(req).collect::<Vec<_>>(), serve)
        })
        .await
        .expect("local mock server should respond");

        let events: Vec<StreamEvent> = events.into_iter().collect::<Result<_, _>>().unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::ContentDelta(t) if t == "Checking "))
        );
        assert!(events.iter().any(|e| matches!(
            e,
            StreamEvent::ToolCallStart { id, name, .. } if id == "call_1" && name == "ping"
        )));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::Finished(FinishReason::ToolCalls)))
        );
    }
}
