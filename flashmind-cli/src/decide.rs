use std::fs;
use std::io::{self, IsTerminal, Read};
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use flashmind_llm::decisions::{DecisionApi, DecisionProvider, NativeDecisionProvider};
use flashmind_llm::{JEV_LATEST_MODEL, JevRequest};
use flashmind_types::Provider;

use crate::config::Config;

#[derive(Args)]
pub(crate) struct DecideArgs {
    /// JSON request file. Reads stdin when omitted.
    input: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecisionBackend {
    OpenRouter,
    Native(DecisionApi),
}

impl DecisionBackend {
    fn provider(self) -> Provider {
        match self {
            Self::OpenRouter => Provider::OpenRouter,
            Self::Native(DecisionApi::OpenAi) => Provider::OpenAi,
            Self::Native(DecisionApi::Gemini) => Provider::Custom("google".into()),
            Self::Native(DecisionApi::Subq) => Provider::Custom("subq".into()),
        }
    }

    fn default_model(self) -> &'static str {
        match self {
            Self::OpenRouter => JEV_LATEST_MODEL,
            Self::Native(DecisionApi::OpenAi) => "gpt-6-luna",
            Self::Native(DecisionApi::Gemini) => "gemini-decision-1",
            Self::Native(DecisionApi::Subq) => "subq-snap-1.2",
        }
    }

    fn key_error(self) -> &'static str {
        match self {
            Self::OpenRouter => "OpenRouter API key required",
            Self::Native(DecisionApi::OpenAi) => "OpenAI API key required",
            Self::Native(DecisionApi::Gemini) => "Gemini API key required",
            Self::Native(DecisionApi::Subq) => "SubQ API key required",
        }
    }
}

pub(crate) async fn run(args: &DecideArgs, model: Option<&str>, config: &Config) -> Result<()> {
    let (backend, request) = request(args, model, config)?;
    let provider_id = backend.provider();
    let key = config
        .api_key_for(&provider_id)
        .filter(|key| !key.trim().is_empty())
        .context(backend.key_error())?;
    match backend {
        DecisionBackend::OpenRouter => {
            let provider = crate::provider::openrouter_provider(key, config);
            let response = provider.decide(request).await?;
            serde_json::to_writer(io::stdout(), &response).context("cannot write response")?;
            println!();
            crate::credits::report(&provider).await;
        }
        DecisionBackend::Native(api) => {
            let mut provider = NativeDecisionProvider::new(api, key.to_owned())?;
            if let Some(url) = endpoint_override(api, config) {
                provider = provider.with_endpoint(url);
            }
            let response = provider.decide(request).await?;
            serde_json::to_writer(io::stdout(), &response).context("cannot write response")?;
            println!();
        }
    }
    Ok(())
}

fn endpoint_override(api: DecisionApi, config: &Config) -> Option<String> {
    let (name, path) = match api {
        DecisionApi::OpenAi => ("openai", "decisions"),
        DecisionApi::Gemini => ("google", "decisions"),
        DecisionApi::Subq => ("subq", "systemone"),
    };
    let base = config
        .endpoint_override
        .url
        .as_ref()
        .or_else(|| {
            config
                .compatible_provider(name)
                .and_then(|entry| entry.url.as_ref())
        })?
        .as_str()
        .trim_end_matches('/');
    let suffix = if base.ends_with("/v1") || base.ends_with("/v1beta") {
        path
    } else if matches!(api, DecisionApi::Gemini) {
        "v1beta/decisions"
    } else {
        match api {
            DecisionApi::Subq => "v1/systemone",
            _ => "v1/decisions",
        }
    };
    Some(format!("{base}/{suffix}"))
}

fn request(
    args: &DecideArgs,
    model: Option<&str>,
    config: &Config,
) -> Result<(DecisionBackend, JevRequest)> {
    let input = if let Some(path) = &args.input {
        fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?
    } else {
        if io::stdin().is_terminal() {
            bail!("pass a JSON file or pipe a JSON request to stdin");
        }
        let mut input = String::new();
        io::stdin()
            .read_to_string(&mut input)
            .context("cannot read stdin")?;
        input
    };
    parse_request(&input, model, config)
}

fn default_backend(config: &Config) -> DecisionBackend {
    [
        DecisionBackend::OpenRouter,
        DecisionBackend::Native(DecisionApi::OpenAi),
        DecisionBackend::Native(DecisionApi::Gemini),
        DecisionBackend::Native(DecisionApi::Subq),
    ]
    .into_iter()
    .find(|backend| {
        config
            .api_key_for(&backend.provider())
            .is_some_and(|key| !key.trim().is_empty())
    })
    .unwrap_or(DecisionBackend::OpenRouter)
}

fn resolve_target(raw: Option<&str>, config: &Config) -> Result<(DecisionBackend, String)> {
    let Some(raw) = raw else {
        let backend = default_backend(config);
        return Ok((backend, backend.default_model().into()));
    };
    if let Some((prefix, rest)) = raw.split_once(':') {
        let rest = rest.trim();
        ensure!(
            !rest.is_empty(),
            "model name after '{prefix}:' cannot be empty"
        );
        let backend = match prefix.trim().to_ascii_lowercase().as_str() {
            "openrouter" => DecisionBackend::OpenRouter,
            "openai" => DecisionBackend::Native(DecisionApi::OpenAi),
            "gemini" | "google" => DecisionBackend::Native(DecisionApi::Gemini),
            "subq" => DecisionBackend::Native(DecisionApi::Subq),
            other => bail!("unsupported decision provider '{other}'"),
        };
        return Ok((backend, rest.into()));
    }
    if raw.starts_with("subq-snap") {
        return Ok((DecisionBackend::Native(DecisionApi::Subq), raw.into()));
    }
    Ok((DecisionBackend::OpenRouter, raw.into()))
}

fn parse_request(
    input: &str,
    model: Option<&str>,
    config: &Config,
) -> Result<(DecisionBackend, JevRequest)> {
    let mut value: serde_json::Value =
        serde_json::from_str(input).context("invalid request JSON")?;
    let object = value
        .as_object_mut()
        .context("request must be a JSON object")?;
    let existing = match object.get("model") {
        Some(serde_json::Value::String(name)) => Some(name.clone()),
        Some(_) => bail!("model must be a string"),
        None => None,
    };
    let (backend, resolved) = resolve_target(model.or(existing.as_deref()), config)?;
    object.insert("model".into(), resolved.into());
    let request = serde_json::from_value(value).context("invalid Jev request")?;
    Ok((backend, request))
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUT: &str = r#"{
        "state": "An invoice arrived.",
        "questions": {
            "is_invoice": {
                "type": "noul",
                "instructions": "Is this an invoice?"
            }
        }
    }"#;

    #[test]
    fn uses_default_model_when_omitted() {
        let (backend, request) =
            parse_request(INPUT, None, &Config::default()).expect("valid sample request");
        assert!(matches!(backend, DecisionBackend::OpenRouter));
        assert_eq!(request.model, JEV_LATEST_MODEL);
        assert!(request.questions.contains_key("is_invoice"));
    }

    #[test]
    fn command_line_model_overrides_request() {
        let input = INPUT.replace("\"state\"", "\"model\": \"jev-1.0\", \"state\"");
        let (backend, request) = parse_request(&input, Some("jev-1.13"), &Config::default())
            .expect("valid sample request");
        assert!(matches!(backend, DecisionBackend::OpenRouter));
        assert_eq!(request.model, "jev-1.13");
    }

    #[test]
    fn routes_subq_prefix_bare_snap_and_subq_key_fallback() {
        let (backend, request) =
            parse_request(INPUT, Some("subq:subq-snap-1.2"), &Config::default()).unwrap();
        assert!(matches!(
            backend,
            DecisionBackend::Native(DecisionApi::Subq)
        ));
        assert_eq!(request.model, "subq-snap-1.2");

        let input = INPUT.replace("\"state\"", "\"model\": \"subq-snap-latest\", \"state\"");
        let (backend, request) = parse_request(&input, None, &Config::default()).unwrap();
        assert!(matches!(
            backend,
            DecisionBackend::Native(DecisionApi::Subq)
        ));
        assert_eq!(request.model, "subq-snap-latest");

        let config: Config = crate::config::parse_config("subq_api_key = 'example-key'\n").unwrap();
        let (backend, request) = parse_request(INPUT, None, &config).unwrap();
        assert!(matches!(
            backend,
            DecisionBackend::Native(DecisionApi::Subq)
        ));
        assert_eq!(request.model, "subq-snap-1.2");
    }
}
