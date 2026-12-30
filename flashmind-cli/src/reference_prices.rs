//! Reference prices from public model catalogs.

use std::collections::HashMap;
use std::time::Duration;

use anyhow::Result;
use chrono::{DateTime, NaiveDate, Utc};
use flashmind_types::llm::{ReferencePricing, ReferencePricingSource};
use flashmind_types::{Model, ModelInfo, Provider};
use rust_decimal::Decimal;
use serde::{Deserialize, de::DeserializeOwned};
use tokio::sync::OnceCell;

static MISTRAL_CATALOG: OnceCell<HashMap<String, MistralEntry>> = OnceCell::const_new();

static CATALOG: OnceCell<HashMap<String, ReferencePricing>> = OnceCell::const_new();

#[derive(Deserialize)]
struct Catalog {
    data: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    id: String,
    pricing: Option<Prices>,
}

#[derive(Deserialize)]
struct Prices {
    prompt: Option<String>,
    completion: Option<String>,
}

#[derive(Deserialize)]
struct ModelsDevCatalog {
    mistral: MistralProviderCatalog,
}

#[derive(Deserialize)]
struct MistralProviderCatalog {
    models: HashMap<String, MistralEntry>,
}

#[derive(Deserialize)]
struct MistralEntry {
    release_date: Option<String>,
    cost: Option<MistralCost>,
}

#[derive(Deserialize)]
struct MistralCost {
    input: Option<Decimal>,
    output: Option<Decimal>,
}

impl MistralEntry {
    fn release_date(&self) -> Option<DateTime<Utc>> {
        NaiveDate::parse_from_str(self.release_date.as_deref()?, "%Y-%m-%d")
            .ok()?
            .and_hms_opt(0, 0, 0)
            .map(|date| date.and_utc())
    }

    fn pricing(&self) -> Option<ReferencePricing> {
        let cost = self.cost.as_ref()?;
        let per_token = |price: Option<Decimal>| {
            price
                .filter(|p| !p.is_sign_negative())
                .map(|p| p / Decimal::from(1_000_000))
        };
        let prompt = per_token(cost.input);
        let completion = per_token(cost.output);
        (prompt.is_some() || completion.is_some()).then_some(ReferencePricing {
            source: ReferencePricingSource::ModelsDev,
            prompt,
            completion,
        })
    }
}

async fn fetch_json<T: DeserializeOwned>(url: &str) -> Result<T> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()?;
    let response = client.get(url).send().await?.error_for_status()?;
    Ok(response.json().await?)
}

async fn fetch_mistral_catalog() -> Result<HashMap<String, MistralEntry>> {
    let catalog: ModelsDevCatalog = fetch_json("https://models.dev/api.json").await?;
    Ok(catalog.mistral.models)
}

fn model_id(model: &Model) -> Option<String> {
    let name = model.capability_name();
    if name.contains('/') || name.contains(':') {
        return None;
    }
    if matches!(
        &model.provider,
        Provider::Custom(provider) if provider == "minimax" || provider == "minimax-token-plan"
    ) {
        return Some(format!("minimax/{}", name.to_ascii_lowercase()));
    }
    let author = match &model.provider {
        Provider::OpenAi => "openai",
        Provider::Anthropic => "anthropic",
        Provider::Mistral => "mistralai",
        Provider::Custom(name) if name == "google" => "google",
        Provider::Custom(name) if name == "moonshot" => "moonshotai",
        Provider::Custom(name) if name == "zai" => "z-ai",
        Provider::Custom(name) if name == "xai" => "x-ai",
        Provider::Custom(name) if name == "alibaba" => "qwen",
        _ => return None,
    };
    Some(format!("{author}/{name}"))
}

async fn fetch_catalog() -> Result<HashMap<String, ReferencePricing>> {
    fetch_json("https://openrouter.ai/api/v1/models")
        .await
        .map(parse_catalog)
}

fn parse_catalog(catalog: Catalog) -> HashMap<String, ReferencePricing> {
    let price = |value: Option<String>| {
        value?
            .parse::<Decimal>()
            .ok()
            .filter(|price| !price.is_sign_negative())
    };
    catalog
        .data
        .into_iter()
        .filter_map(|entry| {
            let pricing = entry.pricing?;
            let prompt = price(pricing.prompt);
            let completion = price(pricing.completion);
            (prompt.is_some() || completion.is_some()).then_some((
                entry.id,
                ReferencePricing {
                    source: ReferencePricingSource::OpenRouter,
                    prompt,
                    completion,
                },
            ))
        })
        .collect()
}

/// Return reference prices, never provider billing rates.
pub(crate) async fn lookup(model: &Model) -> Option<ReferencePricing> {
    if model.provider == Provider::Mistral
        && let Some(pricing) = MISTRAL_CATALOG
            .get_or_try_init(fetch_mistral_catalog)
            .await
            .ok()
            .and_then(|catalog| catalog.get(model.capability_name()))
            .and_then(MistralEntry::pricing)
    {
        return Some(pricing);
    }
    let id = model_id(model)?;
    let catalog = CATALOG.get_or_try_init(fetch_catalog).await.ok()?;
    catalog.get(&id).cloned()
}

/// Add reference rates without changing the rates used for cost accounting.
pub(crate) async fn enrich(provider: &Provider, models: &mut [ModelInfo]) {
    if *provider == Provider::Mistral {
        // Mistral's creation timestamp can reflect the request time, not a release.
        let catalog = MISTRAL_CATALOG
            .get_or_try_init(fetch_mistral_catalog)
            .await
            .ok();
        for model in models.iter_mut() {
            let entry = catalog.and_then(|catalog| {
                catalog.get(model.id.strip_prefix("mistral:").unwrap_or(&model.id))
            });
            model.created_at = entry.and_then(MistralEntry::release_date);
            if model.pricing.prompt.is_none() || model.pricing.completion.is_none() {
                model.pricing.reference = entry.and_then(MistralEntry::pricing);
            }
        }
    }
    if !models.iter().any(|model| {
        (model.pricing.prompt.is_none() || model.pricing.completion.is_none())
            && model.pricing.reference.is_none()
            && model
                .id
                .parse::<Model>()
                .ok()
                .and_then(|model| model_id(&model))
                .is_some()
    }) {
        return;
    }
    let Ok(catalog) = CATALOG.get_or_try_init(fetch_catalog).await else {
        return;
    };
    for model in models {
        if (model.pricing.prompt.is_some() && model.pricing.completion.is_some())
            || model.pricing.reference.is_some()
        {
            continue;
        }
        if let Ok(id) = model.id.parse::<Model>() {
            model.pricing.reference = model_id(&id).and_then(|key| catalog.get(&key).cloned());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral_reference_uses_decimal_rates_and_release_date() {
        let entry: MistralEntry = serde_json::from_str(
            r#"{"release_date":"2025-12-02","cost":{"input":0.15,"output":0.6}}"#,
        )
        .unwrap();
        let price = entry.pricing().unwrap();
        assert_eq!(price.source, ReferencePricingSource::ModelsDev);
        assert_eq!(price.prompt, Some(Decimal::new(15, 8)));
        assert_eq!(price.completion, Some(Decimal::new(6, 7)));
        assert_eq!(
            entry.release_date().unwrap().format("%Y-%m-%d").to_string(),
            "2025-12-02"
        );
    }

    #[test]
    fn matches_only_known_authors_and_exact_model_ids() {
        assert_eq!(
            model_id(&"openai:example-model".parse().unwrap()).as_deref(),
            Some("openai/example-model")
        );
        assert_eq!(
            model_id(&"xai:grok-4.7".parse().unwrap()).as_deref(),
            Some("x-ai/grok-4.7")
        );
        assert_eq!(
            model_id(&"minimax:MiniMax-M4".parse().unwrap()).as_deref(),
            Some("minimax/minimax-m4")
        );
        assert_eq!(
            model_id(&"minimax-token-plan:MiniMax-M2.7".parse().unwrap()).as_deref(),
            Some("minimax/minimax-m2.7")
        );
        assert_eq!(
            model_id(&"alibaba:qwen3.5-plus".parse().unwrap()).as_deref(),
            Some("qwen/qwen3.5-plus")
        );
        assert!(model_id(&"alibaba-coding:qwen3-coder-plus".parse().unwrap()).is_none());
        assert!(model_id(&"ollama:example-model".parse().unwrap()).is_none());
        assert!(model_id(&"openai:other/example-model".parse().unwrap()).is_none());
    }

    #[test]
    fn catalog_ignores_missing_and_invalid_prices() {
        let catalog: Catalog = serde_json::from_str(r#"{"data":[{"id":"openai/example","pricing":{"prompt":"0.000001","completion":"0.000005"}},{"id":"openai/missing","pricing":null},{"id":"openai/invalid","pricing":{"prompt":"-1","completion":"bad"}}]}"#).unwrap();
        let prices = parse_catalog(catalog);
        assert_eq!(prices.len(), 1);
        assert_eq!(
            prices["openai/example"].prompt,
            Some(rust_decimal::Decimal::new(1, 6))
        );
        assert_eq!(
            prices["openai/example"].completion,
            Some(rust_decimal::Decimal::new(5, 6))
        );
    }
}
