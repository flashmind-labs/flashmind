//! `/model` argument completion for the REPL.
//!
//! [`ModelCompletion`] fetches the model lists of every configured provider in
//! the background and offers the `provider:id` strings containing every word
//! typed after `/model `, newest first, then by name. It also offers the
//! reasoning levels after `/thinking `.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use flashmind_tui::ArgumentProvider;
use flashmind_types::{Model, ModelCategory, ModelInfo, ModelPricing, Provider, ReasoningLevel};
use strum::VariantArray;
use tokio::task::JoinSet;

use crate::config::Config;
use crate::provider::build_provider;
use crate::usage::ModelPriceSummary;

/// Model ids offered after `/model `, filled in once the providers answer.
#[derive(Debug, Default)]
pub struct ModelCompletion {
    models: Mutex<BTreeMap<String, ModelInfo>>,
}

impl ModelCompletion {
    pub(crate) fn pricing(&self, model: &Model) -> Option<ModelPricing> {
        crate::lock(&self.models)
            .get(&format!("{}:{}", model.provider, model.capability_name()))
            .map(|model| model.pricing.clone())
    }

    /// Fetch model catalogs in owned tasks. Dropping the set cancels the fetches.
    pub fn start(
        self: &Arc<Self>,
        providers: impl IntoIterator<Item = Provider>,
        config: &Config,
    ) -> JoinSet<()> {
        let mut tasks = JoinSet::new();
        for provider in providers {
            let Ok(llm) = build_provider(&provider, config) else {
                continue;
            };
            let completion = Arc::clone(self);
            tasks.spawn(async move {
                let registry = Arc::new([(provider.clone(), llm)].into());
                match flashmind_tools::list_models::list_models(
                    &registry,
                    Some(ModelCategory::Chat),
                    None,
                    None,
                )
                .await
                {
                    Ok(mut models) => {
                        crate::reference_prices::enrich(&provider, &mut models).await;
                        completion.extend(models.into_iter().map(|m| (m.id.clone(), m)));
                    }
                    Err(error) => tracing::warn!(%provider, %error, "model catalog unavailable"),
                }
            });
        }
        tasks
    }

    fn extend(&self, entries: impl IntoIterator<Item = (String, ModelInfo)>) {
        if let Ok(mut models) = self.models.lock() {
            models.extend(
                entries
                    .into_iter()
                    .filter(|(_, model)| model.categories.contains(&ModelCategory::Chat)),
            );
        }
    }
}

impl ArgumentProvider for ModelCompletion {
    fn complete(&self, command: &str, query: &str) -> Vec<String> {
        if command == "/autocompact" {
            let query = query.to_lowercase();
            return ["global", "model", "session"]
                .into_iter()
                .filter(|scope| scope.starts_with(&query))
                .map(str::to_owned)
                .collect();
        }
        if command == "/thinking" {
            let query = query.to_lowercase();
            return ReasoningLevel::VARIANTS
                .iter()
                .map(ReasoningLevel::to_string)
                .filter(|level| level.starts_with(&query))
                .collect();
        }
        if !matches!(command, "/model" | "/models") {
            return Vec::new();
        }
        let Ok(models) = self.models.lock() else {
            return Vec::new();
        };
        let query = query.to_lowercase();
        let mut matching: Vec<_> = models
            .iter()
            .filter(|(name, _)| {
                let name = name.to_lowercase();
                query.split_whitespace().all(|word| name.contains(word))
            })
            .collect();
        // Stable, so models of one date keep the order of their names.
        matching.sort_by_key(|(_, model)| Reverse(model.created_at));
        matching.into_iter().map(|(name, _)| name.clone()).collect()
    }

    fn description(&self, command: &str, candidate: &str) -> Option<String> {
        if !matches!(command, "/model" | "/models") {
            return None;
        }
        let Ok(models) = self.models.lock() else {
            return None;
        };
        models
            .get(candidate)
            .map(|pricing| ModelPriceSummary(&pricing.pricing).to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_decimal::Decimal;

    #[test]
    fn autocompact_completes_session_scope() {
        let completion = ModelCompletion::default();
        assert_eq!(
            completion.complete("/autocompact", ""),
            ["global", "model", "session"]
        );
        assert_eq!(completion.complete("/autocompact", "se"), ["session"]);
    }

    fn model(pricing: ModelPricing) -> ModelInfo {
        ModelInfo {
            video: Default::default(),
            image: Default::default(),
            id: String::new(),
            name: None,
            created_at: None,
            context_length: None,
            max_completion_tokens: None,
            capabilities: Default::default(),
            categories: vec![ModelCategory::Chat],
            pricing,
        }
    }

    #[test]
    fn completion_excludes_media_only_models() {
        let completion = ModelCompletion::default();
        completion.extend([
            (
                "openrouter:example/chat".into(),
                model(ModelPricing::default()),
            ),
            (
                "openrouter:example/image".into(),
                ModelInfo {
                    categories: vec![ModelCategory::ImageGeneration],
                    ..model(ModelPricing::default())
                },
            ),
        ]);
        for command in ["/model", "/models"] {
            assert_eq!(
                completion.complete(command, ""),
                ["openrouter:example/chat"]
            );
            assert!(completion.complete(command, "image").is_empty());
        }
    }

    #[test]
    fn pricing_uses_the_resolved_model_id() {
        let completion = ModelCompletion::default();
        completion.extend([(
            "openrouter:example/worker".into(),
            model(ModelPricing {
                prompt: Some(Decimal::new(1, 7)),
                ..Default::default()
            }),
        )]);
        let model = "openrouter:alias,example/worker".parse().unwrap();
        assert_eq!(
            completion.pricing(&model).unwrap().prompt,
            Some(Decimal::new(1, 7))
        );
        assert!(
            completion
                .pricing(&"ollama:worker".parse().unwrap())
                .is_none()
        );
    }

    #[test]
    fn prices_are_displayed_separately_from_model_ids() {
        let completion = ModelCompletion::default();
        let id = "openrouter:example/model";
        completion.extend([(
            id.to_string(),
            model(ModelPricing {
                prompt: Some(Decimal::new(25, 8)),
                completion: Some(Decimal::new(15, 7)),
                ..Default::default()
            }),
        )]);
        assert_eq!(completion.complete("/model", "example"), [id]);
        assert_eq!(
            completion.description("/model", id).as_deref(),
            Some("$0.25/m in, $1.5/m out")
        );
        assert!(completion.description("/other", id).is_none());
        assert!(completion.description("/model", "missing").is_none());
        assert!(completion.complete("/model", "$0.25").is_empty());
    }

    #[test]
    fn model_command_lists_models_matching_the_query() {
        let completion = ModelCompletion::default();
        completion.extend(
            [
                "openrouter:z-ai/GLM-4.6",
                "ollama:qwen3",
                "openrouter:z-ai/glm-4.5",
            ]
            .map(|id| (id.to_string(), model(ModelPricing::default()))),
        );
        assert_eq!(
            completion.complete("/model", "glm"),
            ["openrouter:z-ai/GLM-4.6", "openrouter:z-ai/glm-4.5"]
        );
        assert_eq!(completion.complete("/model", "").len(), 3);
        assert!(completion.complete("/reasoning", "glm").is_empty());
    }

    #[test]
    fn thinking_command_lists_reasoning_levels() {
        let completion = ModelCompletion::default();
        assert_eq!(
            completion.complete("/thinking", ""),
            ["off", "minimal", "low", "medium", "high", "xhigh", "max"]
        );
        assert_eq!(completion.complete("/thinking", "Me"), ["medium"]);
        assert_eq!(completion.complete("/thinking", "x"), ["xhigh"]);
        assert!(completion.complete("/thinking", "z").is_empty());
    }

    #[test]
    fn a_model_matches_when_it_contains_every_word_of_the_query() {
        let completion = ModelCompletion::default();
        completion.extend(
            [
                "anthropic:claude-opus-5-6",
                "ollama:qwen3",
                "openrouter:anthropic/claude-opus-5.5",
                "openrouter:example/optimum-super-5.5",
                "openrouter:z-ai/GLM-4.6",
            ]
            .map(|id| (id.to_string(), model(ModelPricing::default()))),
        );
        for (query, expected) in [
            (
                "OPUS",
                vec![
                    "anthropic:claude-opus-5-6",
                    "openrouter:anthropic/claude-opus-5.5",
                ],
            ),
            ("glm", vec!["openrouter:z-ai/GLM-4.6"]),
            (
                "  5.5   opus ",
                vec!["openrouter:anthropic/claude-opus-5.5"],
            ),
            (
                "opus opus",
                vec![
                    "anthropic:claude-opus-5-6",
                    "openrouter:anthropic/claude-opus-5.5",
                ],
            ),
            ("anthropic:", vec!["anthropic:claude-opus-5-6"]),
            ("ollama:qwen3", vec!["ollama:qwen3"]),
            ("openrouter:z", vec!["openrouter:z-ai/GLM-4.6"]),
            ("z-ai/glm", vec!["openrouter:z-ai/GLM-4.6"]),
            // Letters in order are not enough, and no character is special.
            ("cld", vec![]),
            ("^openrouter", vec![]),
            ("!opus", vec![]),
            ("opus glm", vec![]),
            ("missing", vec![]),
        ] {
            let mut matching = completion.complete("/model", query);
            matching.sort();
            assert_eq!(matching, expected, "{query}");
        }
    }

    #[test]
    fn model_query_requires_contiguous_words() {
        let completion = ModelCompletion::default();
        completion.extend(
            [
                "openrouter:anthropic/claude-opus-5.5",
                "openrouter:anthropic/claude-opus-5.4",
                "openrouter:example/optimum-super-5.5",
                "openrouter:example/opus-5-extra-5",
            ]
            .map(|id| (id.to_string(), model(ModelPricing::default()))),
        );
        for command in ["/model", "/models"] {
            assert_eq!(
                completion.complete(command, "opus"),
                [
                    "openrouter:anthropic/claude-opus-5.4",
                    "openrouter:anthropic/claude-opus-5.5",
                    "openrouter:example/opus-5-extra-5",
                ]
            );
            for query in ["opus 5.5", "OPUS 5.5", "5.5 opus", "  opus  5.5  "] {
                assert_eq!(
                    completion.complete(command, query),
                    ["openrouter:anthropic/claude-opus-5.5"]
                );
            }
        }
    }

    #[test]
    fn query_matches_words_across_separators() {
        let completion = ModelCompletion::default();
        completion.extend(
            [
                "openrouter:z-ai/glm-4.5",
                "openrouter:z-ai/glm-5.3",
                "openrouter:z-ai/glm-5.3-air",
            ]
            .map(|id| (id.to_string(), model(ModelPricing::default()))),
        );
        assert_eq!(
            completion.complete("/model", "glm 5.3"),
            ["openrouter:z-ai/glm-5.3", "openrouter:z-ai/glm-5.3-air"]
        );
    }
    #[test]
    fn completions_sort_newest_first_even_when_filtering_and_put_unknown_dates_last() {
        use chrono::DateTime;
        let completion = ModelCompletion::default();
        completion.extend(
            [
                ("provider:example/model", Some(100)),
                ("provider:example/model-new", Some(300)),
                ("provider:example/unknown", None),
                ("provider:example/middle", Some(200)),
            ]
            .map(|(id, date)| {
                let mut info = model(ModelPricing::default());
                info.created_at = date.and_then(|date| DateTime::from_timestamp(date, 0));
                (id.to_owned(), info)
            }),
        );
        for command in ["/model", "/models"] {
            for query in ["", "example"] {
                assert_eq!(
                    completion.complete(command, query),
                    [
                        "provider:example/model-new",
                        "provider:example/middle",
                        "provider:example/model",
                        "provider:example/unknown",
                    ]
                );
            }
        }
    }
}
