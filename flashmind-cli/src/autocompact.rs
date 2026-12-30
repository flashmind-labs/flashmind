//! Argument parsing for the `/autocompact` command.

use flashmind_core::Agent;
use flashmind_types::Model;
use toml_edit::{DocumentMut, Item, KeyMut, value};

use crate::config::{AutoCompactSettings, Config, expand_inline_table};

/// What `/autocompact` was asked to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AutoCompactArg {
    /// Show the current setting.
    Show,
    /// Compact automatically.
    On,
    /// Never compact before the context window overflows.
    Off,
    /// Drop the token limit and use the model's default trigger.
    Default,
    /// Compact once the prompt passes this many tokens.
    Tokens(u32),
    /// Remove the current model's override.
    Inherit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scope {
    Global,
    Model,
    Session,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AutoCompactCommand {
    scope: Scope,
    arg: AutoCompactArg,
}

pub(crate) const USAGE: &str = "  Usage: /autocompact [global|model|session] [on|off|auto|<tokens>]\n  /autocompact model|session inherit removes the override.";

impl AutoCompactCommand {
    pub(crate) fn parse(input: &str) -> Option<Self> {
        let mut words = input.split_whitespace();
        let first = words.next().unwrap_or("");
        let (scope, action) = if first.eq_ignore_ascii_case("global") {
            (Scope::Global, words.next().unwrap_or(""))
        } else if first.eq_ignore_ascii_case("session") {
            (Scope::Session, words.next().unwrap_or(""))
        } else if first.eq_ignore_ascii_case("model") {
            (Scope::Model, words.next().unwrap_or(""))
        } else {
            (Scope::Global, first)
        };
        if words.next().is_some() {
            return None;
        }
        let arg = AutoCompactArg::parse(action)?;
        if arg == AutoCompactArg::Inherit && scope == Scope::Global {
            return None;
        }
        Some(Self { scope, arg })
    }

    pub(crate) fn should_save(self) -> bool {
        self.is_change() && self.scope != Scope::Session
    }

    pub(crate) fn is_change(self) -> bool {
        self.arg != AutoCompactArg::Show
    }

    pub(crate) fn apply(self, config: &mut Config, model: &Model) {
        if !self.is_change() {
            return;
        }
        match self.scope {
            Scope::Session => {
                if self.arg == AutoCompactArg::Inherit {
                    config.session_auto_compact = None;
                } else {
                    let mut settings = config
                        .session_auto_compact
                        .unwrap_or_else(|| config.auto_compact_for(model));
                    self.arg.apply(&mut settings);
                    config.session_auto_compact = Some(settings);
                }
            }
            Scope::Global => {
                let mut settings = config.global_auto_compact();
                self.arg.apply(&mut settings);
                config.autocompact = Some(settings);
                config.auto_compact = None;
                config.auto_compact_tokens = None;
            }
            Scope::Model => {
                if self.arg == AutoCompactArg::Inherit {
                    config.auto_compact_models.remove(model);
                } else {
                    let mut settings = config.auto_compact_for(model);
                    self.arg.apply(&mut settings);
                    config.auto_compact_models.insert(model.clone(), settings);
                }
            }
        }
    }

    pub(crate) fn save(self, doc: &mut DocumentMut, config: &Config, model: &Model) {
        if !self.is_change() {
            return;
        }
        match self.scope {
            Scope::Session => return,
            Scope::Global => {
                let settings = config.global_auto_compact();
                doc.remove("auto_compact");
                doc.remove("auto_compact_tokens");
                write_rule(&mut doc["autocompact"], "enable", settings);
                if let Some((key, item)) = doc.as_table_mut().get_key_value_mut("autocompact") {
                    expand_tables(key, item);
                }
            }
            Scope::Model => {
                let key = model.to_string();
                if let Some(settings) = config.auto_compact_models.get(model) {
                    let rule = &mut doc["auto_compact_models"][&key];
                    write_rule(rule, "enabled", *settings);
                } else if let Some(table) = doc
                    .get_mut("auto_compact_models")
                    .and_then(Item::as_table_like_mut)
                {
                    table.remove(&key);
                }
            }
        }
        if let Some((key, models)) = doc.as_table_mut().get_key_value_mut("auto_compact_models") {
            expand_tables(key, models);
            if let Some(table) = models.as_table_mut()
                && table.decor().prefix().is_none()
                && table.decor().suffix().is_none()
            {
                table.set_implicit(true);
            }
        }
    }

    pub(crate) fn describe(self, config: &Config, model: &Model) -> String {
        let (scope, settings) = match self.scope {
            Scope::Session => (
                "session".to_string(),
                config
                    .session_auto_compact
                    .unwrap_or_else(|| config.auto_compact_for(model)),
            ),
            Scope::Global => ("global".to_string(), config.global_auto_compact()),
            Scope::Model => {
                let source = if config.auto_compact_models.contains_key(model) {
                    format!("{model}")
                } else {
                    format!("{model}, using global rule")
                };
                (source, config.auto_compact_for(model))
            }
        };
        let rule = if !settings.enabled {
            "off".to_string()
        } else if let Some(tokens) = settings.tokens {
            format!("at {tokens} tokens, capped by the model's default trigger")
        } else {
            "model default".to_string()
        };
        format!("  Auto-compact ({scope}): {rule}")
    }
}

/// Put `settings` in `rule`. The file may spell the switch `enable` or
/// `enabled`, and one table with both does not load: `switch` is for a new one.
fn write_rule(rule: &mut Item, switch: &str, settings: AutoCompactSettings) {
    let switch = ["enable", "enabled"]
        .into_iter()
        .find(|name| rule.get(name).is_some())
        .unwrap_or(switch);
    rule[switch] = value(settings.enabled);
    if let Some(tokens) = settings.tokens {
        rule["tokens"] = value(i64::from(tokens));
    } else if let Some(table) = rule.as_table_like_mut() {
        table.remove("tokens");
    }
}

fn expand_tables(mut key: KeyMut<'_>, item: &mut Item) {
    expand_inline_table(&mut key, item);
    if let Some(table) = item.as_table_mut() {
        for (key, child) in table.iter_mut() {
            expand_tables(key, child);
        }
    }
}

impl AutoCompactArg {
    fn parse(input: &str) -> Option<Self> {
        let input = input.trim().to_ascii_lowercase();
        match input.as_str() {
            "" => Some(Self::Show),
            "on" => Some(Self::On),
            "off" => Some(Self::Off),
            "default" | "reset" | "auto" => Some(Self::Default),
            "inherit" => Some(Self::Inherit),
            _ => parse_tokens(&input).map(Self::Tokens),
        }
    }

    fn apply(self, settings: &mut AutoCompactSettings) {
        match self {
            Self::Show | Self::Inherit => {}
            Self::On => settings.enabled = true,
            Self::Off => settings.enabled = false,
            Self::Default => {
                *settings = AutoCompactSettings::default();
            }
            Self::Tokens(tokens) => {
                settings.enabled = true;
                settings.tokens = Some(tokens);
            }
        }
    }
}

/// Restore the active model's rule after a model or config change.
pub(crate) fn apply_settings(agent: &mut Agent, config: &Config) {
    let settings = config
        .session_auto_compact
        .unwrap_or_else(|| config.auto_compact_for(&agent.llm().model));
    agent.set_auto_compact(settings.enabled);
    agent.set_compact_at_tokens(settings.tokens);
}

pub(crate) fn describe(agent: &Agent, config: &Config) -> String {
    let scope = if agent.compaction_override().is_some() {
        "FLASHMIND_AUTOCOMPACT"
    } else if config.session_auto_compact.is_some() {
        "session override"
    } else if config.auto_compact_models.contains_key(&agent.llm().model) {
        "model override"
    } else {
        "global rule"
    };
    if !agent.auto_compact() {
        return format!("  Auto-compact: off ({scope})");
    }
    let trigger = agent.compaction_trigger_tokens();
    let window = agent.context_window();
    let source = match agent.compact_at_tokens() {
        Some(limit) if limit > trigger => {
            format!(" (limit {limit} is past the model default, so the default applies)")
        }
        Some(_) => String::new(),
        None => " (default)".into(),
    };
    format!("  Auto-compact: at {trigger} of {window} tokens{source} ({scope})")
}

fn parse_tokens(input: &str) -> Option<u32> {
    let (digits, scale) = match input.strip_suffix('k') {
        Some(digits) => (digits, 1_000),
        None => (input, 1),
    };
    let digits = digits.replace(['_', ','], "");
    let tokens = digits.parse::<u32>().ok()?.checked_mul(scale)?;
    (tokens > 0).then_some(tokens)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use async_trait::async_trait;
    use flashmind_core::CompactionOverride;
    use flashmind_types::{CompletionRequest, CompletionStream, LlmProvider, Provider};

    use super::*;

    #[test]
    fn changing_legacy_config_migrates_global_settings_without_losing_the_limit() {
        let mut doc: DocumentMut = "auto_compact = false\nauto_compact_tokens = 300000\n"
            .parse()
            .unwrap();
        let mut config: Config = toml::from_str(&doc.to_string()).unwrap();
        let model = "venice:example".parse().unwrap();
        change(&mut config, &mut doc, &model, "on");
        assert_eq!(
            config.global_auto_compact(),
            AutoCompactSettings {
                enabled: true,
                tokens: Some(300000)
            }
        );
        assert!(doc.get("auto_compact").is_none());
        assert!(doc.get("auto_compact_tokens").is_none());
        assert_eq!(doc["autocompact"]["enable"].as_bool(), Some(true));
        assert_eq!(doc["autocompact"]["tokens"].as_integer(), Some(300000));
    }

    #[test]
    fn a_change_keeps_the_spelling_of_the_file() {
        let model = "ollama:example".parse().unwrap();
        for spelling in ["enable", "enabled"] {
            let mut doc: DocumentMut = format!(
                "[autocompact]\n{spelling} = true\n\n\
                 [auto_compact_models.\"ollama:example\"]\n{spelling} = true\n"
            )
            .parse()
            .unwrap();
            let mut config: Config = toml::from_str(&doc.to_string()).unwrap();
            change(&mut config, &mut doc, &model, "global 80k");
            change(&mut config, &mut doc, &model, "model off");
            assert_eq!(config.global_auto_compact().tokens, Some(80_000));
            assert!(!config.auto_compact_for(&model).enabled);
        }
    }

    #[test]
    fn session_override_is_temporary_and_can_be_inherited() {
        let mut config = Config::default();
        let model = "ollama:example".parse().unwrap();
        let command = AutoCompactCommand::parse("session 500k").unwrap();
        command.apply(&mut config, &model);
        assert_eq!(config.session_auto_compact.unwrap().tokens, Some(500_000));
        assert!(!command.should_save());
        assert_eq!(config.auto_compact_for(&model).tokens, None);
        let serialized = toml::to_string(&config).unwrap();
        let restored: Config = toml::from_str(&serialized).unwrap();
        assert_eq!(restored.session_auto_compact, None);
        AutoCompactCommand::parse("session inherit")
            .unwrap()
            .apply(&mut config, &model);
        assert_eq!(config.session_auto_compact, None);
    }

    #[test]
    fn parses_words_and_token_counts() {
        assert_eq!(AutoCompactArg::parse(""), Some(AutoCompactArg::Show));
        assert_eq!(AutoCompactArg::parse(" OFF "), Some(AutoCompactArg::Off));
        assert_eq!(
            AutoCompactArg::parse("reset"),
            Some(AutoCompactArg::Default)
        );
        assert_eq!(
            AutoCompactArg::parse("80k"),
            Some(AutoCompactArg::Tokens(80_000))
        );
        assert_eq!(
            AutoCompactArg::parse("120_000"),
            Some(AutoCompactArg::Tokens(120_000))
        );
        assert_eq!(AutoCompactArg::parse("0"), None);
        assert_eq!(AutoCompactArg::parse("lots"), None);
        assert_eq!(AutoCompactArg::parse("9999999k"), None);
    }

    #[test]
    fn saving_keeps_comments_and_tables() {
        let mut doc: DocumentMut =
            "# a comment\nmodel = \"ollama:example\"\n\n[openrouter.routing]\nzdr = true\n"
                .parse()
                .unwrap();
        let mut config: Config = toml::from_str(&doc.to_string()).unwrap();
        let model = "ollama:example".parse().unwrap();
        change(&mut config, &mut doc, &model, "80k");
        assert_eq!(config.global_auto_compact().tokens, Some(80_000));
        assert!(doc.to_string().contains("[autocompact]"));
        assert!(doc.to_string().contains("enable = true"));
        assert!(doc.to_string().starts_with("# a comment\n"));
        assert_eq!(config.openrouter.routing.as_ref().unwrap().zdr, Some(true));
        change(&mut config, &mut doc, &model, "auto");
        change(&mut config, &mut doc, &model, "off");
        assert!(!config.global_auto_compact().enabled);
        assert_eq!(config.global_auto_compact().tokens, None);
    }

    #[test]
    fn parses_scopes_and_requires_model_scope_for_inherit() {
        for input in ["80k", "global 80k", " GLOBAL 80K "] {
            assert_eq!(
                AutoCompactCommand::parse(input),
                Some(AutoCompactCommand {
                    scope: Scope::Global,
                    arg: AutoCompactArg::Tokens(80_000),
                })
            );
        }
        assert_eq!(
            AutoCompactCommand::parse("model inherit"),
            Some(AutoCompactCommand {
                scope: Scope::Model,
                arg: AutoCompactArg::Inherit,
            })
        );
        for input in [
            "inherit",
            "global inherit",
            "model 0",
            "model on extra",
            "on off",
        ] {
            assert_eq!(AutoCompactCommand::parse(input), None, "{input}");
        }
    }

    fn change(config: &mut Config, doc: &mut DocumentMut, model: &Model, input: &str) {
        let command = AutoCompactCommand::parse(input).unwrap();
        command.apply(config, model);
        command.save(doc, config, model);
        let restored: Config = toml::from_str(&doc.to_string()).unwrap();
        assert_eq!(config.global_auto_compact(), restored.global_auto_compact());
        assert_eq!(config.auto_compact_models, restored.auto_compact_models);
    }

    #[test]
    fn model_rules_survive_global_changes_and_can_return_to_inheritance() {
        let model: Model = "openrouter:example/model".parse().unwrap();
        let other: Model = "ollama:example".parse().unwrap();
        let mut doc: DocumentMut = "# settings\n[openrouter.routing]\nzdr = true\n"
            .parse()
            .unwrap();
        let mut config: Config = toml::from_str(&doc.to_string()).unwrap();
        assert_eq!(
            config.auto_compact_for(&model),
            AutoCompactSettings::default()
        );

        change(&mut config, &mut doc, &model, "global 80k");
        change(&mut config, &mut doc, &model, "model 120k");
        change(&mut config, &mut doc, &model, "global off");
        assert_eq!(
            config.auto_compact_for(&model),
            AutoCompactSettings {
                enabled: true,
                tokens: Some(120_000)
            }
        );
        assert!(!config.auto_compact_for(&other).enabled);

        change(&mut config, &mut doc, &model, "model off");
        change(&mut config, &mut doc, &model, "model on");
        assert_eq!(config.auto_compact_for(&model).tokens, Some(120_000));
        change(&mut config, &mut doc, &model, "model auto");
        assert_eq!(
            config.auto_compact_for(&model),
            AutoCompactSettings::default()
        );
        change(&mut config, &mut doc, &model, "model inherit");
        assert_eq!(
            config.auto_compact_for(&model),
            config.global_auto_compact()
        );
        assert!(!config.auto_compact_models.contains_key(&model));
        assert!(doc.to_string().contains("# settings\n"));
        assert_eq!(config.openrouter.routing.unwrap().zdr, Some(true));
    }

    #[test]
    fn model_toggles_keep_the_inherited_limit_and_show_does_not_create_overrides() {
        let model: Model = "ollama:example".parse().unwrap();
        let mut doc: DocumentMut = "auto_compact_tokens = 80000\n".parse().unwrap();
        let mut config: Config = toml::from_str(&doc.to_string()).unwrap();
        let original = doc.to_string();
        change(&mut config, &mut doc, &model, "model");
        assert_eq!(doc.to_string(), original);
        assert!(config.auto_compact_models.is_empty());
        change(&mut config, &mut doc, &model, "model off");
        change(&mut config, &mut doc, &model, "model on");
        assert_eq!(config.auto_compact_for(&model).tokens, Some(80_000));
    }

    #[test]
    fn model_edits_write_separate_toml_sections() {
        let model: Model = "ollama:example".parse().unwrap();
        let other: Model = "openrouter:example/model".parse().unwrap();
        let mut doc = DocumentMut::new();
        let mut config = Config::default();
        change(&mut config, &mut doc, &model, "model 80k");
        change(&mut config, &mut doc, &other, "model 120k");
        assert_eq!(
            doc.to_string(),
            "[auto_compact_models.\"ollama:example\"]\nenabled = true\ntokens = 80000\n\n\
             [auto_compact_models.\"openrouter:example/model\"]\nenabled = true\ntokens = 120000\n"
        );
    }

    #[test]
    fn config_edits_expand_inline_model_tables_and_preserve_other_models() {
        let model: Model = "ollama:example".parse().unwrap();
        let other: Model = "openrouter:example/model".parse().unwrap();
        let mut doc: DocumentMut = r#"# settings
auto_compact_models = { "ollama:example" = { tokens = 80000 }, "openrouter:example/model" = { enabled = false } } # model rules

[openrouter.routing]
zdr = true # routing comment
"#.parse().unwrap();
        let mut config: Config = toml::from_str(&doc.to_string()).unwrap();
        change(&mut config, &mut doc, &model, "global 100k");
        let saved = doc.to_string();
        assert!(saved.contains("[auto_compact_models.\"ollama:example\"]\ntokens = 80000\n"));
        assert!(
            saved.contains("[auto_compact_models.\"openrouter:example/model\"]\nenabled = false\n")
        );
        assert!(!saved.contains("auto_compact_models = {"));
        assert!(saved.contains("# settings\n"));
        assert!(saved.contains("# model rules\n"));
        assert!(saved.contains("[openrouter.routing]\nzdr = true # routing comment\n"));
        change(&mut config, &mut doc, &model, "model auto");
        assert!(!config.auto_compact_for(&other).enabled);
        change(&mut config, &mut doc, &model, "model inherit");
        assert!(!config.auto_compact_for(&other).enabled);
    }

    fn precedence_config() -> Config {
        toml::from_str(
            r#"
            auto_compact = false
            auto_compact_tokens = 80000
            [auto_compact_models."ollama:example"]
            enabled = true
            tokens = 60000
        "#,
        )
        .unwrap()
    }

    fn agent_with(rule: Option<CompactionOverride>, model: &str, window: u32) -> Agent {
        let mut agent = Agent::builder(Arc::new(UnusedProvider))
            .compaction_override(rule)
            .build_sync();
        agent.llm_mut().model = model.parse().unwrap();
        agent.apply_features(Default::default(), Some(window));
        apply_settings(&mut agent, &precedence_config());
        agent
    }

    #[test]
    fn unset_leaves_the_config_in_charge() {
        let ruled = agent_with(None, "ollama:example", 1_000_000);
        assert!(ruled.auto_compact());
        assert_eq!(ruled.compaction_trigger_tokens(), 60_000);
        let global = agent_with(None, "ollama:other", 1_000_000);
        assert!(!global.auto_compact());
        assert_eq!(global.compaction_trigger_tokens(), 80_000);
    }

    #[test]
    fn the_variable_beats_the_global_setting_and_model_rules() {
        for model in ["ollama:example", "ollama:other"] {
            let tokens = agent_with(Some(CompactionOverride::Tokens(300_000)), model, 1_000_000);
            assert!(tokens.auto_compact(), "{model}");
            assert_eq!(tokens.compaction_trigger_tokens(), 300_000, "{model}");
            let percent = agent_with(Some(CompactionOverride::Percent(70)), model, 1_000_000);
            assert!(percent.auto_compact(), "{model}");
            assert_eq!(percent.compaction_trigger_tokens(), 700_000, "{model}");
            let off = agent_with(Some(CompactionOverride::Off), model, 1_000_000);
            assert!(!off.auto_compact(), "{model}");
        }
    }

    #[test]
    fn reads_the_variable_without_failing_on_bad_values() {
        use crate::config::compaction_override_from as read;
        assert_eq!(read(None), None);
        assert_eq!(read(Some("")), None);
        assert_eq!(read(Some("off")), Some(CompactionOverride::Off));
        assert_eq!(read(Some("70%")), Some(CompactionOverride::Percent(70)));
        assert_eq!(
            read(Some("300000")),
            Some(CompactionOverride::Tokens(300_000))
        );
        assert_eq!(read(Some("lots")), None);
        assert_eq!(read(Some("150%")), None);
    }

    struct UnusedProvider;

    #[async_trait]
    impl LlmProvider for UnusedProvider {
        fn name(&self) -> &str {
            "unused"
        }

        fn provider(&self) -> Provider {
            Provider::Ollama
        }

        fn complete(&self, _request: CompletionRequest) -> CompletionStream {
            Box::pin(futures_util::stream::empty())
        }
    }

    #[test]
    fn changing_models_restores_each_rule_without_carrying_over_the_last_limit() {
        let mut agent = Agent::builder(Arc::new(UnusedProvider)).build_sync();
        let config: Config = toml::from_str(
            r#"
            auto_compact = false
            auto_compact_tokens = 80000
            [auto_compact_models."ollama:example"]
            tokens = 120000
            [auto_compact_models."openrouter:example/model"]
            enabled = true
        "#,
        )
        .unwrap();
        for (model, expected) in [
            (
                "ollama:example",
                AutoCompactSettings {
                    enabled: true,
                    tokens: Some(120_000),
                },
            ),
            ("openrouter:example/model", AutoCompactSettings::default()),
            (
                "ollama:other",
                AutoCompactSettings {
                    enabled: false,
                    tokens: Some(80_000),
                },
            ),
        ] {
            agent.llm_mut().model = model.parse().unwrap();
            apply_settings(&mut agent, &config);
            assert_eq!(agent.auto_compact(), expected.enabled);
            assert_eq!(agent.compact_at_tokens(), expected.tokens);
        }
    }
}
