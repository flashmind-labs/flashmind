//! Session selections, saved before they are acknowledged and applied between turns.

#![allow(clippy::await_holding_invalid_type, reason = "one change at a time")]

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use agent_client_protocol::{
    Error,
    v1::schema::{SessionConfigOption, SessionConfigOptionCategory, SessionConfigSelectOption},
};
use flashmind_core::{Agent, AgentManager};
use flashmind_memory::session::SessionStore;
use flashmind_types::{LlmProvider, Model, ModelCapabilities, ModelPricing, ReasoningLevel};
use tokio::time::timeout;

use super::{
    open::{Opened, Opener},
    server::failed,
    usage::Meter,
};
use crate::config::AutoCompactSettings;
use crate::lock;
use crate::provider::fetch_pricing;

type AsyncMutex<T> = tokio::sync::Mutex<T>;
const CATALOG_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_MODELS: usize = 500;

struct Selection {
    model: Model,
    provider: Arc<dyn LlmProvider>,
    config_version: u64,
    pricing: ModelPricing,
    capabilities: ModelCapabilities,
    context_window: Option<u32>,
    options: Vec<SessionConfigSelectOption>,
}

/// Locks serialize durable selections so an older save cannot replace a newer one.
pub(super) struct Settings {
    level: AsyncMutex<ReasoningLevel>,
    images: AtomicBool,
    /// What `/autocompact` set for this session. It outranks the config.
    auto_compact: Mutex<Option<AutoCompactSettings>>,
    applied_version: AtomicU64,
    selected: AsyncMutex<Selection>,
    /// Where the session is saved.
    pub(super) store: SessionStore,
    key: String,
    opener: Arc<dyn Opener>,
}

impl Settings {
    pub(super) async fn new(opened: &Opened, opener: Arc<dyn Opener>) -> Self {
        let model = opened.agent.llm().model.clone();
        let provider = opened.agent.provider_arc().clone();
        let options = model_options(&model, &provider).await;
        Self {
            level: AsyncMutex::new(opened.agent.llm().reasoning),
            images: AtomicBool::new(opened.agent.capabilities().images),
            auto_compact: Mutex::default(),
            applied_version: AtomicU64::new(opened.config_version),
            selected: AsyncMutex::new(Selection {
                model,
                provider,
                config_version: opened.config_version,
                options,
                pricing: ModelPricing::default(),
                capabilities: opened.agent.capabilities(),
                context_window: Some(opened.agent.context_window()),
            }),
            store: opened.saved.store.clone(),
            key: opened.key.clone(),
            opener,
        }
    }

    pub(super) async fn options(&self) -> Vec<SessionConfigOption> {
        let mut options = thought_options(*self.level.lock().await);
        let selected = self.selected.lock().await;
        options.push(
            SessionConfigOption::select(
                "model",
                "Model",
                selected.model.to_string(),
                selected.options.clone(),
            )
            .category(SessionConfigOptionCategory::Model),
        );
        options
    }

    pub(super) async fn set(&self, level: ReasoningLevel) -> Result<(), Error> {
        let mut current = self.level.lock().await;
        self.store
            .update_reasoning(&self.key, level)
            .await
            .map_err(|error| failed("could not save the thinking level", &error))?;
        *current = level;
        Ok(())
    }

    pub(super) async fn select_model(&self, value: &str) -> Result<(), Error> {
        let model: Model = value
            .parse()
            .map_err(|_| Error::invalid_params().data("expected provider:model"))?;
        if model.name().is_empty() || value.chars().any(char::is_control) {
            return Err(Error::invalid_params().data("expected provider:model"));
        }
        let mut selected = self.selected.lock().await;
        let config_version = self.opener.config_version();
        let config_changed = selected.config_version != config_version;
        if selected.model == model && !config_changed {
            return Ok(());
        }
        let provider = if model.provider == selected.model.provider && !config_changed {
            selected.provider.clone()
        } else {
            self.opener
                .provider(&model)
                .map_err(|error| failed("could not switch provider", &error))?
        };
        let (pricing, capabilities, context_window) = timeout(CATALOG_TIMEOUT, async {
            tokio::join!(
                fetch_pricing(&provider, &model),
                provider.capabilities(&model),
                provider.context_window(&model)
            )
        })
        .await
        .map_err(|_| Error::internal_error().data("the model's metadata timed out"))?;
        let options = model_options(&model, &provider).await;
        self.persist_model(&model)
            .await
            .map_err(|error| failed("could not save the model", &error))?;
        *selected = Selection {
            model,
            provider,
            config_version,
            pricing,
            options,
            capabilities,
            context_window,
        };
        Ok(())
    }

    /// The running call keeps its model; the next turn uses the latest selection.
    pub(super) async fn apply(&self, opened: &mut Opened) {
        let previous_version = self.applied_version.load(Ordering::Relaxed);
        self.apply_to(
            &mut opened.agent,
            &mut opened.meter,
            opened.subagents.as_deref(),
        )
        .await;
        if self.applied_version.load(Ordering::Relaxed) != previous_version
            && let Some(titles) = self.opener.titles()
        {
            opened.titles = titles;
        }
    }

    /// Puts the latest selection on `agent`, between turns or before a
    /// retry. Says whether the model changed.
    pub(super) async fn apply_to(
        &self,
        agent: &mut Agent,
        meter: &mut Meter,
        subagents: Option<&AgentManager>,
    ) -> bool {
        let mut selected = self.selected.lock().await;
        let config_version = self.opener.config_version();
        if selected.config_version != config_version {
            match self.opener.provider(&selected.model) {
                Ok(provider) => selected.provider = provider,
                Err(error) => {
                    tracing::warn!(
                        model = %selected.model,
                        "keeping previous provider after config reload: {error:#}"
                    );
                }
            }
            selected.config_version = config_version;
        }
        let switched = agent.llm().model != selected.model;
        let reconfigured = self.applied_version.load(Ordering::Relaxed) != selected.config_version;
        if switched {
            agent.set_provider(selected.provider.clone());
            agent.llm_mut().model = selected.model.clone();
            agent.apply_features(selected.capabilities, selected.context_window);
            self.images
                .store(selected.capabilities.images, Ordering::Relaxed);
            self.configure_model(agent);
            meter.switch_model(selected.model.clone(), selected.pricing.clone());
            self.applied_version
                .store(selected.config_version, Ordering::Relaxed);
        } else if reconfigured {
            agent.set_provider(selected.provider.clone());
            self.configure_model(agent);
            self.applied_version
                .store(selected.config_version, Ordering::Relaxed);
        }
        if (switched || reconfigured)
            && let Some(subagents) = subagents
        {
            subagents.set_provider(selected.provider.clone());
            if reconfigured {
                let mut updated = vec![selected.model.provider.clone()];
                for handle in subagents.conversations() {
                    let child_model = handle.model();
                    if !updated.contains(&child_model.provider) {
                        updated.push(child_model.provider.clone());
                        if let Ok(provider) = self.opener.provider(&child_model) {
                            subagents.set_provider(provider);
                        }
                    }
                }
            }
        }
        agent.llm_mut().reasoning = *self.level.lock().await;
        switched
    }

    /// Sets when `agent` compacts, for the rest of the session.
    pub(super) fn set_auto_compact(&self, agent: &mut Agent, choice: AutoCompactSettings) {
        *lock(&self.auto_compact) = Some(choice);
        agent.set_auto_compact(choice.enabled);
        agent.set_compact_at_tokens(choice.tokens);
    }

    /// Puts the config's rules for the agent's model on it, except those the
    /// session chose itself.
    fn configure_model(&self, agent: &mut Agent) {
        self.opener.configure_model(agent);
        let choice = *lock(&self.auto_compact);
        if let Some(choice) = choice {
            self.set_auto_compact(agent, choice);
        }
    }

    pub(super) fn images(&self) -> bool {
        self.images.load(Ordering::Relaxed)
    }

    pub(super) async fn save_model(&self) -> anyhow::Result<()> {
        let selected = self.selected.lock().await;
        self.persist_model(&selected.model).await
    }

    async fn persist_model(&self, model: &Model) -> anyhow::Result<()> {
        self.store.update_model(&self.key, model).await
    }
}

async fn model_options(
    model: &Model,
    provider: &Arc<dyn LlmProvider>,
) -> Vec<SessionConfigSelectOption> {
    let mut options = vec![SessionConfigSelectOption::new(
        model.to_string(),
        model.to_string(),
    )];
    let providers = Arc::new([(model.provider.clone(), provider.clone())].into());
    if let Ok(models) = flashmind_tools::list_models::list_models(
        &providers,
        Some(flashmind_types::ModelCategory::Chat),
        None,
        None,
    )
    .await
    {
        for item in models.into_iter().take(MAX_MODELS - 1) {
            let id = item.id;
            if id != model.to_string() {
                options.push(SessionConfigSelectOption::new(
                    id.clone(),
                    item.name.unwrap_or(id),
                ));
            }
        }
    }
    options
}

pub(super) fn parse_level(value: &str) -> Result<ReasoningLevel, Error> {
    value.parse().map_err(|_| {
        Error::invalid_params().data("expected off, minimal, low, medium, high, xhigh or max")
    })
}

fn thought_options(level: ReasoningLevel) -> Vec<SessionConfigOption> {
    let options = <ReasoningLevel as strum::VariantArray>::VARIANTS
        .iter()
        .map(|level| SessionConfigSelectOption::new(level.to_string(), level.label()))
        .collect::<Vec<_>>();
    vec![
        SessionConfigOption::select(
            "thought_level",
            "Thinking level",
            level.to_string(),
            options,
        )
        .category(SessionConfigOptionCategory::ThoughtLevel),
    ]
}
