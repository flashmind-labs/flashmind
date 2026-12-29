//! Opening the flsh session behind an ACP session.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use flashmind_core::{Agent, AgentManager, Conversation};
use flashmind_memory::session::{SessionStore, SessionWriter};
use flashmind_skills::{Skill, SkillProvider};
use flashmind_tools::ToolSync;
use flashmind_tools::background::Jobs;
use flashmind_types::{LlmProvider, Model, ModelPricing};

use super::system::SystemInstructions;
use super::usage::Meter;

use crate::config::LiveConfig;
use crate::provider::fetch_pricing;
use crate::session::{
    ChildSaver, load_session, new_conversation, new_session_key, open_session_store_for,
};
use crate::session_title::TitleWriter;
use crate::{Cli, Startup, start_session};

/// Where a session's turns are saved, so `flsh resume` can pick it up.
pub(crate) struct Saved {
    pub store: SessionStore,
    pub writer: Option<Arc<SessionWriter>>,
}

impl Saved {
    pub(super) fn new(store: SessionStore, key: &str) -> Result<Self> {
        let writer = store.claim_writer(key)?;
        Ok(Self {
            store,
            writer: writer.map(Arc::new),
        })
    }
}

/// A flsh session ready for prompts.
pub(crate) struct Opened {
    /// The flsh session key, which is also the ACP session id.
    pub key: String,
    /// Configuration version this session was opened with.
    pub config_version: u64,
    pub agent: Agent,
    pub conversation: Conversation,
    pub system_instructions: SystemInstructions,
    pub saved: Saved,
    /// Delegated agents, whose results go to the conversation.
    pub subagents: Option<Arc<AgentManager>>,
    pub tool_sync: Option<Arc<ToolSync>>,
    /// The background jobs of the session's `exec` tool.
    pub jobs: Option<Jobs>,
    /// Commands that wait for the user.
    pub questions: Option<crate::command_rules::Questions>,
    /// The session's context use and cost.
    pub meter: Meter,
    /// The saved title of a resumed session.
    pub title: Option<String>,
    /// Writes the title of a session that has none.
    pub titles: TitleWriter,
    /// The skills a prompt can start with, as `/name`.
    pub skills: Vec<Skill>,
    /// What to tell the user about the config and its MCP servers.
    pub notices: Vec<String>,
}

/// How long the model's features and its price may take to arrive before the
/// session opens without them.
const METADATA_TIMEOUT: Duration = Duration::from_secs(15);

/// Opens flsh sessions; tests open them over a stub model.
#[async_trait]
pub(crate) trait Opener: Send + Sync + 'static {
    /// Current configuration version, refreshing from disk when file-backed.
    fn config_version(&self) -> u64 {
        0
    }

    /// A new session working in `cwd`, or the saved session `resume`.
    /// Without `subagents` the model gets no tools that spawn agents.
    async fn open(&self, cwd: &Path, resume: Option<&str>, subagents: bool) -> Result<Opened>;

    /// Builds a provider when a running session switches models or reloads config.
    fn provider(&self, _model: &Model) -> Result<Arc<dyn LlmProvider>> {
        anyhow::bail!("this session cannot switch providers")
    }

    fn configure_model(&self, _agent: &mut Agent) {}

    fn titles(&self) -> Option<TitleWriter> {
        None
    }
}

/// Opens sessions as `flsh` does: the configured model, every tool, and
/// the default system prompt with the project's instructions.
pub(crate) struct FlshOpener {
    pub cli: Cli,
    pub config: LiveConfig,
    pub titles: TitleWriter,
    #[cfg(test)]
    pub store: Option<SessionStore>,
}

impl FlshOpener {
    pub(crate) fn new(cli: Cli, config: LiveConfig, titles: TitleWriter) -> Self {
        Self {
            cli,
            config,
            titles,
            #[cfg(test)]
            store: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_store(mut self, store: SessionStore) -> Self {
        self.store = Some(store);
        self
    }
}

#[async_trait]
impl Opener for FlshOpener {
    fn config_version(&self) -> u64 {
        self.config.version(&self.cli)
    }

    fn provider(&self, model: &Model) -> Result<Arc<dyn LlmProvider>> {
        let config = self.config.current(&self.cli);
        crate::provider::build_provider(&model.provider, &config)
    }

    fn configure_model(&self, agent: &mut Agent) {
        let config = self.config.current(&self.cli);
        crate::autocompact::apply_settings(agent, &config);
    }

    fn titles(&self) -> Option<TitleWriter> {
        let config = self.config.current(&self.cli);
        match TitleWriter::new(&self.cli, &config) {
            Ok(titles) => Some(titles),
            Err(error) => {
                tracing::warn!("keeping previous title model after config reload: {error:#}");
                None
            }
        }
    }

    async fn open(&self, cwd: &Path, resume: Option<&str>, subagents: bool) -> Result<Opened> {
        anyhow::ensure!(
            cwd.is_dir(),
            "the session directory {} does not exist",
            cwd.display()
        );
        let (config_version, config) = self.config.snapshot(&self.cli);
        #[cfg(test)]
        let store = match &self.store {
            Some(store) => store.clone(),
            None => open_session_store_for(cwd).await?,
        };
        #[cfg(not(test))]
        let store = open_session_store_for(cwd).await?;
        let key = resume.map_or_else(new_session_key, str::to_owned);
        let saved = Saved::new(store, &key)?;
        let store = &saved.store;
        let mut saved_usage = None;
        let mut title = None;
        let model = match resume {
            Some(key) => {
                let summary = store
                    .header(key)
                    .await?
                    .with_context(|| format!("no saved session {key} in {}", cwd.display()))?;
                let model = crate::provider::resume_model(&self.cli, &config, &summary)?;
                saved_usage = Some((
                    crate::session::summary_totals(&summary),
                    crate::session::summary_usage(&summary),
                ));
                title = summary.title.clone();
                model
            }
            None => crate::provider::resolve_model(&self.cli, &config)?,
        };
        let Startup {
            mut agent,
            subagents: manager,
            tool_sync,
            skill_provider,
            system_prompt,
            jobs,
            questions,
            mcp_failures,
            ..
        } = start_session(&self.cli, &config, &model, cwd, subagents).await?;
        manager.set_child_transcripts(Arc::new(ChildSaver::new(store.clone(), &key)));
        let provider = agent.provider_arc().clone();
        let pricing = async {
            tokio::time::timeout(METADATA_TIMEOUT, fetch_pricing(&provider, &model))
                .await
                .unwrap_or_else(|_| {
                    tracing::warn!(%model, "the model's price timed out; cost is not reported");
                    ModelPricing::default()
                })
        };
        let features = tokio::time::timeout(METADATA_TIMEOUT, agent.refresh_features());
        let (features, pricing) = tokio::join!(features, pricing);
        if features.is_err() {
            tracing::warn!(%model, "the model's features timed out; using the defaults");
        }
        if resume.is_some()
            && let Some(level) = store.reasoning(&key).await?
        {
            agent.llm_mut().reasoning = level;
        }
        let mut meter = Meter::new(model.clone(), pricing);
        if let Some((total, last)) = saved_usage {
            meter = meter.resumed(total, last);
        }
        let (conversation, system_instructions) = match resume {
            Some(_) => {
                let loaded = load_session(store, &key, &system_prompt).await?;
                let mut conversation = loaded.conversation;
                let instructions =
                    SystemInstructions::restore(&mut conversation, &loaded.system_additions);
                (conversation, instructions)
            }
            None => (
                new_conversation(&system_prompt),
                SystemInstructions::default(),
            ),
        };
        let titles = TitleWriter::new(&self.cli, &config).unwrap_or_else(|error| {
            tracing::warn!("keeping previous title model after config reload: {error:#}");
            self.titles.clone()
        });
        Ok(Opened {
            key,
            config_version,
            agent,
            conversation,
            system_instructions,
            saved,
            subagents: Some(manager),
            tool_sync: Some(Arc::new(tool_sync)),
            jobs: Some(jobs),
            questions,
            meter,
            title,
            titles,
            skills: skill_provider
                .read()
                .await
                .list()
                .into_iter()
                .cloned()
                .collect(),
            notices: config
                .unknown_keys_notice()
                .into_iter()
                .chain(mcp_failures)
                .collect(),
        })
    }
}
