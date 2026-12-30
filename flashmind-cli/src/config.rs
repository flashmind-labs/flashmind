use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use toml_edit::{DocumentMut, Item, KeyMut, Value};
use url::Url;

use crate::{ApiKey, Cli};

use flashmind_core::CompactionOverride;
use flashmind_llm::OpenAiCompatProfile;
use flashmind_llm::openrouter::RoutingOverride;
use flashmind_tools::mcp::session::SessionServerConfig;
use flashmind_types::{
    ApiKey as EnvironmentApiKey, Model, Provider, ProviderPreferences, Quantization, ReasoningLevel,
};

use crate::paths::config_dir;

#[derive(Clone, Deserialize, Serialize, Default)]
pub struct OpenRouterConfig {
    #[serde(default)]
    pub openai_compat: BTreeMap<String, OpenAiCompatConfig>,
    pub routing: Option<ProviderPreferences>,
    #[serde(default)]
    pub model_quantizations: BTreeMap<String, Vec<Quantization>>,
    pub stream_start_timeout_secs: Option<NonZeroU64>,
    pub stream_idle_timeout_secs: Option<NonZeroU64>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
pub struct OpenAiCompatConfig {
    /// Defaults to exact-host detection; set explicitly for proxies.
    pub profile: Option<OpenAiCompatProfile>,
    pub cache_routing: Option<bool>,
    pub url: Option<Url>,
    pub api_key: Option<ApiKey>,
    pub cli_path: Option<PathBuf>,
    /// Authentication method used for OpenAI chat requests.
    pub chat_auth: Option<OpenAiChatAuth>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiChatAuth {
    pub file: Option<PathBuf>,
    pub issuer: Option<Url>,
    pub host_id: Option<String>,
    pub client_id: Option<String>,
    pub client_secret: Option<ApiKey>,
    pub subject: Option<String>,
    pub email: Option<String>,
    pub access_token: Option<ApiKey>,
    pub refresh_token: Option<ApiKey>,
    pub id_token: Option<ApiKey>,
    pub expires_at: Option<i64>,
    pub scope: Option<String>,
}

#[derive(Clone, Default)]
pub struct EndpointOverride {
    pub extra_args: serde_json::Map<String, serde_json::Value>,
    pub url: Option<Url>,
    pub api_key: Option<ApiKey>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct AutoCompactSettings {
    #[serde(rename = "enable", alias = "enabled")]
    pub enabled: bool,
    pub tokens: Option<u32>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSettings {
    pub routing: Option<RoutingOverride>,
}

impl Default for AutoCompactSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            tokens: None,
        }
    }
}

#[derive(Clone, Deserialize, Serialize, Default)]
pub struct Config {
    #[serde(default)]
    pub settings: HashMap<Model, ModelSettings>,
    #[serde(default)]
    pub providers: BTreeMap<String, OpenAiCompatConfig>,
    pub autocompact: Option<AutoCompactSettings>,
    #[serde(skip)]
    pub(crate) session_auto_compact: Option<AutoCompactSettings>,
    /// From `FLASHMIND_AUTOCOMPACT`; outranks every compaction setting above.
    #[serde(skip)]
    pub(crate) compaction_override: Option<CompactionOverride>,
    #[serde(skip)]
    pub endpoint_override: EndpointOverride,
    /// Provider keys from the environment, by provider name. They outrank
    /// `config.toml` and are never saved.
    #[serde(skip)]
    pub(crate) env_keys: BTreeMap<String, ApiKey>,
    /// `FIRECRAWL_API_KEY`, used when the file sets no key. Never saved.
    #[serde(skip)]
    pub(crate) env_firecrawl_key: Option<ApiKey>,
    /// `XAI_SUBSCRIPTION_TOKEN`, routed only through `cli-chat-proxy.grok.com/v1`. Never saved.
    #[serde(skip)]
    pub(crate) env_xai_subscription_token: Option<ApiKey>,
    /// `COPILOT_CLI_PATH`, used when `providers.copilot.cli_path` is unset. Never saved.
    #[serde(skip)]
    pub(crate) env_copilot_cli_path: Option<PathBuf>,
    /// Keys in the file that are no settings, such as `openrouter.sort`.
    #[serde(skip)]
    pub(crate) unknown_keys: Vec<String>,
    #[serde(default)]
    pub lsp: BTreeMap<String, flashmind_tools::lsp::LanguageServerConfig>,
    #[serde(default)]
    pub mcp_servers: Vec<SessionServerConfig>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub command_rules: Vec<crate::command_rules::CommandRule>,
    pub model: Option<String>,
    pub system_prompt: Option<String>,
    pub reasoning: Option<ReasoningLevel>,
    /// With `--prompt`, send one more turn after the answer that asks the
    /// model to verify each requirement before it finishes.
    pub final_check: Option<bool>,

    /// Top-level keys from older files do not create model picker entries.
    #[serde(flatten, skip_deserializing)]
    pub(crate) legacy_keys: BTreeMap<String, ApiKey>,
    #[serde(default)]
    pub openrouter: OpenRouterConfig,
    pub openai_base_url: Option<String>,
    pub ollama_url: Option<String>,

    /// Enables the Firecrawl tools: web search, scrape, crawl and map. Absent
    /// means no web tools are registered at all.
    pub firecrawl_api_key: Option<String>,

    pub vision_model: Option<String>,

    /// Model that writes session titles, or `"off"`. `None` uses the
    /// session's model. `--title-model` outranks it.
    pub title_model: Option<String>,

    pub skill_dirs: Option<Vec<String>>,

    /// Skills whose full instructions go into every system prompt, instead of
    /// only their name in the skill index.
    pub always_skills: Option<Vec<String>>,

    /// Skills left out of the skill index: a name, or a folder (an entry with
    /// a `/`) whose skills are all left out. They can still be loaded by name.
    pub hidden_skills: Option<Vec<String>>,

    /// Leave provider keys such as `OPENAI_API_KEY` in the environment of the
    /// shell commands the model runs. `None` means they are removed.
    pub shell_api_keys: Option<bool>,

    /// Pet companion: a pet name (e.g. `"cat"`), `"random"` for a random pet
    /// per session, or `"off"`/`"none"` to disable. `None` leaves the pet off.
    pub pet: Option<String>,

    /// Display rate for streamed text and reasoning. `None` uses the UI default;
    /// `0` displays output as fast as it arrives.
    pub stream_chars_per_second: Option<u32>,
    /// Minimum display time before switching tools. `None` uses the UI default;
    /// `0` disables tool display pacing.
    pub tool_display_interval_ms: Option<u64>,

    /// Send a desktop notification when a turn ends while another window has
    /// the focus. `None` means on.
    pub notifications: Option<bool>,

    /// Compact the conversation automatically; `false` waits for the context
    /// window to overflow. `None` means on. `/autocompact` saves it.
    pub auto_compact: Option<bool>,

    /// Compact once the prompt passes this many tokens, if that is earlier
    /// than the model's default trigger. `/autocompact` saves it.
    pub auto_compact_tokens: Option<u32>,

    /// A model rule replaces the global rule. Unlisted models use the global rule.
    #[serde(default)]
    pub auto_compact_models: HashMap<Model, AutoCompactSettings>,

    /// Subagents that may run at once; `0` removes the limit. `None` means
    /// [`DEFAULT_MAX_AGENTS`].
    pub max_agents: Option<usize>,
}

/// Subagents that may run at once unless `max_agents` says otherwise.
pub const DEFAULT_MAX_AGENTS: usize = 16;

impl Config {
    pub fn compatible_provider(&self, name: &str) -> Option<&OpenAiCompatConfig> {
        self.providers
            .get(name)
            .or_else(|| self.openrouter.openai_compat.get(name))
    }

    pub fn compatible_providers(&self) -> impl Iterator<Item = (&String, &OpenAiCompatConfig)> {
        self.providers.iter().chain(
            self.openrouter
                .openai_compat
                .iter()
                .filter(|(name, _)| !self.providers.contains_key(*name)),
        )
    }

    pub fn api_key_for(&self, provider: &Provider) -> Option<&str> {
        if matches!(provider, Provider::OpenAi | Provider::Custom(_))
            && let Some(key) = &self.endpoint_override.api_key
        {
            return Some(&key.0);
        }
        let name = provider.to_string();
        self.env_keys
            .get(&name)
            .or_else(|| self.compatible_provider(&name)?.api_key.as_ref())
            .or_else(|| {
                if name.contains('_') {
                    return None;
                }
                self.legacy_keys
                    .get(&format!("{}_api_key", name.replace('-', "_")))
            })
            .map(|key| key.0.as_str())
    }

    pub fn firecrawl_key(&self) -> Option<&str> {
        self.firecrawl_api_key
            .as_deref()
            .or(self.env_firecrawl_key.as_ref().map(|key| key.0.as_str()))
    }

    pub fn has_xai_subscription(&self) -> bool {
        self.env_xai_subscription_token.is_some()
            || self
                .providers
                .get("xai")
                .is_some_and(|provider| provider.chat_auth.is_some())
    }

    /// Environment variables to keep from the shell commands the model runs.
    pub fn hidden_shell_vars(&self) -> Vec<&'static str> {
        use strum::VariantArray;
        if self.shell_api_keys == Some(true) {
            return Vec::new();
        }
        EnvironmentApiKey::VARIANTS
            .iter()
            .flat_map(|key| std::iter::once(key.env_var()).chain(key.env_aliases().iter().copied()))
            .chain([
                "XAI_SUBSCRIPTION_TOKEN",
                "XAI_OAUTH_CLIENT_ID",
                "XAI_OAUTH_CLIENT_SECRET",
            ])
            .chain(std::iter::once("COPILOT_GITHUB_TOKEN"))
            .collect()
    }

    /// Every key this config holds, to redact from tool output.
    pub fn secrets(&self) -> Vec<String> {
        let mut secrets: Vec<String> = self
            .env_keys
            .values()
            .chain(&self.env_firecrawl_key)
            .chain(&self.env_xai_subscription_token)
            .chain(&self.endpoint_override.api_key)
            .map(|key| key.0.clone())
            .collect();
        match toml::Value::try_from(self) {
            Ok(saved) => collect_secrets(&saved, &mut secrets),
            Err(error) => tracing::warn!(%error, "cannot list configured keys to redact"),
        }
        for server in &self.mcp_servers {
            secrets.extend(flashmind_tools::mcp::secrets_in_args(&server.args));
        }
        secrets
    }

    /// Names the settings of the file that flsh does not know.
    pub(crate) fn unknown_keys_notice(&self) -> Option<String> {
        (!self.unknown_keys.is_empty()).then(|| {
            format!(
                "config.toml has unknown settings, which are ignored: {}. Check for typos.",
                self.unknown_keys.join(", ")
            )
        })
    }

    pub fn global_auto_compact(&self) -> AutoCompactSettings {
        self.autocompact.unwrap_or(AutoCompactSettings {
            enabled: self.auto_compact.unwrap_or(true),
            tokens: self.auto_compact_tokens,
        })
    }

    pub fn auto_compact_for(&self, model: &Model) -> AutoCompactSettings {
        self.auto_compact_models
            .get(model)
            .copied()
            .unwrap_or_else(|| self.global_auto_compact())
    }

    /// The concurrent subagent limit, with `0` meaning unlimited.
    pub fn max_agents(&self) -> usize {
        match self.max_agents.unwrap_or(DEFAULT_MAX_AGENTS) {
            0 => usize::MAX,
            limit => limit,
        }
    }
}

/// Collect the strings in `value` whose name says that they are secret.
fn collect_secrets(value: &toml::Value, secrets: &mut Vec<String>) {
    match value {
        toml::Value::Table(table) => {
            for (name, value) in table {
                let name = name.to_ascii_lowercase();
                match value {
                    toml::Value::String(text)
                        if ["key", "token", "secret", "password"]
                            .iter()
                            .any(|word| name.contains(word)) =>
                    {
                        secrets.push(text.clone());
                    }
                    value => collect_secrets(value, secrets),
                }
            }
        }
        toml::Value::Array(values) => {
            for value in values {
                collect_secrets(value, secrets);
            }
        }
        _ => {}
    }
}

/// Write `config.toml`, which can hold keys, readable by its owner only. The
/// old text stays when this fails, and a link to the file stays a link.
pub(crate) fn write_config(path: &Path, text: &str) -> Result<()> {
    let write = || -> std::io::Result<()> {
        // A link to a file that does not exist yet has no canonical path.
        let target =
            path.canonicalize()
                .or_else(|error| match (path.read_link(), path.parent()) {
                    (Ok(link), Some(dir)) => Ok(dir.join(link)),
                    _ if error.kind() == std::io::ErrorKind::NotFound => Ok(path.to_path_buf()),
                    _ => Err(error),
                })?;
        // Made readable by its owner only.
        let mut file = tempfile::NamedTempFile::new_in(target.parent().unwrap_or(Path::new(".")))?;
        std::io::Write::write_all(&mut file, text.as_bytes())?;
        file.as_file().sync_all()?;
        file.persist(&target)?;
        Ok(())
    };
    write().with_context(|| format!("cannot write config: {}", path.display()))
}

const DEFAULT_CONFIG: &str = r#"# model = "ollama:llama3.2"
# system_prompt = "You are a helpful coding assistant."
# reasoning = "off"  # off, minimal, low, medium, high, xhigh, max

# ollama_url = "http://localhost:11434"

# firecrawl_api_key = ""  # enables the web search, scrape, crawl and map tools

# vision_model = "ollama:llava"  # used by attach when main model lacks vision
# title_model = "anthropic:claude-haiku-5-5"  # writes session titles; "off" to disable

# skill_dirs = ["~/my-skills"]  # in addition to the skills/ dir next to this file
# always_skills = ["i-have-adhd"]  # skills loaded into every session's system prompt
# Or create .<skill-name>-always next to this file or in Claude's config directory.
# hidden_skills = ["pptx", "~/.claude/skills/synced"]  # left out of the skill index, still loadable by name

# shell_api_keys = true  # leave provider keys in the environment of the model's shell commands

# notifications = false  # no desktop notification when a turn ends in the background

# max_agents = 16  # subagents running at once; 0 for no limit

# stream_chars_per_second = 400  # display speed; 0 for unlimited
# tool_display_interval_ms = 500  # minimum time before switching tools; 0 for no delay

# FLASHMIND_AUTOCOMPACT=off|70%|300000 overrides everything below for one process.
# [autocompact]
# enable = true
# tokens = 300000  # capped by the model's default trigger

# [auto_compact_models."openrouter:example/model"]
# enabled = true
# tokens = 120000  # omit to use this model's default trigger

# [openrouter]
# stream_start_timeout_secs = 600  # maximum wait before answer output starts (1200 for Gemini)
# stream_idle_timeout_secs = 180  # maximum silence after answer output starts (600 for Gemini)

# [providers.venice]
# api_key = "your-key"
# Known providers use their default URLs. Select with: flsh --model venice:model-id

# [providers.openrouter]
# api_key = "your-key"

# [providers.example]
# api_key = "your-key"
# url = "https://provider.example/v1"
# profile = "generic"  # auto-detected for known API hosts; override for proxies
# cache_routing = false  # omit to use the profile default

# [openrouter.routing]
# zdr = true
# sort = "throughput"  # price, throughput, latency
# quantizations = ["fp32", "fp16", "bf16", "unknown"]  # allow high or undisclosed precision
# [openrouter.model_quantizations]
# "example/model" = []  # no precision filter for this model
# "openai/*" = ["unknown"]  # vendor wildcard for all models under openai/
# Model routing overrides only the fields listed; empty lists clear filters.
# [settings."openrouter:example/model".routing]
# zdr = false  # use account ZDR settings for this model
# sort = "latency"
# only = ["google-vertex/global"]  # whitelist upstream providers (see `flsh models --providers <model>`)
# quantizations = []
"#;

const AUTOCOMPACT_ENV: &str = "FLASHMIND_AUTOCOMPACT";

/// Read the value of [`AUTOCOMPACT_ENV`]. A value that does not parse is
/// reported and ignored: a bad variable never stops startup.
pub(crate) fn compaction_override_from(value: Option<&str>) -> Option<CompactionOverride> {
    let value = value.filter(|value| !value.trim().is_empty())?;
    match value.parse() {
        Ok(rule) => Some(rule),
        Err(error) => {
            tracing::warn!(%error, "ignoring {AUTOCOMPACT_ENV}");
            None
        }
    }
}

pub fn load_config() -> Result<Config> {
    let path = config_dir()?.join("config.toml");
    let config = if path.exists() {
        let bytes = std::fs::read(&path)?;
        parse_config_bytes(&bytes, &path)?
    } else {
        write_config(&path, DEFAULT_CONFIG)?;
        Config::default()
    };
    Ok(apply_process_env(config))
}

fn parse_config_bytes(bytes: &[u8], path: &Path) -> Result<Config> {
    let text = std::str::from_utf8(bytes)
        .with_context(|| format!("invalid UTF-8 in config: {}", path.display()))?;
    let config =
        parse_config(text).with_context(|| format!("invalid config: {}", path.display()))?;
    if let Some(notice) = config.unknown_keys_notice() {
        tracing::warn!("{notice}");
    }
    Ok(config)
}

pub(crate) fn parse_config(text: &str) -> Result<Config> {
    let mut table = toml::Table::new();
    let mut legacy_keys = BTreeMap::new();
    for (field, value) in toml::from_str::<toml::Table>(text)? {
        let legacy = field.strip_suffix("_api_key").is_some_and(|name| {
            name == "google"
                || (name != "firecrawl"
                    && name.replace('_', "-").parse::<EnvironmentApiKey>().is_ok())
        });
        if legacy {
            legacy_keys.insert(field, value.try_into()?);
        } else {
            table.insert(field, value);
        }
    }
    let mut unknown_keys = Vec::new();
    let mut config: Config = serde_ignored::deserialize(table, |key| {
        unknown_keys.push(key.to_string().replace(".?", ""));
    })?;
    config.legacy_keys = legacy_keys;
    config.unknown_keys = unknown_keys;
    Ok(config)
}

fn apply_process_env(config: Config) -> Config {
    apply_env(config, EnvironmentApiKey::read_env, |name| {
        std::env::var(name).ok()
    })
}

fn apply_env(
    mut config: Config,
    mut read_key: impl FnMut(EnvironmentApiKey) -> Option<String>,
    mut read_var: impl FnMut(&str) -> Option<String>,
) -> Config {
    config.compaction_override = compaction_override_from(read_var(AUTOCOMPACT_ENV).as_deref());
    config.env_keys = env_provider_keys(&mut read_key);

    config.env_firecrawl_key = read_key(EnvironmentApiKey::Firecrawl)
        .filter(|key| !key.is_empty())
        .map(ApiKey);
    config.env_xai_subscription_token = read_var("XAI_SUBSCRIPTION_TOKEN")
        .filter(|token| !token.trim().is_empty())
        .map(ApiKey);
    if let Some(token) = read_var("COPILOT_GITHUB_TOKEN").filter(|value| !value.is_empty()) {
        config.env_keys.insert("copilot".to_owned(), ApiKey(token));
    }
    config.env_copilot_cli_path = read_var("COPILOT_CLI_PATH")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);

    macro_rules! env_override {
        ($field:ident, env $var:literal) => {
            if config.$field.is_none() {
                config.$field = read_var($var).filter(|s| !s.is_empty());
            }
        };
    }
    env_override!(openai_base_url, env "OPENAI_BASE_URL");
    env_override!(ollama_url, env "OLLAMA_URL");

    config
}

/// Reloads `config.toml` when its bytes on disk change, keeping the last valid
/// [`Config`] when the file is temporarily invalid or unreadable.
pub(crate) struct LiveConfig {
    path: PathBuf,
    use_process_env: bool,
    state: Mutex<LiveConfigState>,
}

struct LiveConfigState {
    version: u64,
    good_bytes: Option<Vec<u8>>,
    bad_bytes: Option<Vec<u8>>,
    config: Arc<Config>,
}

impl LiveConfig {
    pub(crate) fn load(cli: &Cli) -> Result<Self> {
        let path = config_dir()?.join("config.toml");
        if !path.exists() {
            write_config(&path, DEFAULT_CONFIG)?;
        }
        Self::open(path, cli, true)
    }

    #[cfg(test)]
    pub(crate) fn without_env(path: PathBuf, cli: &Cli) -> Result<Self> {
        Self::open(path, cli, false)
    }

    fn open(path: PathBuf, cli: &Cli, use_process_env: bool) -> Result<Self> {
        let (good_bytes, raw) = match std::fs::read(&path) {
            Ok(bytes) => {
                let parsed = parse_config_bytes(&bytes, &path)?;
                (Some(bytes), parsed)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (None, Config::default()),
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("cannot read config: {}", path.display()));
            }
        };
        let config = finalize_config(raw, cli, use_process_env);
        Ok(Self {
            path,
            use_process_env,
            state: Mutex::new(LiveConfigState {
                version: 1,
                good_bytes,
                bad_bytes: None,
                config: Arc::new(config),
            }),
        })
    }

    pub(crate) fn snapshot(&self, cli: &Cli) -> (u64, Arc<Config>) {
        let mut state = crate::lock(&self.state);
        match std::fs::read(&self.path) {
            Ok(bytes) => {
                if state.good_bytes.as_deref() == Some(bytes.as_slice()) {
                    state.bad_bytes = None;
                    return (state.version, state.config.clone());
                }
                match parse_config_bytes(&bytes, &self.path) {
                    Ok(parsed) => {
                        let config = finalize_config(parsed, cli, self.use_process_env);
                        state.version += 1;
                        state.good_bytes = Some(bytes);
                        state.bad_bytes = None;
                        state.config = Arc::new(config);
                    }
                    Err(error) => {
                        if state.bad_bytes.as_deref() != Some(bytes.as_slice()) {
                            tracing::warn!(
                                path = %self.path.display(),
                                "keeping last valid config: {error:#}"
                            );
                            state.bad_bytes = Some(bytes);
                        }
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if state.good_bytes.is_none() {
                    state.bad_bytes = None;
                    return (state.version, state.config.clone());
                }
                let config = finalize_config(Config::default(), cli, self.use_process_env);
                state.version += 1;
                state.good_bytes = None;
                state.bad_bytes = None;
                state.config = Arc::new(config);
            }
            Err(error) => {
                tracing::warn!(
                    path = %self.path.display(),
                    %error,
                    "could not read config; keeping last valid config"
                );
            }
        }
        (state.version, state.config.clone())
    }

    pub(crate) fn version(&self, cli: &Cli) -> u64 {
        self.snapshot(cli).0
    }

    pub(crate) fn current(&self, cli: &Cli) -> Arc<Config> {
        self.snapshot(cli).1
    }
}

fn finalize_config(config: Config, cli: &Cli, use_process_env: bool) -> Config {
    let config = if use_process_env {
        apply_process_env(config)
    } else {
        config
    };
    cli.apply_provider_overrides(config)
}

/// Provider keys set in the environment, keyed by the provider name
/// `api_key_for` looks up. Empty values are ignored.
fn env_provider_keys(
    mut read: impl FnMut(EnvironmentApiKey) -> Option<String>,
) -> BTreeMap<String, ApiKey> {
    use strum::VariantArray;
    EnvironmentApiKey::VARIANTS
        .iter()
        .filter_map(|&kind| {
            let provider = match kind {
                EnvironmentApiKey::Gemini => "google".to_owned(),
                EnvironmentApiKey::Firecrawl => return None,
                kind => kind.to_string(),
            };
            let key = read(kind).filter(|key| !key.is_empty())?;
            Some((provider, ApiKey(key)))
        })
        .collect()
}

/// Turn an inline table into a `[table]`, keeping the comments around it.
pub(crate) fn expand_inline_table(key: &mut KeyMut<'_>, item: &mut Item) {
    let Item::Value(Value::InlineTable(inline)) = item else {
        return;
    };
    let prefix = key.leaf_decor().prefix().cloned();
    let suffix = inline.decor().suffix().cloned();
    let mut table = std::mem::take(inline).into_table();
    key.leaf_decor_mut().clear();
    if let Some(prefix) = prefix {
        table.decor_mut().set_prefix(prefix);
    }
    if let Some(suffix) = suffix {
        table.decor_mut().set_suffix(suffix);
    }
    *item = Item::Table(table);
}

/// Change `config.toml` through `edit`, keeping its comments and layout.
/// Nothing is written when `edit` fails.
pub fn update_config<T>(edit: impl FnOnce(&mut DocumentMut) -> Result<T>) -> Result<T> {
    let path = config_dir()?.join("config.toml");
    let text = if path.exists() {
        std::fs::read_to_string(&path)?
    } else {
        String::new()
    };
    let mut doc: DocumentMut = text
        .parse()
        .with_context(|| format!("invalid config: {}", path.display()))?;
    let result = edit(&mut doc)?;
    write_config(&path, &doc.to_string())?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flashmind_types::ProviderSort;

    #[test]
    fn shell_commands_do_not_see_provider_keys_unless_asked() {
        let hidden = Config::default().hidden_shell_vars();
        for name in [
            "OPENROUTER_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "FAL_KEY",
            "XAI_API_KEY",
            "XAI_SUBSCRIPTION_TOKEN",
            "XAI_OAUTH_CLIENT_ID",
            "XAI_OAUTH_CLIENT_SECRET",
            "RUNWAYML_API_SECRET",
            "RUNWAY_API_KEY",
            "COPILOT_GITHUB_TOKEN",
            "BFL_API_KEY",
        ] {
            assert!(hidden.contains(&name), "{name}");
        }
        let config: Config = toml::from_str("shell_api_keys = true").unwrap();
        assert!(config.hidden_shell_vars().is_empty());
    }

    #[test]
    fn environment_keys_are_never_part_of_the_saved_config() {
        let config = apply_env(
            Config::default(),
            |kind| Some(format!("example-{kind}-key")),
            |var| match var {
                "XAI_SUBSCRIPTION_TOKEN" => Some("example-xai-sub-token".into()),
                "COPILOT_GITHUB_TOKEN" => Some("gho_example_copilot_key".into()),
                "COPILOT_CLI_PATH" => Some("/srv/project/bin/copilot".into()),
                _ => None,
            },
        );
        let saved = toml::to_string(&config).unwrap();
        assert!(!saved.contains("example-"), "{saved}");
        assert!(!saved.contains("copilot"), "{saved}");
        assert_eq!(
            config.api_key_for(&"moonshot".parse().unwrap()),
            Some("example-moonshot-key")
        );
        assert_eq!(
            config.api_key_for(&"copilot".parse().unwrap()),
            Some("gho_example_copilot_key")
        );
        assert_eq!(
            config.env_copilot_cli_path.as_deref(),
            Some(Path::new("/srv/project/bin/copilot"))
        );
        assert_eq!(
            config.api_key_for(&"xai".parse().unwrap()),
            Some("example-xai-key")
        );
        assert!(config.has_xai_subscription());
        assert_eq!(config.firecrawl_key(), Some("example-firecrawl-key"));
        assert!(
            config
                .secrets()
                .contains(&"example-firecrawl-key".to_owned())
        );
        assert!(
            config
                .secrets()
                .contains(&"example-xai-sub-token".to_owned())
        );
        assert!(
            config
                .secrets()
                .contains(&"gho_example_copilot_key".to_owned())
        );
    }

    #[cfg(unix)]
    #[test]
    fn config_files_are_private_even_when_they_were_not() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "old").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_config(&path, "new").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "new");
        assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o600);
    }

    #[test]
    fn keys_in_mcp_arguments_are_secrets() {
        let config: Config = toml::from_str(
            "[[mcp_servers]]\nname = 'a'\ncommand = 'b'\n\
             args = ['--header', 'Authorization: Bearer in-a-header', '--token', 'flagged']",
        )
        .unwrap();
        let secrets = config.secrets();
        for secret in ["in-a-header", "flagged"] {
            assert!(secrets.contains(&secret.to_owned()), "{secrets:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_config_that_cannot_be_written_is_kept_and_a_link_stays_one() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real");
        std::fs::create_dir(&real).unwrap();
        let target = real.join("settings.toml");
        std::fs::write(&target, "old").unwrap();
        let link = dir.path().join("config.toml");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        write_config(&link, "new").unwrap();
        assert!(link.is_symlink());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "new");

        // The file itself can be written, but no other file beside it.
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o500)).unwrap();
        let result = write_config(&link, "newer");
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert!(result.is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "new");
        assert_eq!(std::fs::read_dir(&real).unwrap().count(), 1);
    }

    #[test]
    fn environment_keys_outrank_config() {
        let mut config: Config = crate::config::parse_config(
            r#"
            openrouter_api_key = "legacy-key"
            google_api_key = "configured-google"
            [providers.openrouter]
            api_key = "configured-key"
        "#,
        )
        .unwrap();
        config.env_keys = env_provider_keys(|kind| match kind {
            EnvironmentApiKey::OpenRouter => Some("env-key".into()),
            EnvironmentApiKey::Gemini => Some("env-google".into()),
            EnvironmentApiKey::Anthropic => Some(String::new()),
            EnvironmentApiKey::Firecrawl => Some("env-firecrawl".into()),
            EnvironmentApiKey::Venice => Some("env-venice".into()),
            _ => None,
        });
        assert_eq!(
            config.api_key_for(&"venice".parse().unwrap()),
            Some("env-venice")
        );
        assert_eq!(config.api_key_for(&Provider::OpenRouter), Some("env-key"));
        assert_eq!(
            config.api_key_for(&"google".parse().unwrap()),
            Some("env-google")
        );
        assert_eq!(config.api_key_for(&Provider::Anthropic), None);
        assert!(!config.env_keys.contains_key("firecrawl"));
        assert!(!toml::to_string(&config).unwrap().contains("env-key"));
    }

    #[test]
    fn three_d_provider_keys_are_resolved() {
        let config = Config {
            legacy_keys: [
                ("meshy_api_key".into(), ApiKey("example-meshy-key".into())),
                ("tripo_api_key".into(), ApiKey("example-tripo-key".into())),
            ]
            .into(),
            ..Default::default()
        };
        assert_eq!(
            config.api_key_for(&"meshy".parse().unwrap()),
            Some("example-meshy-key")
        );
        assert_eq!(
            config.api_key_for(&"tripo".parse().unwrap()),
            Some("example-tripo-key")
        );
    }

    #[test]
    fn provider_sections_and_autocompact_override_legacy_settings() {
        let config: Config = crate::config::parse_config(
            r#"
            openrouter_api_key = "legacy-key"
            auto_compact = false
            auto_compact_tokens = 80000
            [providers.openrouter]
            api_key = "new-key"
            [providers.venice]
            api_key = "venice-key"
            [autocompact]
            enable = true
            tokens = 300000
        "#,
        )
        .unwrap();
        assert_eq!(config.api_key_for(&Provider::OpenRouter), Some("new-key"));
        assert_eq!(
            config.api_key_for(&Provider::Custom("venice".into())),
            Some("venice-key")
        );
        assert_eq!(
            config.global_auto_compact(),
            AutoCompactSettings {
                enabled: true,
                tokens: Some(300000)
            }
        );
        let saved = toml::to_string(&config).unwrap();
        let restored: Config = toml::from_str(&saved).unwrap();
        assert_eq!(restored.global_auto_compact(), config.global_auto_compact());
        assert!(saved.contains("[providers.venice]"));
        assert!(!saved.contains("[keys]"));
    }

    #[test]
    fn display_rate_is_optional_and_accepts_zero_for_unlimited() {
        let config: Config = toml::from_str("").unwrap();
        assert_eq!(config.stream_chars_per_second, None);
        for rate in [0, 100, 400] {
            let config: Config =
                toml::from_str(&format!("stream_chars_per_second = {rate}")).unwrap();
            assert_eq!(config.stream_chars_per_second, Some(rate));
            let restored: Config = toml::from_str(&toml::to_string(&config).unwrap()).unwrap();
            assert_eq!(restored.stream_chars_per_second, Some(rate));
        }
        assert!(toml::from_str::<Config>("stream_chars_per_second = -1").is_err());
    }

    #[test]
    fn tool_display_interval_is_optional_and_accepts_zero() {
        let config: Config = toml::from_str("").unwrap();
        assert_eq!(config.tool_display_interval_ms, None);
        for interval in [0, 500, 1000] {
            let config: Config =
                toml::from_str(&format!("tool_display_interval_ms = {interval}")).unwrap();
            assert_eq!(config.tool_display_interval_ms, Some(interval));
            let restored: Config = toml::from_str(&toml::to_string(&config).unwrap()).unwrap();
            assert_eq!(restored.tool_display_interval_ms, Some(interval));
        }
        assert!(toml::from_str::<Config>("tool_display_interval_ms = -1").is_err());
    }

    #[test]
    fn model_quantization_overrides_parse() {
        let config: Config = toml::from_str(
            r#"
            [openrouter.routing]
            quantizations = ["fp8", "mxfp8", "int8", "fp16", "bf16", "fp32", "unknown"]
            [openrouter.model_quantizations]
            "example/model" = []
        "#,
        )
        .unwrap();
        let routing = config.openrouter.routing.unwrap();
        assert_eq!(routing.quantizations.len(), 7);
        assert_eq!(routing.quantizations.last(), Some(&Quantization::Unknown));
        assert!(config.openrouter.model_quantizations["example/model"].is_empty());
    }

    #[test]
    fn model_routing_overrides_round_trip() {
        let config: Config = toml::from_str(
            r#"
            [openrouter.routing]
            zdr = true
            [settings."openrouter:example/model".routing]
            zdr = false
            sort = "latency"
            only = ["google-vertex/global"]
            quantizations = []
        "#,
        )
        .unwrap();
        let restored: Config = toml::from_str(&toml::to_string(&config).unwrap()).unwrap();
        assert_eq!(restored.openrouter.routing.unwrap().zdr, Some(true));
        let model: Model = "openrouter:example/model".parse().unwrap();
        let routing = restored.settings[&model].routing.as_ref().unwrap();
        assert_eq!(routing.zdr, Some(false));
        assert_eq!(routing.sort, Some(flashmind_types::ProviderSort::Latency));
        assert_eq!(routing.only, Some(vec!["google-vertex/global".to_owned()]));
        assert_eq!(routing.quantizations, Some(vec![]));
        assert!(routing.order.is_none());
    }

    #[test]
    fn routing_round_trip_preserves_openrouter_options() {
        let config: Config = toml::from_str(
            r#"
            model = "openrouter:example/model"
            [openrouter.routing]
            zdr = true
            sort = "throughput"
            data_collection = "deny"
            allow_fallbacks = true
            order = ["example-provider"]
        "#,
        )
        .unwrap();
        let routing = config.openrouter.routing.unwrap();
        assert_eq!(routing.zdr, Some(true));
        assert_eq!(routing.sort, Some(ProviderSort::Throughput));
        assert_eq!(routing.order, ["example-provider"]);
        let saved = format!(
            "model = \"openrouter:example/model\"\n[openrouter.routing]\n{}",
            toml::to_string(&routing).unwrap()
        );
        let restored: Config = toml::from_str(&saved).unwrap();
        assert_eq!(
            serde_json::to_value(restored.openrouter.routing).unwrap(),
            serde_json::to_value(routing).unwrap()
        );
    }

    #[test]
    fn max_agents_defaults_to_sixteen_and_zero_lifts_the_limit() {
        let config: Config = toml::from_str("").unwrap();
        assert_eq!(config.max_agents(), DEFAULT_MAX_AGENTS);
        let config: Config = toml::from_str("max_agents = 0").unwrap();
        assert_eq!(config.max_agents(), usize::MAX);
        let config: Config = toml::from_str("max_agents = 32").unwrap();
        assert_eq!(config.max_agents(), 32);
    }

    #[test]
    fn openrouter_settings_are_optional() {
        let config: Config = toml::from_str("model = \"ollama:example\"").unwrap();
        assert!(config.openrouter.routing.is_none());
        assert!(config.openrouter.stream_start_timeout_secs.is_none());
        assert!(config.openrouter.stream_idle_timeout_secs.is_none());
    }

    #[test]
    fn stream_idle_timeout_is_configurable_and_rejects_zero() {
        let config: Config = toml::from_str("[openrouter]\nstream_idle_timeout_secs = 45").unwrap();
        assert_eq!(
            config.openrouter.stream_idle_timeout_secs.unwrap().get(),
            45
        );
        assert!(toml::from_str::<Config>("[openrouter]\nstream_idle_timeout_secs = 0").is_err());
    }

    #[test]
    fn stream_start_timeout_is_configurable_and_rejects_zero() {
        let config: Config =
            toml::from_str("[openrouter]\nstream_start_timeout_secs = 90").unwrap();
        assert_eq!(
            config.openrouter.stream_start_timeout_secs.unwrap().get(),
            90
        );
        assert!(toml::from_str::<Config>("[openrouter]\nstream_start_timeout_secs = 0").is_err());
    }

    #[test]
    fn unknown_keys_are_named_and_the_default_file_has_none() {
        let path = Path::new("config.toml");
        let text = "max_agent = 3\nmodel = \"ollama:example\"\n\
            [autocompact]\nenabled = true\ntoken = 5\n[providers.example]\nkey = \"x\"\n";
        let config = parse_config_bytes(text.as_bytes(), path).unwrap();
        assert_eq!(config.model.as_deref(), Some("ollama:example"));
        assert_eq!(
            config.unknown_keys,
            ["autocompact.token", "max_agent", "providers.example.key"]
        );
        assert!(
            config
                .unknown_keys_notice()
                .unwrap()
                .contains(" autocompact.token, max_agent, ")
        );

        // Each example setting in the default file, as if in use.
        let example: String = DEFAULT_CONFIG
            .lines()
            .filter_map(|line| line.strip_prefix("# "))
            .filter(|line| {
                line.starts_with('[')
                    || line
                        .split_once(" = ")
                        .is_some_and(|(key, _)| !key.trim_matches('"').contains(' '))
            })
            .map(|line| format!("{line}\n"))
            .collect();
        let config = parse_config_bytes(example.as_bytes(), path).unwrap();
        assert_eq!(config.max_agents, Some(16));
        assert!(config.unknown_keys.is_empty(), "{:?}", config.unknown_keys);
    }

    #[test]
    fn old_spellings_load_without_a_warning_and_rank_below_the_current_ones() {
        let old = r#"
            openrouter_api_key = "old-openrouter"
            anthropic_api_key = "old-anthropic"
            openai_api_key = "old-openai"
            mistral_api_key = "old-mistral"
            elevenlabs_api_key = "old-elevenlabs"
            meshy_api_key = "old-meshy"
            tripo_api_key = "old-tripo"
            google_api_key = "old-google"
            fal_api_key = "old-fal"
            bfl_api_key = "old-bfl"
            moonshot_api_key = "old-moonshot"
            kimi_code_api_key = "old-kimi-code"
            zai_api_key = "old-zai"
            boundless_api_key = "old-boundless"
            subq_api_key = "old-subq"
            cerebras_api_key = "old-cerebras"
            alibaba_api_key = "old-alibaba"
            alibaba_coding_api_key = "old-alibaba-coding"
            auto_compact = false
            auto_compact_tokens = 80000
            [openrouter.openai_compat.example]
            api_key = "old-example"
            [openrouter.openai_compat.zai]
            api_key = "old-compat-zai"
        "#;
        let load = |text: &str| parse_config_bytes(text.as_bytes(), Path::new("config.toml"));
        let config = load(old).unwrap();
        assert!(config.unknown_keys.is_empty(), "{:?}", config.unknown_keys);
        let key = |config: &Config, name: &str| {
            let provider: Provider = name.parse().unwrap();
            config.api_key_for(&provider).map(str::to_owned)
        };
        for name in [
            "openrouter",
            "anthropic",
            "openai",
            "mistral",
            "elevenlabs",
            "meshy",
            "tripo",
            "google",
            "fal",
            "bfl",
            "moonshot",
            "kimi-code",
            "boundless",
            "subq",
            "cerebras",
            "alibaba",
            "alibaba-coding",
            "example",
        ] {
            assert_eq!(key(&config, name), Some(format!("old-{name}")), "{name}");
        }
        assert_eq!(key(&config, "zai").as_deref(), Some("old-compat-zai"));
        assert_eq!(
            config.global_auto_compact(),
            AutoCompactSettings {
                enabled: false,
                tokens: Some(80000)
            }
        );

        // A section without a key leaves the top-level key in use, but it
        // replaces the whole section of the same name in the old place.
        let config = load(&format!(
            "{old}
            [providers.openai.chat_auth]
            file = '/path/to/auth.json'
            [providers.mistral]
            api_key = 'new-mistral'
            [providers.example]
            url = 'https://provider.example/v1'
            [autocompact]
            enabled = true"
        ))
        .unwrap();
        assert!(config.unknown_keys.is_empty(), "{:?}", config.unknown_keys);
        assert_eq!(key(&config, "openai").as_deref(), Some("old-openai"));
        assert_eq!(key(&config, "mistral").as_deref(), Some("new-mistral"));
        assert_eq!(key(&config, "example"), None);
        assert_eq!(key(&config, "kimi_code"), None);
        let reloaded = load(&toml::to_string(&config).unwrap()).unwrap();
        assert_eq!(
            key(&reloaded, "kimi-code").as_deref(),
            Some("old-kimi-code")
        );
        assert_eq!(config.global_auto_compact(), AutoCompactSettings::default());
    }

    #[test]
    fn live_config_reloads_atomic_renames_preserves_cli_overrides_and_keeps_last_good() {
        use clap::Parser;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let atomic_write = |contents: &str| {
            let tmp = dir.path().join("config.toml.tmp");
            std::fs::write(&tmp, contents).unwrap();
            std::fs::rename(&tmp, &path).unwrap();
        };

        let cli = Cli::try_parse_from([
            "flsh",
            "-e",
            "trace_tag=1",
            "--base-url",
            "https://proxy.example/v1",
            "--key",
            "cli-key",
        ])
        .unwrap();

        // Missing file -> default config with CLI overrides applied.
        let live = LiveConfig::without_env(path.clone(), &cli).unwrap();
        let (v1, c1) = live.snapshot(&cli);
        assert_eq!(v1, 1);
        assert_eq!(c1.endpoint_override.extra_args["trace_tag"], 1);
        assert_eq!(
            c1.endpoint_override.url.as_ref().map(|u| u.as_str()),
            Some("https://proxy.example/v1")
        );
        assert_eq!(live.version(&cli), 1);

        // Missing -> present via atomic rename, followed immediately by a same-length replacement.
        let first_toml = r#"
[openrouter.model_quantizations]
"vendor/a" = ["fp16"]
[autocompact]
enable = true
tokens = 50000
"#;
        let second_toml = r#"
[openrouter.model_quantizations]
"vendor/a" = ["bf16"]
[autocompact]
enable = true
tokens = 60000
"#;
        assert_eq!(first_toml.len(), second_toml.len());

        atomic_write(first_toml);
        let (v2, c2) = live.snapshot(&cli);
        assert_eq!(v2, 2);
        assert_eq!(
            c2.openrouter.model_quantizations["vendor/a"],
            vec![Quantization::Fp16]
        );
        assert_eq!(c2.global_auto_compact().tokens, Some(50_000));
        assert_eq!(c2.endpoint_override.extra_args["trace_tag"], 1);
        assert_eq!(
            c2.endpoint_override.url.as_ref().map(|u| u.as_str()),
            Some("https://proxy.example/v1")
        );

        atomic_write(second_toml);
        let (v3, c3) = live.snapshot(&cli);
        assert_eq!(v3, 3);
        assert_eq!(
            c3.openrouter.model_quantizations["vendor/a"],
            vec![Quantization::Bf16]
        );
        assert_eq!(c3.global_auto_compact().tokens, Some(60_000));

        // Identical rewrite does not bump version.
        atomic_write(second_toml);
        assert_eq!(live.version(&cli), 3);

        // Invalid TOML keeps the last good config and version.
        atomic_write("[openrouter\nbroken = ");
        let (v_bad, c_bad) = live.snapshot(&cli);
        assert_eq!(v_bad, 3);
        assert_eq!(
            c_bad.openrouter.model_quantizations["vendor/a"],
            vec![Quantization::Bf16]
        );
        assert_eq!(c_bad.global_auto_compact().tokens, Some(60_000));

        // Fixing the file applies the new config and re-applies CLI overrides.
        atomic_write(
            r#"
[openrouter.model_quantizations]
"vendor/a" = []
[autocompact]
enable = false
"#,
        );
        let (v4, c4) = live.snapshot(&cli);
        assert_eq!(v4, 4);
        assert!(c4.openrouter.model_quantizations["vendor/a"].is_empty());
        assert!(!c4.global_auto_compact().enabled);
        assert_eq!(c4.endpoint_override.extra_args["trace_tag"], 1);
    }

    #[test]
    fn kling_key_resolves_from_env_section_and_legacy_field() {
        let hidden = Config::default().hidden_shell_vars();
        assert!(hidden.contains(&"KLING_API_KEY"));
        assert!(hidden.contains(&"KLINGAI_API_KEY"));

        let kling: Provider = "kling".parse().unwrap();
        let legacy =
            parse_config_bytes(b"kling_api_key = 'legacy-kling'\n", Path::new("c.toml")).unwrap();
        assert!(legacy.unknown_keys.is_empty());
        assert_eq!(legacy.api_key_for(&kling), Some("legacy-kling"));
        assert!(legacy.secrets().contains(&"legacy-kling".to_owned()));

        let section = parse_config_bytes(
            b"kling_api_key = 'legacy-kling'\n[providers.kling]\napi_key = 'section-kling'\n",
            Path::new("c.toml"),
        )
        .unwrap();
        assert!(section.unknown_keys.is_empty());
        assert_eq!(section.api_key_for(&kling), Some("section-kling"));

        let with_env = apply_env(
            section,
            |kind| (kind == EnvironmentApiKey::Kling).then(|| "env-kling".into()),
            |_| None,
        );
        assert_eq!(with_env.api_key_for(&kling), Some("env-kling"));
    }
}
