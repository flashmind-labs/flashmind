#[cfg(feature = "acp")]
mod acp;
mod agents;
mod autocompact;
mod command_rules;
mod config;
mod credits;
mod decide;
mod file_tools;
mod instructions;
mod interactive;
mod mcp;
mod media;
mod mention;
mod metadata;
mod model_completion;
mod models;
mod ocr;
mod oneshot_jobs;
#[cfg(feature = "openai-login")]
mod openai_login;
mod ops;
mod paths;
mod plugins;
mod presence;
mod prompt;
mod provider;
mod reference_prices;
mod session;
mod session_title;
mod setup;
mod shell_completion;
mod subagents;
mod terminal_title;
mod three_d;
mod tool_log;
#[cfg(test)]
#[path = "../../flashmind-core/src/tool_pairs.rs"]
mod tool_pairs;
mod tools;
#[cfg(feature = "self-update")]
mod update;
mod usage;
mod xai_login;

use std::convert::Infallible;
use std::fmt::{Debug, Formatter};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use url::Url;

use anyhow::Result;
use clap::{Parser, Subcommand};

use flashmind_core::{Agent, AgentManager};
use flashmind_skills::DiskSkillProvider;
use flashmind_tools::ToolSync;
use flashmind_tools::subagent::remove_subagent_tools;
use flashmind_types::{
    AgentLlmConfig, Model, ModelPricing, ReasoningLevel, SessionId, SessionUsage,
};
use tokio::sync::RwLock;

use crate::config::{Config, load_config};
use crate::instructions::{global_level, is_claude_model, project_instructions};
use crate::interactive::{OneShot, SessionState, run_interactive, run_oneshot, run_resume};
use crate::ops::{run_clean, run_logs};
use crate::paths::skill_flag_dirs;
use crate::provider::{build_provider, fetch_pricing, resolve_model};
use crate::setup::run_setup;
use crate::tools::{
    AlwaysOnSkills, ToolSetup, always_on_skills, build_tools, short_description, skill_index,
    skill_instructions,
};
use flashmind_tools::background::Jobs;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser)]
#[command(
    name = "flsh",
    version,
    about = "AI chat & coding agent",
    after_help = "Guide: https://github.com/flashmind-labs/flashmind/blob/main/flashmind-cli/GUIDE.md"
)]
pub struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Model ID, or a feature filter for the models command
    #[arg(short, long, global = true)]
    pub model: Option<String>,

    /// Add a JSON request field as KEY=JSON_VALUE (repeatable)
    #[arg(
        short = 'e',
        long = "extra-args",
        global = true,
        value_name = "KEY=JSON_VALUE"
    )]
    extra_args: Vec<ExtraArg>,

    /// Base URL for an OpenAI-compatible endpoint (overrides config)
    #[arg(long, global = true)]
    base_url: Option<Url>,

    /// API key for an OpenAI-compatible endpoint (overrides config)
    #[arg(long, visible_alias = "key", global = true)]
    api_key: Option<ApiKey>,

    /// One-shot prompt: prints the response and exits. Pass - to read it from stdin
    #[arg(short, long)]
    prompt: Option<String>,

    /// Keep this session and prompt history in memory only
    #[arg(long)]
    ephemeral: bool,

    /// With --prompt, print every agent event as one JSON object per line
    #[arg(long, requires = "prompt")]
    json: bool,

    /// System prompt override
    #[arg(long)]
    pub system: Option<String>,

    /// Comma-separated tools to enable; use "all" for the full set. `flsh tools` lists them
    #[arg(short, long, global = true, value_delimiter = ',')]
    pub tools: Option<Vec<String>>,

    /// Append every tool call to FILE as a JSON line before it runs
    #[arg(long, global = true, value_name = "FILE")]
    log_all_tools: Option<PathBuf>,

    /// Model that writes session titles, or `off`. Defaults to the session's model
    #[arg(long, global = true, value_name = "MODEL")]
    title_model: Option<String>,
}

#[derive(Clone)]
struct ExtraArg {
    key: String,
    value: serde_json::Value,
}

impl FromStr for ExtraArg {
    type Err = String;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let (key, value) = input.split_once('=').ok_or("expected KEY=JSON_VALUE")?;
        if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(
                "extra field name must contain only letters, numbers, or underscores".into(),
            );
        }
        if [
            "model",
            "messages",
            "prompt",
            "input",
            "stream",
            "voice",
            "voice_id",
            "response_format",
            "size",
            "aspect_ratio",
            "resolution",
            "quality",
            "style",
            "n",
            "duration",
            "seconds",
            "ratio",
            "generate_audio",
        ]
        .contains(&key)
        {
            return Err(format!(
                "{key} is controlled by the command; use its dedicated option"
            ));
        }
        let value =
            serde_json::from_str(value).map_err(|error| format!("invalid JSON value: {error}"))?;
        Ok(Self {
            key: key.into(),
            value,
        })
    }
}

#[derive(Clone, serde::Deserialize, serde::Serialize)]
#[serde(transparent)]
struct ApiKey(String);

impl Debug for ApiKey {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("[redacted]")
    }
}

impl FromStr for ApiKey {
    type Err = Infallible;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Ok(Self(value.to_owned()))
    }
}

/// Locks `mutex`, also after a panic elsewhere: no half-done change can leave
/// what it holds inconsistent.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Cli {
    /// Refuse the flags of a new chat with a command, which would ignore them.
    fn check_flags(&self) -> Result<()> {
        anyhow::ensure!(
            !self.ephemeral || self.command.is_none(),
            "--ephemeral is only supported for new chat sessions"
        );
        anyhow::ensure!(
            self.prompt.is_none() || self.command.is_none(),
            "--prompt starts a new chat and takes no command. Use `flsh -p PROMPT` alone, \
             or `flsh resume` to continue a session interactively"
        );
        Ok(())
    }

    pub(crate) fn apply_provider_overrides(&self, mut config: Config) -> Config {
        config.endpoint_override.extra_args = self
            .extra_args
            .iter()
            .map(|arg| (arg.key.clone(), arg.value.clone()))
            .collect();
        config.endpoint_override.url = self.base_url.clone();
        config.endpoint_override.api_key = self.api_key.clone();
        if let Some(base_url) = &self.base_url {
            config.openai_base_url = Some(base_url.to_string());
        }

        config
    }
}

#[derive(Subcommand)]
enum Command {
    /// Run a typed Jev decision through OpenRouter
    Decide(decide::DecideArgs),
    /// Manage stdio MCP servers
    Mcp(mcp::McpArgs),
    /// Run as an Agent Client Protocol (ACP) agent on stdio
    #[cfg(feature = "acp")]
    Acp {
        /// Additional system instructions, combined with the default prompt and instruction files
        #[arg(long)]
        system: Option<String>,
    },
    /// Sign in to a provider
    Login {
        #[command(subcommand)]
        provider: LoginProvider,
    },
    /// Install the latest published binary
    #[cfg(feature = "self-update")]
    Update,
    /// Interactive setup — choose a provider and model
    #[command(alias = "s")]
    Setup,
    /// Resume a previous session
    #[command(alias = "r")]
    Resume {
        /// Session ID to resume directly, skipping the picker
        session_id: Option<SessionId>,
        /// Show sessions from all directories
        #[arg(short, long)]
        all: bool,
    },
    /// Browse and search available models
    Models {
        /// Limit the catalog to one provider (custom providers are also accepted)
        #[arg(value_parser = shell_completion::providers(), hide_possible_values = true)]
        provider: Option<flashmind_types::Provider>,
        /// Limit the catalog to one provider
        #[arg(short = 'p', long = "provider", value_parser = shell_completion::providers(), hide_possible_values = true, conflicts_with = "provider")]
        provider_filter: Option<flashmind_types::Provider>,
        /// Filter by model feature
        #[arg(short = 'f', long = "feature")]
        feature: Option<flashmind_types::ModelCategory>,
        /// Keep only models whose output is this
        #[arg(long, value_enum)]
        output: Option<models::Output>,
        /// List upstream OpenRouter providers serving a model (e.g. `openrouter:anthropic/claude-opus-5.5`)
        #[arg(
            long = "providers",
            alias = "endpoints",
            value_name = "MODEL",
            conflicts_with_all = ["provider", "provider_filter", "feature", "output"]
        )]
        providers_for: Option<String>,
        /// Print JSON output (with `--providers`)
        #[arg(long, requires = "providers_for")]
        json: bool,
    },
    /// List the tools a session gets, MCP tools included
    Tools,
    /// List voices available from a provider
    Voices {
        /// Provider to query (custom providers are also accepted)
        #[arg(value_parser = shell_completion::providers(), hide_possible_values = true)]
        provider: flashmind_types::Provider,
    },
    /// Extract text from a document with Mistral OCR
    Ocr(ocr::OcrArgs),
    /// Generate a 3D model from text or an image
    #[command(name = "3d")]
    ThreeD(three_d::ThreeDArgs),
    /// Generate text with a model
    Text(media::TextArgs),
    /// Generate images
    #[command(
        subcommand_precedence_over_arg = true,
        args_conflicts_with_subcommands = true
    )]
    Image(media::ImageArgs),
    /// Generate a video
    Video(media::VideoArgs),
    /// Generate speech
    Speech(media::SpeechArgs),
    /// Transcribe an audio file
    Transcribe(media::TranscribeArgs),
    /// Generate or install shell completions
    Completions {
        /// Shell to generate for, or install to configure your shell
        target: shell_completion::CompletionTarget,
        /// Shell to configure (defaults to the login shell)
        #[arg(long)]
        shell: Option<shell_completion::InstallShell>,
    },
    /// View agent logs
    Logs {
        /// Date to view: "today" (default), "yesterday", or YYYY-MM-DD
        #[arg(default_value = "today")]
        date: String,
        /// Follow log output in real-time (like tail -f)
        #[arg(short, long)]
        follow: bool,
        /// Number of lines to show (default: 50)
        #[arg(short = 'n', long)]
        lines: Option<usize>,
    },
    /// Remove expired data (logs, sessions, display logs)
    Clean {
        /// Retention period in days (default: 7)
        #[arg(long, default_value = "7")]
        days: u64,
        /// Don't actually delete, just show what would be removed
        #[arg(short, long)]
        dry_run: bool,
    },
}

#[derive(Subcommand)]
enum LoginProvider {
    /// Sign in with a ChatGPT plan
    #[cfg(feature = "openai-login")]
    Openai,
    /// Sign in to xAI Grok with a registered OAuth client
    Xai(xai_login::XaiLoginArgs),
    /// Sign in with GitHub Copilot CLI
    Copilot,
    /// Sign in with a MiniMax Token Plan
    #[command(name = "minimax-token-plan")]
    MiniMaxTokenPlan {
        /// MiniMax account region
        #[arg(long, value_enum, default_value = "global")]
        region: provider::minimax::Region,
    },
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> Result<()> {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();

    let log_dir = crate::paths::state_dir()
        .unwrap_or_else(|_| std::env::temp_dir().join("flashmind"))
        .join("logs");
    std::fs::create_dir_all(&log_dir).ok();
    let file_appender = tracing_appender::rolling::daily(&log_dir, "flsh.log");
    let filter =
        tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into());

    // The file always, and stderr as well when asked for. Under a supervisor or
    // in a container the file is somewhere nobody looks, and the whole point of
    // RUST_LOG_STDERR is that `docker logs` shows what the run did.
    //
    // Off by default because stderr is also where the resume hint and the token
    // count go, and an interactive session should not have log lines in the way.
    use tracing_subscriber::layer::SubscriberExt as _;
    use tracing_subscriber::util::SubscriberInitExt as _;
    let to_file = tracing_subscriber::fmt::layer()
        .with_target(false)
        .with_ansi(false)
        .with_writer(file_appender);
    let stderr_requested = std::env::var("RUST_LOG_STDERR")
        .map(|value| !value.is_empty() && value != "0")
        .unwrap_or(false);
    let to_stderr = stderr_requested.then(|| {
        tracing_subscriber::fmt::layer()
            .with_target(false)
            .with_ansi(false)
            .with_writer(std::io::stderr)
    });
    tracing_subscriber::registry()
        .with(filter)
        .with(to_file)
        .with(to_stderr)
        .init();

    let original_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = ratatui::crossterm::terminal::disable_raw_mode();
        let _ = ratatui::crossterm::execute!(
            io::stdout(),
            ratatui::crossterm::event::DisableMouseCapture,
            ratatui::crossterm::event::DisableBracketedPaste,
            ratatui::crossterm::event::DisableFocusChange,
            ratatui::crossterm::terminal::LeaveAlternateScreen
        );
        let _ = ratatui::crossterm::execute!(io::stdout(), ratatui::crossterm::cursor::Show);
        original_hook(info);
    }));

    let mut cli = Cli::parse();
    cli.check_flags()?;
    if cli.prompt.as_deref() == Some("-") {
        cli.prompt = Some(media::input_text(None)?);
    }
    match cli.command {
        Some(Command::Decide(ref args)) => {
            let mut config = cli.apply_provider_overrides(load_config()?);
            if let Some(key) = &cli.api_key {
                config
                    .legacy_keys
                    .insert("openrouter_api_key".into(), key.clone());
            }
            return decide::run(args, cli.model.as_deref(), &config).await;
        }
        #[cfg(feature = "acp")]
        Some(Command::Acp { .. }) => {
            let config = config::LiveConfig::load(&cli)?;
            let titles = session_title::TitleWriter::new(&cli, &config.current(&cli))?;
            return acp::run(acp::FlshOpener::new(cli, config, titles)).await;
        }
        Some(Command::Login {
            provider: LoginProvider::MiniMaxTokenPlan { region },
        }) => return provider::minimax::login(region).await,
        #[cfg(feature = "openai-login")]
        Some(Command::Login {
            provider: LoginProvider::Openai,
        }) => return openai_login::login().await,
        Some(Command::Login {
            provider: LoginProvider::Xai(args),
        }) => return xai_login::login(args).await,
        Some(Command::Login {
            provider: LoginProvider::Copilot,
        }) => return provider::login_copilot(&load_config()?).await,
        #[cfg(feature = "self-update")]
        Some(Command::Update) => return update::run().await,
        Some(Command::Setup) => {
            return run_setup(&cli.apply_provider_overrides(load_config()?)).await;
        }
        Some(Command::Resume {
            ref session_id,
            all,
        }) => {
            return run_resume(
                &cli,
                &cli.apply_provider_overrides(load_config()?),
                all,
                session_id.as_ref(),
            )
            .await;
        }
        Some(Command::Models {
            ref provider,
            ref provider_filter,
            ref feature,
            output,
            ref providers_for,
            json,
        }) => {
            let config = cli.apply_provider_overrides(load_config()?);
            if let Some(model) = providers_for {
                return models::run_providers(model, json, &config).await;
            }
            return models::run(
                provider_filter.as_ref().or(provider.as_ref()),
                match feature {
                    Some(feature) => Some(*feature),
                    None => cli.model.as_deref().map(str::parse).transpose()?,
                },
                output,
                &config,
            )
            .await;
        }
        Some(Command::Tools) => {
            let config = cli.apply_provider_overrides(load_config()?);
            return list_tools(&cli, &config).await;
        }
        Some(Command::Voices { ref provider }) => {
            let config = cli.apply_provider_overrides(load_config()?);
            provider::ensure_non_interactive_allowed(provider, &config)?;
            let llm = build_provider(provider, &config)?;
            let voices =
                tokio::time::timeout(std::time::Duration::from_secs(15), llm.list_voices(""))
                    .await
                    .map_err(|_| anyhow::anyhow!("voice listing timed out"))?
                    .ok_or_else(|| anyhow::anyhow!("could not list voices for {provider}"))?;
            for voice in voices {
                println!("{}\t{}", voice.id, voice.name);
            }
            return Ok(());
        }
        Some(Command::Ocr(ref args)) => {
            let config = cli.apply_provider_overrides(load_config()?);
            return ocr::run(args, cli.model.as_deref(), &config).await;
        }
        Some(Command::ThreeD(ref args)) => {
            let model = media_model(&cli)?;
            let config = cli.apply_provider_overrides(load_config()?);
            return three_d::run(&model, &config, args.clone()).await;
        }
        Some(Command::Text(ref args)) => {
            let (model, provider) = media_provider(&cli)?;
            return media::text(provider.as_ref(), model, args.clone()).await;
        }
        Some(Command::Image(ref args)) => {
            let (model, provider) = media_provider(&cli)?;
            match &args.command {
                Some(media::ImageCommand::Edit(edit)) => {
                    return media::image_edit(&provider, &model, edit.clone()).await;
                }
                Some(media::ImageCommand::Gen(generation)) => {
                    return media::image(&provider, &model, generation.clone()).await;
                }
                None => {
                    return media::image(&provider, &model, args.generation.clone()).await;
                }
            }
        }
        Some(Command::Video(ref args)) => {
            let (model, provider) = media_provider(&cli)?;
            return media::video(provider.as_ref(), &model, args.clone()).await;
        }
        Some(Command::Speech(ref args)) => {
            let (model, provider) = media_provider(&cli)?;
            return media::speech(provider.as_ref(), &model, args.clone()).await;
        }
        Some(Command::Transcribe(ref args)) => {
            anyhow::ensure!(
                cli.extra_args.is_empty(),
                "--extra-args is not supported for multipart transcription; use --provider-options with OpenRouter"
            );
            let model = media_model(&cli)?;
            if model.provider == flashmind_types::Provider::OpenRouter {
                let config = cli.apply_provider_overrides(load_config()?);
                let key = config
                    .api_key_for(&model.provider)
                    .ok_or_else(|| anyhow::anyhow!("OpenRouter API key required"))?;
                let provider = provider::openrouter_provider(key, &config);
                return media::transcribe(&provider, &model, args.clone()).await;
            }
            let (_, provider) = media_provider(&cli)?;
            return media::transcribe_compatible(provider.as_ref(), &model, args.clone()).await;
        }
        Some(Command::Completions { target, shell }) => {
            if let Some(target_shell) = target.shell() {
                anyhow::ensure!(
                    shell.is_none(),
                    "--shell is only valid with completions install"
                );
                shell_completion::generate(target_shell, io::stdout())?;
            } else {
                shell_completion::install(shell).await?;
            }
            return Ok(());
        }
        Some(Command::Logs {
            date,
            follow,
            lines,
        }) => {
            return run_logs(date, follow, lines);
        }
        Some(Command::Clean { days, dry_run }) => {
            return run_clean(days, dry_run).await;
        }
        Some(Command::Mcp(args)) => return mcp::run(args).await,
        None => {}
    }

    let config = cli.apply_provider_overrides(load_config()?);
    let model = resolve_model(&cli, &config)?;
    let titles = session_title::TitleWriter::new(&cli, &config)?;
    let session_key = session::new_session_key();
    let mut startup = start_session(&cli, &config, &model, &std::env::current_dir()?, true).await?;

    let store = if cli.ephemeral {
        session::open_ephemeral_store().await?
    } else {
        session::open_session_store().await?
    };

    let mut conversation = session::new_conversation(&startup.system_prompt);
    let writer = store.claim_writer(&session_key)?;
    if let Some(prompt) = cli.prompt {
        let Startup {
            mut agent,
            subagents,
            tool_sync,
            pricing,
            jobs,
            mcp_failures,
            ..
        } = startup;
        for notice in config.unknown_keys_notice().iter().chain(&mcp_failures) {
            eprintln!("{notice}");
        }
        subagents.set_child_transcripts(Arc::new(session::ChildSaver::new(
            store.clone(),
            &session_key,
        )));
        let presence =
            presence::Presence::open(&session_key, agent.working_dir().unwrap_or(Path::new(".")));
        // The title is written while the turn runs. An ephemeral session is
        // never listed, so it gets none.
        let title = titles
            .titler(&agent)
            .filter(|_| !cli.ephemeral)
            .map(|titler| {
                let (prompt, key) = (prompt.clone(), session_key.clone());
                let (store, updates) = (store.clone(), presence.updates());
                tokio::spawn(async move {
                    let to = session_title::Destination {
                        key: &key,
                        store: Some(&store),
                        presence: &updates,
                    };
                    session_title::write(&titler, &prompt, to).await
                })
            });
        store.update_model(&session_key, &model).await?;
        if let Some(dir) = agent.working_dir().filter(|dir| dir.to_str().is_some()) {
            store.update_working_dir(&session_key, dir).await?;
        }
        let result = run_oneshot(
            &mut agent,
            &mut conversation,
            OneShot {
                prompt,
                json: cli.json,
                final_check: config
                    .final_check
                    .unwrap_or(false)
                    .then_some(prompt::FINAL_CHECK),
                jobs: Some(jobs.clone()),
                subagents: Some(subagents.clone()),
            },
            &pricing,
            &store,
            &session_key,
        )
        .await;
        // A failed run can be resumed too, where it stopped.
        let saved = match agent.working_dir().filter(|dir| dir.to_str().is_some()) {
            Some(dir) => store.update_working_dir(&session_key, dir).await,
            None => Ok(()),
        };
        if let Some(title) = title {
            if result.is_err() {
                // It asks the model that just failed.
                title.abort();
            }
            let _ = title.await;
        }
        if !cli.ephemeral {
            eprintln!("Resume: flsh resume {session_key}");
        }
        presence.shutdown().await;
        tool_sync.shutdown().await;
        result?;
        saved?;
        let running = jobs.running();
        if running > 0 {
            eprintln!("Left {running} background process(es) running.");
            drop(writer);
            io::stdout().flush()?;
            io::stderr().flush()?;
            // Returning would drop the runtime, and with it the jobs, which
            // kill their processes when dropped.
            std::process::exit(0);
        }
    } else {
        run_interactive(
            &mut startup,
            &mut conversation,
            &store,
            &config,
            SessionState {
                writer,
                ephemeral: cli.ephemeral,
                session_key,
                usage: SessionUsage::default(),
                last_usage: None,
                titles,
            },
        )
        .await?;
    }

    Ok(())
}

/// Print each tool a new session gets, with what it does.
async fn list_tools(cli: &Cli, config: &Config) -> Result<()> {
    let model = resolve_model(cli, config)?;
    let startup = start_session(cli, config, &model, &std::env::current_dir()?, true).await?;
    for failure in &startup.mcp_failures {
        eprintln!("{failure}");
    }
    startup.tool_sync.shutdown().await;
    let mut stdout = io::stdout().lock();
    for (name, description) in startup.agent.tools().list_with_descriptions() {
        writeln!(stdout, "{name}\t{}", short_description(description))?;
    }
    Ok(())
}

fn media_model(cli: &Cli) -> Result<Model> {
    let raw = cli
        .model
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("pass a model with --model provider:name"))?;
    let qualified = if raw.contains(':') {
        raw.to_owned()
    } else {
        format!("openrouter:{raw}")
    };
    qualified.parse().map_err(Into::into)
}

fn media_provider(cli: &Cli) -> Result<(Model, Arc<dyn flashmind_types::LlmProvider>)> {
    let model = media_model(cli)?;
    let config = cli.apply_provider_overrides(load_config()?);
    provider::ensure_non_interactive_allowed(&model.provider, &config)?;
    let provider = build_provider(&model.provider, &config)?;
    Ok((model, provider))
}

/// Agent, tools and model details shared by new and resumed sessions.
pub(crate) struct Startup {
    pub subagents: Arc<AgentManager>,
    pub agent: Agent,
    pub tool_sync: ToolSync,
    pub skill_provider: Arc<RwLock<DiskSkillProvider>>,
    pub system_prompt: String,
    pub reasoning: ReasoningLevel,
    pub pricing: ModelPricing,
    pub context_window: Option<u32>,
    pub always_skills: AlwaysOnSkills,
    pub jobs: Jobs,
    /// Commands that wait for the user, unless nobody can answer.
    pub questions: Option<command_rules::Questions>,
    /// The MCP servers that did not start, for the user.
    pub mcp_failures: Vec<String>,
}

/// Build the provider, tools, system prompt and agent for `model`, tagging
/// requests with the cache key of `cwd`. Without `subagent_tools` the model
/// gets none of the tools that spawn or control agents.
#[allow(
    clippy::await_holding_invalid_type,
    reason = "dropped before the next await"
)]
pub(crate) async fn start_session(
    cli: &Cli,
    config: &Config,
    model: &Model,
    cwd: &Path,
    subagent_tools: bool,
) -> Result<Startup> {
    if cli.prompt.is_some() {
        provider::ensure_non_interactive_allowed(&model.provider, config)?;
        if let Some(vm) = config
            .vision_model
            .as_deref()
            .and_then(|s| s.parse::<Model>().ok())
        {
            provider::ensure_non_interactive_allowed(&vm.provider, config)?;
        }
    }
    let provider = build_provider(&model.provider, config)?;

    let reasoning = config.reasoning.unwrap_or(ReasoningLevel::Off);
    let llm_config = AgentLlmConfig::new(model.clone())
        .with_reasoning(reasoning)
        .with_session_id(session::cache_key(cwd)?);

    let ToolSetup {
        subagents,
        registry: mut tools,
        events,
        sync: tool_sync,
        skill_provider,
        jobs,
    } = build_tools(config, provider.clone(), llm_config.clone()).await;
    if cli.prompt.is_some() {
        // A one-shot run ends with its answer; a server it started is meant to
        // stay up, so its jobs outlive it (see the end of `main`).
        jobs.outlive_session();
        // Nobody can move a long command to the background by hand, so a
        // command that would otherwise hold the turn moves there by itself.
        jobs.background_after(std::time::Duration::from_secs(45));
    }

    let (mcp_instructions, failures) = match tool_sync
        .connect_available_servers(
            &config.mcp_servers,
            cwd,
            Some(&mcp::credentials()?),
            &mut tools,
        )
        .await
    {
        Ok(connected) => connected,
        Err(error) => return Err(mcp::explain(error).await),
    };
    let mcp_failures = mcp::describe_failures(failures).await;
    if let Some(allowed) = cli.tools.as_deref()
        && !allowed.iter().any(|name| name == "all")
    {
        let names: Vec<String> = allowed
            .iter()
            .filter_map(|name| tools.get(name).map(|tool| tool.name().to_string()))
            .collect();
        tools.retain(|name| names.iter().any(|allowed| allowed == name));
    }
    if !subagent_tools {
        remove_subagent_tools(&mut tools);
    }
    // The filters above can remove deferred tools or the search itself.
    flashmind_tools::tool_search::register_tool_search(&mut tools);
    let log = match &cli.log_all_tools {
        Some(path) => Some(tool_log::ToolCallLog::open(path).await?),
        None => None,
    };
    let mut questions = None;
    if !config.command_rules.is_empty() {
        let mut gate = command_rules::ExecGate::new(config.command_rules.clone(), log);
        if cli.prompt.is_none() {
            questions = Some(gate.ask());
        }
        tools.set_gate(Arc::new(gate));
    } else if let Some(log) = log {
        tools.set_gate(Arc::new(log));
    }
    tool_sync.sync(&mut tools).await;

    let custom_prompt = cli.system.as_deref().or(config.system_prompt.as_deref());
    let (mut system_prompt, with_environment) = match &cli.command {
        #[cfg(feature = "acp")]
        Some(Command::Acp { system }) => {
            let mut prompt = prompt::default_prompt(&tools);
            for custom in [
                config.system_prompt.as_deref(),
                cli.system.as_deref(),
                system.as_deref(),
            ]
            .into_iter()
            .flatten()
            .filter(|prompt| !prompt.trim().is_empty())
            {
                prompt.push_str("\n\n");
                prompt.push_str(custom);
            }
            (prompt, true)
        }
        _ => match custom_prompt {
            Some(prompt) => (prompt.to_owned(), false),
            None => (prompt::default_prompt(&tools), true),
        },
    };
    if cli.prompt.is_some() {
        system_prompt.push_str(prompt::ONESHOT_INSTRUCTIONS);
    }
    system_prompt.push_str(&project_instructions(
        cwd,
        global_level(),
        is_claude_model(model),
    ));
    let skills = skill_provider.read().await;
    let always_skills = always_on_skills(
        &*skills,
        config.always_skills.as_deref().unwrap_or_default(),
        &skill_flag_dirs()?,
    );
    system_prompt.push_str(&skill_instructions(
        &skill_index(&*skills, config, &always_skills.loaded),
        tools.contains("skill_load"),
    ));
    drop(skills);
    if tools.contains("delegate") {
        system_prompt.push_str(&crate::agents::AgentStore::open()?.instructions(true));
    }
    system_prompt.push_str(&flashmind_tools::tool_search::deferred_tools_prompt(&tools));
    system_prompt.push_str(&prompt::mcp_instructions(&mcp_instructions));
    system_prompt.push_str(&always_skills.prompt);
    // Last, so the date and branch do not split the prefix sessions share.
    if with_environment {
        system_prompt.push_str(&prompt::environment(cwd));
    }

    let auto_compact = config.auto_compact_for(model);
    let tool_reminder = if cli.prompt.is_some() {
        String::new()
    } else {
        prompt::tool_reminder(&tools)
    };
    let mut agent = Agent::builder(provider.clone())
        .periodic_reminder(tool_reminder)
        // A one-shot run has no user waiting for progress, so it gets time nudges instead.
        .user_update_reminder(if cli.prompt.is_some() {
            prompt::ONESHOT_TIME_REMINDER
        } else {
            prompt::USER_UPDATE_REMINDER
        })
        .tools(tools)
        .background_events(events)
        .llm(llm_config)
        .auto_compact(auto_compact.enabled)
        .compact_at_tokens(auto_compact.tokens)
        .compaction_override(config.compaction_override)
        .working_dir(cwd.to_path_buf())
        .allow_parallel_tool_calls(true)
        .build_sync();

    let mut pricing = ModelPricing::default();
    let mut context_window = None;
    if cli.prompt.is_some() {
        agent.refresh_features().await;
        pricing = fetch_pricing(&provider, model).await;
        context_window = provider.context_window(model).await;
    }

    Ok(Startup {
        subagents,
        agent,
        tool_sync,
        skill_provider,
        system_prompt,
        reasoning,
        pricing,
        context_window,
        always_skills,
        jobs,
        questions,
        mcp_failures,
    })
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn copilot_login_is_a_provider_subcommand() {
        let cli = Cli::try_parse_from(["flsh", "login", "copilot"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Login {
                provider: LoginProvider::Copilot,
            })
        ));
    }

    #[test]
    fn image_edit_command_accepts_multiple_images_and_global_options() {
        let cli = Cli::try_parse_from([
            "flsh",
            "image",
            "edit",
            "-m",
            "venice:example-edit",
            "--image",
            "base.webp",
            "--image",
            "https://example.com/second.png",
            "--resolution",
            "2K",
            "-o",
            "result.png",
            "change the sky",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Image(media::ImageArgs {
                command: Some(media::ImageCommand::Edit(_)),
                ..
            }))
        ));
        assert!(
            Cli::try_parse_from([
                "flsh",
                "image",
                "edit",
                "-m",
                "venice:example-edit",
                "change the sky"
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "flsh",
                "image",
                "-m",
                "venice:example",
                "generate a landscape"
            ])
            .is_ok()
        );
    }

    #[test]
    fn image_gen_command_accepts_generation_options() {
        let cli = Cli::try_parse_from([
            "flsh",
            "image",
            "gen",
            "-m",
            "venice:example",
            "--size",
            "1K",
            "-o",
            "result.png",
            "generate a landscape",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Image(media::ImageArgs {
                command: Some(media::ImageCommand::Gen(_)),
                ..
            }))
        ));
    }

    #[test]
    fn a_prompt_takes_no_command() {
        for command in [
            #[cfg(feature = "acp")]
            vec!["acp"],
            vec!["resume", "0a1b2c3d"],
            vec!["setup"],
            vec!["models"],
            vec!["text", "hello"],
        ] {
            let parse = |flags: &[&str]| {
                Cli::try_parse_from([&["flsh"], flags, command.as_slice()].concat()).unwrap()
            };
            let error = parse(&["-p", "x"]).check_flags().unwrap_err().to_string();
            assert!(error.contains("flsh -p PROMPT"), "{error}");
            assert!(error.contains("flsh resume"), "{error}");
            parse(&[]).check_flags().unwrap();
        }
        // `-p` after `models` names a provider.
        let cli = Cli::try_parse_from(["flsh", "models", "-p", "openrouter"]).unwrap();
        cli.check_flags().unwrap();
        let cli = Cli::try_parse_from(["flsh", "-p", "x", "--ephemeral"]).unwrap();
        cli.check_flags().unwrap();
    }

    #[test]
    fn extra_args_parse_json_values_and_reject_managed_fields() {
        let cli = Cli::try_parse_from([
            "flsh",
            "image",
            "-m",
            "venice:example",
            "-e",
            "lora_strength=50",
            "-e",
            r#"negative_prompt="clouds,rain""#,
            "-e",
            "enhance_prompt=true",
            "example",
        ])
        .unwrap();
        let config = cli.apply_provider_overrides(Config::default());
        assert_eq!(config.endpoint_override.extra_args["lora_strength"], 50);
        assert_eq!(
            config.endpoint_override.extra_args["negative_prompt"],
            "clouds,rain"
        );
        assert_eq!(config.endpoint_override.extra_args["enhance_prompt"], true);
        for bad in ["negative_prompt=clouds", "model=1", "=1", "bad key=1"] {
            assert!(
                Cli::try_parse_from([
                    "flsh",
                    "image",
                    "-m",
                    "venice:example",
                    "-e",
                    bad,
                    "example"
                ])
                .is_err()
            );
        }
    }

    #[test]
    fn generation_commands_accept_provider_models_and_options() {
        for args in [
            vec![
                "flsh",
                "image",
                "-m",
                "openrouter:example/image",
                "--aspect-ratio",
                "1:1",
                "prompt",
            ],
            vec![
                "flsh",
                "video",
                "-m",
                "openrouter:example/video",
                "--duration",
                "5",
                "prompt",
            ],
            vec![
                "flsh",
                "speech",
                "-m",
                "openrouter:example/speech",
                "--voice",
                "example",
                "hello",
            ],
            vec![
                "flsh",
                "transcribe",
                "-m",
                "openrouter:example/stt",
                "audio.mp3",
                "--timestamps",
                "segment,word",
            ],
            vec![
                "flsh",
                "text",
                "-m",
                "example/text",
                "--reasoning",
                "high",
                "hello",
            ],
        ] {
            let cli = Cli::try_parse_from(args).unwrap();
            assert_eq!(
                media_model(&cli).unwrap().provider,
                flashmind_types::Provider::OpenRouter
            );
        }
    }

    #[test]
    fn transcription_rejects_invalid_provider_options() {
        for options in ["[]", "null", r#"{"example":true}"#] {
            assert!(
                Cli::try_parse_from([
                    "flsh",
                    "transcribe",
                    "-m",
                    "openrouter:example/stt",
                    "audio.mp3",
                    "--provider-options",
                    options,
                ])
                .is_err()
            );
        }
    }

    #[test]
    fn decide_accepts_model_and_input_file() {
        let cli = Cli::try_parse_from(["flsh", "decide", "-m", "jev-1.13", "request.json"])
            .expect("valid decide command");
        assert_eq!(cli.model.as_deref(), Some("jev-1.13"));
        assert!(matches!(cli.command, Some(Command::Decide(_))));
    }

    #[test]
    fn three_d_command_accepts_text_or_image() {
        let cli = Cli::try_parse_from([
            "flsh",
            "3d",
            "-m",
            "meshy:example",
            "-o",
            "model.glb",
            "--texture",
            "a chair",
        ])
        .unwrap();
        assert!(matches!(cli.command, Some(Command::ThreeD(_))));
        assert_eq!(media_model(&cli).unwrap().provider.to_string(), "meshy");
        assert!(
            Cli::try_parse_from([
                "flsh",
                "3d",
                "-m",
                "tripo:example",
                "-o",
                "model.glb",
                "--image",
                "input.png",
                "--image",
                "left.png"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "flsh",
                "3d",
                "-m",
                "tripo:example",
                "-o",
                "model.glb",
                "--image",
                "input.png",
                "extra text"
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from(["flsh", "3d", "-m", "tripo:example", "-o", "model.glb"]).is_err()
        );
    }

    #[test]
    fn three_d_rig_options_require_a_rig_and_accept_existing_models() {
        assert!(
            Cli::try_parse_from([
                "flsh",
                "3d",
                "-m",
                "meshy:latest",
                "--rig",
                "--rig-model",
                "input.glb",
                "--remesh",
                "--height",
                "1.8",
                "-o",
                "rigged.glb"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "flsh",
                "3d",
                "-m",
                "meshy:latest",
                "--rig-model",
                "input.glb",
                "-o",
                "rigged.glb"
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "flsh",
                "3d",
                "-m",
                "meshy:latest",
                "--remesh",
                "-o",
                "model.glb",
                "character"
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "flsh",
                "3d",
                "-m",
                "meshy:latest",
                "--rig",
                "--rig-model",
                "input.glb",
                "--image",
                "image.png",
                "-o",
                "rigged.glb"
            ])
            .is_err()
        );
    }

    #[test]
    fn elevenlabs_voice_and_speech_commands_parse() {
        let cli = Cli::try_parse_from(["flsh", "voices", "elevenlabs"]).unwrap();
        assert!(
            matches!(cli.command, Some(Command::Voices { provider: flashmind_types::Provider::Custom(ref name) }) if name == "elevenlabs")
        );
        let cli = Cli::try_parse_from([
            "flsh",
            "speech",
            "-m",
            "elevenlabs:example-model",
            "--voice",
            "example-voice",
            "hello",
        ])
        .unwrap();
        assert_eq!(
            media_model(&cli).unwrap().provider.to_string(),
            "elevenlabs"
        );
    }

    #[test]
    fn completion_install_accepts_a_shell_override() {
        let cli =
            Cli::try_parse_from(["flsh", "completions", "install", "--shell", "fish"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Completions {
                target: shell_completion::CompletionTarget::Install,
                shell: Some(shell_completion::InstallShell::Fish)
            })
        ));
        assert!(Cli::try_parse_from(["flsh", "completions", "zsh"]).is_ok());
    }

    #[test]
    fn shell_completions_include_commands_options_and_provider_suggestions() {
        for shell in [
            clap_complete::Shell::Zsh,
            clap_complete::Shell::Bash,
            clap_complete::Shell::Fish,
        ] {
            let mut script = Vec::new();
            shell_completion::generate(shell, &mut script).unwrap();
            let script = String::from_utf8(script).unwrap();
            for item in [
                "models",
                "3d",
                "install",
                "speech",
                "reference",
                "elevenlabs",
                "venice",
                "wav",
            ] {
                assert!(script.contains(item), "{shell:?} is missing {item}");
            }
        }
        let cli = Cli::try_parse_from(["flsh", "models", "example-provider"]).unwrap();
        assert!(
            matches!(cli.command, Some(Command::Models { provider: Some(flashmind_types::Provider::Custom(ref name)), .. }) if name == "example-provider")
        );
    }

    #[test]
    fn models_command_accepts_an_optional_provider() {
        let cli = Cli::try_parse_from(["flsh", "models"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Models { provider: None, .. })
        ));
        let cli = Cli::try_parse_from(["flsh", "models", "openrouter"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Models {
                provider: Some(flashmind_types::Provider::OpenRouter),
                ..
            })
        ));
        let cli =
            Cli::try_parse_from(["flsh", "models", "openrouter", "-m", "image-to-video"]).unwrap();
        assert_eq!(cli.model.as_deref(), Some("image-to-video"));
        for name in ["image_to_video", "image-to-video"] {
            let cli =
                Cli::try_parse_from(["flsh", "models", "-p", "openrouter", "-f", name]).unwrap();
            assert!(
                matches!(cli.command, Some(Command::Models { provider_filter: Some(flashmind_types::Provider::OpenRouter), feature: Some(ref feature), .. }) if *feature == flashmind_types::ModelCategory::ImageToVideo)
            );
        }
        let cli =
            Cli::try_parse_from(["flsh", "models", "-f", "tools", "--output", "text"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Models {
                output: Some(models::Output::Text),
                ..
            })
        ));
        let cli = Cli::try_parse_from([
            "flsh",
            "models",
            "--providers",
            "openrouter:anthropic/claude-opus-5.5",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Some(Command::Models {
                providers_for: Some(ref model),
                json: true,
                ..
            }) if model == "openrouter:anthropic/claude-opus-5.5"
        ));
    }

    #[tokio::test]
    async fn sessions_in_one_directory_share_a_cacheable_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let cli = Cli::try_parse_from(["flsh"]).unwrap();
        let model = "ollama:example".parse().unwrap();
        let startup = start_session(&cli, &Config::default(), &model, dir.path(), true)
            .await
            .unwrap();
        assert_eq!(
            startup.agent.llm().session_id,
            Some(session::cache_key(dir.path()).unwrap())
        );
        // The date and branch differ between sessions, so they come last.
        let environment = prompt::environment(dir.path());
        assert!(startup.system_prompt.ends_with(&environment));
        assert_eq!(startup.system_prompt.matches("# Environment").count(), 1);
        startup.tool_sync.shutdown().await;
    }

    #[tokio::test]
    async fn command_rules_refuse_in_a_oneshot_run_and_ask_otherwise() {
        let dir = tempfile::tempdir().unwrap();
        let model = "ollama:example".parse().unwrap();
        let ruled: Config = toml::from_str(
            "[[command_rules]]\nprefix = ['touch']\naction = 'ask'\nreason = 'no new files'",
        )
        .unwrap();
        for (args, config, asks) in [
            (vec!["flsh", "-p", "x"], &ruled, false),
            (vec!["flsh"], &ruled, true),
            (vec!["flsh"], &Config::default(), false),
        ] {
            let cli = Cli::try_parse_from(args).unwrap();
            let startup = start_session(&cli, config, &model, dir.path(), true)
                .await
                .unwrap();
            assert_eq!(startup.questions.is_some(), asks);
            let gated = !config.command_rules.is_empty();
            let tools = startup.agent.tools();
            assert_eq!(tools.gate().is_some(), gated);
            if gated && !asks {
                let cancel = tokio_util::sync::CancellationToken::new();
                for (name, arguments) in [
                    ("bash", serde_json::json!({"command": "touch a"})),
                    (
                        "js",
                        serde_json::json!({"code": "return await tools.exec({command: 'touch a'})"}),
                    ),
                ] {
                    let call = flashmind_types::ToolCall {
                        id: "1".into(),
                        name: name.into(),
                        arguments,
                    };
                    let result = tools
                        .execute(&call, Some(&dir.path().to_path_buf()), &cancel)
                        .await;
                    assert!(
                        result.output().contains("no new files"),
                        "{}",
                        result.output()
                    );
                    assert!(!dir.path().join("a").exists());
                }
            }
            startup.tool_sync.shutdown().await;
        }
    }

    #[tokio::test]
    async fn sessions_without_subagent_tools_are_not_told_to_delegate() {
        use flashmind_tools::subagent::SUBAGENT_TOOL_NAMES;

        let dir = tempfile::tempdir().unwrap();
        let cli = Cli::try_parse_from(["flsh"]).unwrap();
        let model = "ollama:example".parse().unwrap();
        for subagent_tools in [true, false] {
            let startup =
                start_session(&cli, &Config::default(), &model, dir.path(), subagent_tools)
                    .await
                    .unwrap();
            let tools = startup.agent.tools().list();
            for name in SUBAGENT_TOOL_NAMES {
                assert_eq!(tools.contains(name), subagent_tools, "{name}");
            }
            assert!(tools.contains(&"exec"));
            assert_eq!(
                startup.system_prompt.contains("`delegate`:"),
                subagent_tools
            );
            startup.tool_sync.shutdown().await;
        }
    }

    #[tokio::test]
    #[cfg(feature = "acp")]
    async fn acp_system_prompt_adds_to_defaults_and_instruction_files() {
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path().join("project");
        std::fs::create_dir(&cwd).unwrap();
        std::fs::write(cwd.join("AGENTS.md"), "Example ACP project rules.").unwrap();
        std::fs::write(cwd.join("CLAUDE.md"), "Example ACP Claude rules.").unwrap();
        let model = "anthropic:claude-example".parse().unwrap();
        for (args, expected) in [
            (vec!["flsh", "acp"], vec![]),
            (
                vec!["flsh", "--system", "Example root instructions.", "acp"],
                vec!["Example root instructions."],
            ),
            (
                vec!["flsh", "acp", "--system", "Example ACP instructions."],
                vec!["Example ACP instructions."],
            ),
            (
                vec![
                    "flsh",
                    "--system",
                    "Example root instructions.",
                    "acp",
                    "--system",
                    "Example ACP instructions.",
                ],
                vec!["Example root instructions.", "Example ACP instructions."],
            ),
            (vec!["flsh", "acp", "--system", "  "], vec![]),
        ] {
            let cli = Cli::try_parse_from(args).unwrap();
            let config = Config {
                system_prompt: Some("Example configured instructions.".into()),
                legacy_keys: [(
                    "anthropic_api_key".into(),
                    crate::ApiKey("example-key".into()),
                )]
                .into(),
                ..Default::default()
            };
            let startup = start_session(&cli, &config, &model, &cwd, true)
                .await
                .unwrap();
            let system = &startup.system_prompt;
            assert!(system.starts_with("You are an agent running"));
            assert!(system.contains("Example ACP project rules."));
            assert!(system.contains("Example ACP Claude rules."));
            assert_eq!(
                system.matches("Example configured instructions.").count(),
                1
            );
            for custom in ["Example root instructions.", "Example ACP instructions."] {
                assert_eq!(
                    system.matches(custom).count(),
                    usize::from(expected.contains(&custom))
                );
            }
            startup.tool_sync.shutdown().await;
        }
    }

    #[tokio::test]
    async fn standalone_startup_connects_configured_mcp_servers() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("server.py");
        std::fs::write(
            &source,
            include_str!("../../flashmind-tools/src/mcp/test_server.py"),
        )
        .unwrap();
        let mut config: Config = toml::from_str(
            r#"
            [[mcp_servers]]
            name = "fixture"
            command = "python3"
            env = { MCP_MARKER = "standalone" }
        "#,
        )
        .unwrap();
        config.mcp_servers[0].args = vec![source.to_str().unwrap().into()];
        let restored: Config = toml::from_str(&toml::to_string(&config).unwrap()).unwrap();
        assert_eq!(restored.mcp_servers[0].env["MCP_MARKER"], "standalone");
        let cli = Cli::try_parse_from(["flsh", "--tools", "mcp__fixture__start_agent"]).unwrap();
        let startup = start_session(
            &cli,
            &config,
            &"ollama:example".parse().unwrap(),
            dir.path(),
            true,
        )
        .await
        .unwrap();
        // A server this small is sent in full, so no search is added.
        assert_eq!(
            startup.agent.tools().list(),
            vec!["mcp__fixture__start_agent"]
        );
        let cancel = flashmind_core::CancellationToken::new();
        let result = startup
            .agent
            .tools()
            .execute(
                &flashmind_types::ToolCall {
                    id: "configured-call".into(),
                    name: "mcp__fixture__start_agent".into(),
                    arguments: serde_json::json!({"task": "work"}),
                },
                None,
                &cancel,
            )
            .await;
        assert!(result.is_success(), "{}", result.output());
        assert!(result.output().contains("standalone"));
        startup.tool_sync.shutdown().await;
    }

    #[tokio::test]
    async fn interactive_startup_does_not_contact_the_model_provider() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let config = Config {
            ollama_url: Some(format!("http://{}", listener.local_addr().unwrap())),
            ..Default::default()
        };
        let cli = Cli::try_parse_from(["flsh"]).unwrap();
        let model = "ollama:example".parse().unwrap();
        tokio::select! {
            result = start_session(&cli, &config, &model, Path::new("."), true) => {
                let startup = result.unwrap();
                startup.tool_sync.shutdown().await;
            }
            connection = listener.accept() => {
                connection.unwrap();
                panic!("Interactive startup must show the UI before contacting the provider.");
            }
        }
    }

    #[test]
    fn endpoint_flags_override_config_for_chat_and_resume() {
        for command in [None, Some("resume")] {
            for key_flag in ["--api-key", "--key"] {
                let mut args = vec!["flsh"];
                if let Some(command) = command {
                    args.push(command);
                }
                args.extend([
                    "--model",
                    "openai:example-model",
                    "--base-url",
                    "https://provider.example/v1",
                    key_flag,
                    "example-key",
                ]);
                let cli = Cli::try_parse_from(args).unwrap();
                let config = cli.apply_provider_overrides(Config {
                    openai_base_url: Some("https://configured.example/v1".into()),
                    legacy_keys: [(
                        "openai_api_key".into(),
                        crate::ApiKey("configured-key".into()),
                    )]
                    .into(),
                    ..Default::default()
                });
                assert_eq!(
                    config.openai_base_url.as_deref(),
                    Some("https://provider.example/v1")
                );
                assert_eq!(
                    config.api_key_for(&flashmind_types::Provider::OpenAi),
                    Some("example-key")
                );
                let model = resolve_model(&cli, &config).unwrap();
                assert!(build_provider(&model.provider, &config).is_ok());
                assert_eq!(format!("{:?}", cli.api_key.as_ref().unwrap()), "[redacted]");
            }
        }
    }

    #[test]
    fn absent_endpoint_flags_preserve_config() {
        let cli = Cli::try_parse_from(["flsh"]).unwrap();
        let config = cli.apply_provider_overrides(Config {
            openai_base_url: Some("https://configured.example/v1".into()),
            legacy_keys: [(
                "openai_api_key".into(),
                crate::ApiKey("configured-key".into()),
            )]
            .into(),
            ..Default::default()
        });
        assert_eq!(
            config.openai_base_url.as_deref(),
            Some("https://configured.example/v1")
        );
        assert_eq!(
            config.api_key_for(&flashmind_types::Provider::OpenAi),
            Some("configured-key")
        );
        assert!(Cli::try_parse_from(["flsh", "--base-url", "invalid"]).is_err());
    }

    #[test]
    fn tool_selection_is_unrestricted_by_default_and_can_be_explicitly_filtered() {
        for args in [vec!["flsh"], vec!["flsh", "resume"]] {
            let default = Cli::try_parse_from(args).unwrap();
            assert!(default.tools.is_none());
        }
        let all = Cli::try_parse_from(["flsh", "--tools", "all"]).unwrap();
        assert_eq!(all.tools.unwrap(), ["all"]);
        for args in [
            vec!["flsh", "--tools", "read,exec"],
            vec!["flsh", "--tools", "read,exec", "resume"],
            vec!["flsh", "resume", "--tools", "read,exec", "example-session"],
        ] {
            let selected = Cli::try_parse_from(args).unwrap();
            assert_eq!(selected.tools.unwrap(), ["read", "exec"]);
        }
    }

    #[tokio::test]
    async fn alibaba_coding_plan_is_allowed_interactively_and_blocked_in_oneshot() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let dir = tempfile::tempdir().unwrap();
        let config: Config = crate::config::parse_config(
            "alibaba_api_key = 'dashscope-key'\nalibaba_coding_api_key = 'coding-key'\n",
        )
        .unwrap();
        let coding_model: Model = "alibaba-coding:qwen3-coder-plus".parse().unwrap();
        let standard_model: Model = "alibaba:qwen3.5-plus".parse().unwrap();

        let interactive = Cli::try_parse_from(["flsh"]).unwrap();
        let startup = start_session(&interactive, &config, &coding_model, dir.path(), true)
            .await
            .unwrap();
        startup.tool_sync.shutdown().await;

        let oneshot = Cli::try_parse_from(["flsh", "-p", "automated batch task"]).unwrap();
        let err = match start_session(&oneshot, &config, &coding_model, dir.path(), true).await {
            Ok(startup) => {
                startup.tool_sync.shutdown().await;
                panic!("alibaba-coding must be rejected in --prompt mode");
            }
            Err(error) => error.to_string(),
        };
        assert!(err.contains("interactive coding"), "{err}");

        let title_cli = Cli::try_parse_from([
            "flsh",
            "-p",
            "automated batch task",
            "--title-model",
            "alibaba-coding:qwen3-coder-plus",
        ])
        .unwrap();
        assert!(session_title::TitleWriter::new(&title_cli, &config).is_err());

        let vision_config = Config {
            vision_model: Some(coding_model.to_string()),
            ..config
        };
        let error = start_session(&oneshot, &vision_config, &standard_model, dir.path(), true)
            .await
            .err()
            .expect("one-shot vision requests must reject the coding plan");
        assert!(error.to_string().contains("interactive coding"));
    }
}
