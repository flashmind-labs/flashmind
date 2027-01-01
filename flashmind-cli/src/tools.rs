use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use flashmind_core::subagent::AgentManager;
use flashmind_skills::{DiskSkillProvider, SkillLoadTool, SkillProvider};
use flashmind_tools::background::{BackgroundExecTool, Jobs};
use flashmind_tools::bash::{BashTool, ShellEnv};
use flashmind_tools::persona::PersonaDelegate;
use flashmind_tools::protected::ProtectedPaths;
use flashmind_tools::{ToolBuilder, ToolSync};
use flashmind_types::tool::ToolRegistry;
use flashmind_types::{AgentEvent, AgentLlmConfig, LlmProvider, Model};
use tokio::sync::{
    RwLock,
    mpsc::{self, UnboundedReceiver},
};

use crate::config::Config;
use crate::file_tools::register_file_tools;
use crate::instructions::{global_level, is_claude_model, project_instructions};
use crate::paths::{claude_config_dir, config_dir, data_dir};
use flashmind_tools::lsp::{LspManager, LspTool};

/// `path` with a leading `~/` replaced by the home directory.
fn expand_home(path: &str) -> PathBuf {
    match (path.strip_prefix("~/"), dirs::home_dir()) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(path),
    }
}

fn compute_skill_dirs(config: &Config) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = config
        .skill_dirs
        .iter()
        .flatten()
        .map(|dir| expand_home(dir))
        .collect();
    let mut add = |dir: PathBuf| {
        if !dirs.contains(&dir) {
            dirs.push(dir);
        }
    };

    if let Ok(config) = config_dir() {
        let default_dir = config.join("skills");
        let _ = std::fs::create_dir_all(&default_dir);
        add(default_dir);
    }

    let cwd = std::env::current_dir().unwrap_or_default();
    let cwd_skills = cwd.join("skills");
    if cwd_skills.is_dir() {
        add(cwd_skills);
    }

    for root in std::iter::once(cwd.clone()).chain(dirs::home_dir()) {
        for relative in [".agents/skills", ".claude/skills", ".claude/commands"] {
            let path = root.join(relative);
            if path.is_dir() {
                add(path);
            }
        }
    }

    beep_skill_dirs(std::env::var_os("XDG_CONFIG_HOME"), dirs::home_dir())
        .into_iter()
        .for_each(&mut add);

    if let Some(claude_dir) = claude_config_dir() {
        match crate::plugins::skill_dirs(&claude_dir, &cwd) {
            Ok(plugin_dirs) => plugin_dirs.into_iter().for_each(&mut add),
            Err(error) => tracing::warn!(%error, "Claude plugin skill discovery failed"),
        }
    }

    dirs
}

/// The skills Beep keeps for the agents it runs, under `$XDG_CONFIG_HOME`
/// and `~/.config`, where they exist.
fn beep_skill_dirs(xdg_config: Option<OsString>, home: Option<PathBuf>) -> Vec<PathBuf> {
    let xdg = xdg_config
        .map(PathBuf::from)
        .filter(|path| path.is_absolute());
    let fallback = home.map(|home| home.join(".config"));
    let mut found: Vec<PathBuf> = Vec::new();
    for config in xdg.into_iter().chain(fallback) {
        let dir = config.join("beep/skills");
        if dir.is_dir() && !found.contains(&dir) {
            found.push(dir);
        }
    }
    found
}

pub struct ToolSetup {
    pub subagents: Arc<AgentManager>,
    pub registry: ToolRegistry,
    pub events: UnboundedReceiver<AgentEvent>,
    pub sync: ToolSync,
    pub skill_provider: Arc<RwLock<DiskSkillProvider>>,
    /// The background jobs `exec` starts.
    pub jobs: Jobs,
}

/// The most bytes of one tool result the model gets, about 16,000 tokens. The
/// rest is in a file the result names, or in a later part of the file read.
const MAX_RESULT_BYTES: usize = 64 * 1024;

pub fn skill_instructions(index: &str, can_load: bool) -> String {
    if index.is_empty() || !can_load {
        return String::new();
    }
    format!(
        "\n\n## Skills\n\nUse a listed skill when its description matches the task. Load its full instructions by name with `skill_load` before using it. Follow its instructions, use `read` for supporting files and `exec` for scripts, setting the working directory to the skill folder `skill_load` names when required. The user can activate a skill with `/{{skill}}`.\n{index}"
    )
}

/// Keep the model away from the files that hold keys and sign-ins.
fn protected_paths(config: &Config) -> ProtectedPaths {
    let Ok(dir) = config_dir() else {
        return ProtectedPaths::new(Path::new("/"));
    };
    let sign_in = config
        .providers
        .get("openai")
        .and_then(|openai| openai.chat_auth.as_ref())
        .and_then(|auth| auth.file.as_ref())
        .map(|file| dir.join(file));
    let xai_sign_in = config
        .providers
        .get("xai")
        .and_then(|xai| xai.chat_auth.as_ref())
        .and_then(|auth| auth.file.as_ref())
        .map(|file| dir.join(file));
    let mcp_sign_ins = data_dir().ok().map(|dir| dir.join("mcp"));
    ProtectedPaths::new(&dir).with_private(
        sign_in
            .into_iter()
            .chain(xai_sign_in)
            .chain(mcp_sign_ins)
            .chain([
                dir.join("chatgpt.json"),
                dir.join(crate::provider::minimax::CREDENTIALS_FILE),
                dir.join(crate::xai_login::XAI_CREDENTIAL_FILE),
            ]),
    )
}

async fn build_coding_tools(
    config: &Config,
    provider: Arc<dyn LlmProvider>,
    llm: AgentLlmConfig,
    skill_provider: Arc<RwLock<DiskSkillProvider>>,
) -> ToolSetup {
    let instructions = skill_instructions(
        &skill_index(&*skill_provider.read().await, config, &[]),
        true,
    );
    let protected = Arc::new(protected_paths(config));
    let vision_model: Option<Model> = config.vision_model.as_deref().and_then(|s| s.parse().ok());
    let (sender, events) = mpsc::unbounded_channel();
    let manager = Arc::new(
        AgentManager::new(config.max_agents(), 2)
            .with_event_sender(sender)
            .with_compaction_override(config.compaction_override)
            .with_project_instructions(|cwd, model| {
                project_instructions(cwd, global_level(), is_claude_model(model))
            }),
    );
    let lsp = Arc::new(LspManager::with_servers(config.lsp.clone()));
    let mut builder = ToolBuilder::new();
    // First, because a tool gets the providers known when it is added.
    if let Some(ref vm) = vision_model
        && let Ok(provider) = crate::provider::build_provider(&vm.provider, config)
    {
        let mut providers = HashMap::new();
        providers.insert(vm.provider.clone(), provider);
        builder = builder.with_providers(Arc::new(providers));
    }
    builder = builder
        .attach(vision_model.clone(), &protected)
        .worktrees(None)
        .subagents_with_instructions(manager.clone(), provider, Some(llm.clone()), instructions)
        .js()
        // No Brave key: Firecrawl covers search as well as scraping, and one
        // provider with a key is worth more than two with a half-configured one.
        .search(None, config.firecrawl_key().map(str::to_owned))
        .xai_search(
            (config.has_xai_subscription()
                || config
                    .api_key_for(&flashmind_types::Provider::Custom("xai".into()))
                    .is_some())
            .then(|| crate::provider::xai_provider(config).ok().map(Arc::new))
            .flatten(),
        );

    let (mut registry, sync) = builder.models().build_with_sync().await;
    match crate::agents::AgentStore::open() {
        Ok(store) => {
            if let Some(delegate) = registry.get("delegate").cloned() {
                registry.register(Arc::new(PersonaDelegate::new(
                    delegate,
                    Arc::new(store),
                    llm,
                )));
            }
        }
        Err(error) => tracing::warn!(%error, "persona discovery unavailable for subagents"),
    }
    let exec = BackgroundExecTool::new(Arc::new(BashTool {
        protected: protected.clone(),
        secrets: config.secrets(),
        forbidden_cmds: vec![],
        allowlist: None,
        env: ShellEnv::hiding(config.hidden_shell_vars()),
    }));
    let jobs = exec.jobs();
    registry.register(Arc::new(exec.process_tool()));
    registry.register(Arc::new(exec));
    // Names other harnesses use for their shell tool.
    for alias in crate::command_rules::EXEC_ALIASES {
        registry.alias(alias, "exec");
    }
    registry.alias("codemode", "js");
    registry.register(Arc::new(LspTool::with_manager(
        lsp.clone(),
        protected.clone(),
    )));
    register_file_tools(&mut registry, &protected, Some(lsp));
    registry.register(Arc::new(SkillLoadTool {
        provider: skill_provider.clone(),
    }));
    registry.alias("load_skill", "skill_load");
    registry.set_max_output_bytes(Some(MAX_RESULT_BYTES));
    sync.sync(&mut registry).await;
    ToolSetup {
        subagents: manager,
        registry,
        events,
        sync,
        skill_provider,
        jobs,
    }
}

pub async fn build_tools(
    config: &Config,
    provider: Arc<dyn LlmProvider>,
    llm: AgentLlmConfig,
) -> ToolSetup {
    let skill_provider = match DiskSkillProvider::discover(compute_skill_dirs(config)).await {
        Ok(provider) => provider,
        Err(error) => {
            tracing::warn!("skill discovery failed: {error}");
            DiskSkillProvider::discover(vec![])
                .await
                .expect("Skill discovery with no directories cannot fail.")
        }
    }
    .with_builtins(crate::prompt::builtin_skills());
    build_coding_tools(config, provider, llm, Arc::new(RwLock::new(skill_provider))).await
}

/// The most characters of one skill's description in the index.
const SKILL_DESCRIPTION_CHARS: usize = 200;
/// The most characters of described entries in the index. Skills past it are
/// listed by name only.
const SKILL_INDEX_BUDGET: usize = 8_000;

/// One line per skill for the system prompt, with a short description, until
/// [`SKILL_INDEX_BUDGET`]; then the rest by name. Leaves out the skills
/// `config.hidden_skills` names and `always_on`, whose full text is in the
/// prompt already.
pub fn skill_index(provider: &impl SkillProvider, config: &Config, always_on: &[String]) -> String {
    let hidden = config.hidden_skills.as_deref().unwrap_or_default();
    let mut lines = Vec::new();
    let mut used = 0;
    let mut by_name = Vec::new();
    for skill in provider.list() {
        let name = skill.meta.name.as_str();
        if always_on.iter().any(|on| on == name) || is_hidden(skill, hidden) {
            continue;
        }

        let line = match skill.meta.description.as_deref() {
            Some(description) => format!("- /{name}: {}", short_description(description)),
            None => format!("- /{name}"),
        };
        if used + line.len() > SKILL_INDEX_BUDGET {
            by_name.push(format!("/{name}"));
            continue;
        }
        used += line.len() + 1;
        lines.push(line);
    }

    if !by_name.is_empty() {
        lines.push(format!("- More, load by name: {}", by_name.join(", ")));
    }
    lines.join("\n")
}

/// Whether an entry of `hidden_skills` names `skill`: an entry with a `/` is
/// a folder the skill is in, any other its name.
fn is_hidden(skill: &flashmind_skills::Skill, hidden: &[String]) -> bool {
    hidden.iter().any(|entry| match entry.contains('/') {
        true => skill.dir.starts_with(expand_home(entry)),
        false => *entry == skill.meta.name,
    })
}

/// `description` on one line, cut at a word to [`SKILL_DESCRIPTION_CHARS`].
pub(crate) fn short_description(description: &str) -> String {
    let text = description.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= SKILL_DESCRIPTION_CHARS {
        return text;
    }

    let end = text
        .char_indices()
        .nth(SKILL_DESCRIPTION_CHARS)
        .map_or(text.len(), |(at, _)| at);
    let cut = text[..end].rfind(' ').unwrap_or(end);
    format!("{}...", text[..cut].trim_end_matches([',', ';', ':', '.']))
}

/// Instructions injected into the system prompt and their load status.
#[derive(Default)]
pub struct AlwaysOnSkills {
    pub prompt: String,
    pub loaded: Vec<String>,
    pub missing: Vec<String>,
}

/// The full instructions of configured and flagged skills, once per name.
/// Names with no matching skill are logged and skipped.
pub fn always_on_skills(
    provider: &impl SkillProvider,
    names: &[String],
    flag_dirs: &[PathBuf],
) -> AlwaysOnSkills {
    let mut names = names.to_vec();
    let mut flagged = Vec::new();
    for dir in flag_dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let Some(name) = file_name
                .to_str()
                .and_then(|name| name.strip_prefix('.'))
                .and_then(|name| name.strip_suffix("-always"))
            else {
                continue;
            };
            if !name.is_empty() && entry.path().is_file() {
                flagged.push(name.to_string());
            }
        }
    }
    flagged.sort();
    names.extend(flagged);
    let mut seen = HashSet::new();
    names.retain(|name| seen.insert(name.clone()));

    let mut out = AlwaysOnSkills::default();
    for name in &names {
        let Some(skill) = provider.get(name) else {
            tracing::warn!(skill = %name, "always-on skill not found");
            out.missing.push(name.clone());
            continue;
        };
        out.loaded.push(name.clone());
        out.prompt.push_str(&format!(
            "\n\n## Always-on skill: {name}\n\nThe rules below apply to every response in this session. The user can turn them off for the session by asking to stop them.\n\n{}",
            skill.body.trim()
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use flashmind_core::CancellationToken;
    use flashmind_llm::OllamaProvider;
    use flashmind_types::tool::ToolContext;
    use flashmind_types::{
        CompletionRequest, CompletionStream, FinishReason, Provider, Role, SessionId, StreamEvent,
        TokenUsage, ToolCall,
    };
    use serde_json::json;
    use std::sync::Mutex;

    #[test]
    fn beep_skills_are_found_under_xdg_config_and_the_home_config() {
        let xdg = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        assert!(
            beep_skill_dirs(Some(xdg.path().into()), Some(home.path().to_path_buf())).is_empty()
        );
        let xdg_skills = xdg.path().join("beep/skills");
        let home_skills = home.path().join(".config/beep/skills");
        std::fs::create_dir_all(&xdg_skills).unwrap();
        std::fs::create_dir_all(&home_skills).unwrap();
        assert_eq!(
            beep_skill_dirs(Some(xdg.path().into()), Some(home.path().to_path_buf())),
            [xdg_skills.clone(), home_skills.clone()]
        );
        assert_eq!(
            beep_skill_dirs(Some("relative".into()), Some(home.path().to_path_buf())),
            [home_skills]
        );
    }

    #[test]
    fn skill_catalog_is_hidden_when_the_loader_is_unavailable() {
        let index = "- /example: Example instructions";
        assert!(skill_instructions(index, false).is_empty());
        assert!(skill_instructions("", true).is_empty());
        let instructions = skill_instructions(index, true);
        assert!(instructions.contains(index));
        assert!(instructions.contains("`skill_load`"));
    }

    struct UsageProvider {
        requests: Mutex<Vec<CompletionRequest>>,
    }

    #[async_trait::async_trait]
    impl LlmProvider for UsageProvider {
        fn name(&self) -> &str {
            "mock"
        }
        fn provider(&self) -> Provider {
            Provider::OpenRouter
        }
        fn complete(&self, request: CompletionRequest) -> CompletionStream {
            self.requests.lock().unwrap().push(request);
            Box::pin(futures_util::stream::iter([
                Ok(StreamEvent::ContentDelta("Done.".into())),
                Ok(StreamEvent::Usage(TokenUsage {
                    prompt_tokens: 1000,
                    completion_tokens: 20,
                    total_tokens: 1020,
                    cache_read_tokens: 800,
                    cache_creation_tokens: 100,
                    cache_creation_1h_tokens: 0,
                    billed_usd: None,
                    response_model: None,
                    provider: None,
                    reasoning_tokens: 0,
                })),
                Ok(StreamEvent::Finished(FinishReason::Stop)),
            ]))
        }
    }

    /// Calls every writing tool on its first request.
    struct WritingProvider {
        requests: Mutex<Vec<CompletionRequest>>,
    }

    const WRITING_CALLS: [&str; 10] = [
        "write",
        "file_write",
        "str_replace",
        "rename",
        "exec",
        "bash",
        "command",
        "bash_exec",
        "codemode",
        "delegate",
    ];

    #[async_trait::async_trait]
    impl LlmProvider for WritingProvider {
        fn name(&self) -> &str {
            "mock"
        }
        fn provider(&self) -> Provider {
            Provider::OpenRouter
        }
        fn complete(&self, request: CompletionRequest) -> CompletionStream {
            let mut requests = self.requests.lock().unwrap();
            requests.push(request);
            let mut events = Vec::new();
            if requests.len() == 1 {
                for (index, name) in WRITING_CALLS.iter().enumerate() {
                    events.push(Ok(StreamEvent::ToolCallStart {
                        index,
                        id: format!("call-{index}"),
                        name: (*name).into(),
                    }));
                    events.push(Ok(StreamEvent::ToolCallDelta {
                        index,
                        arguments: "{}".into(),
                    }));
                }
                events.push(Ok(StreamEvent::Finished(FinishReason::ToolCalls)));
            } else {
                events.push(Ok(StreamEvent::ContentDelta("Done.".into())));
                events.push(Ok(StreamEvent::Finished(FinishReason::Stop)));
            }
            Box::pin(futures_util::stream::iter(events))
        }
    }

    #[tokio::test]
    async fn read_only_agents_cannot_reach_writing_tools_by_any_name() {
        let provider = Arc::new(WritingProvider {
            requests: Mutex::new(Vec::new()),
        });
        let llm = AgentLlmConfig::new("openrouter:anthropic/example".parse().unwrap());
        let skills = Arc::new(RwLock::new(
            DiskSkillProvider::discover(vec![]).await.unwrap(),
        ));
        let ToolSetup {
            subagents,
            registry,
            ..
        } = build_coding_tools(&Config::default(), provider.clone(), llm, skills).await;
        let call = ToolCall {
            id: "spawn".into(),
            name: "delegate".into(),
            arguments: json!({"task": "Map the callers.", "name": "scout", "read_only": true}),
        };
        let spawned = registry
            .execute(&call, None, &CancellationToken::new())
            .await;
        assert!(spawned.is_success(), "{}", spawned.output());
        let scout = subagents.resolve("scout").await.unwrap();
        subagents.wait(scout).await.unwrap();

        let requests = provider.requests.lock().unwrap();
        let names: Vec<_> = requests[0]
            .tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        assert_eq!(names, ["find", "lsp", "read"]);
        let refused = requests[1]
            .messages
            .iter()
            .filter(|message| message.content.contains("Unknown tool"))
            .count();
        assert_eq!(refused, WRITING_CALLS.len());
    }

    #[tokio::test]
    async fn subagents_share_cache_prefix_and_current_session_and_forward_usage_once() {
        use flashmind_core::{Agent, Conversation};

        let provider = Arc::new(UsageProvider {
            requests: Mutex::new(Vec::<CompletionRequest>::new()),
        });
        let llm = AgentLlmConfig::new("openrouter:anthropic/example".parse().unwrap())
            .with_session_id("original-session".parse::<SessionId>().unwrap());
        let skills = Arc::new(RwLock::new(
            DiskSkillProvider::discover(vec![]).await.unwrap(),
        ));
        let ToolSetup {
            subagents,
            registry,
            events,
            ..
        } = build_coding_tools(&Config::default(), provider.clone(), llm.clone(), skills).await;
        let mut agent = Agent::builder(provider.clone())
            .llm(llm)
            .tools(registry)
            .background_events(events)
            .working_dir("/srv/project/.worktrees/task")
            .build_sync();
        let cancel = CancellationToken::new();
        let mut conversation = Conversation::with_system("Shared instructions.");
        let mut parent_turn = agent.run_turn(&mut conversation, &cancel);
        let mut parent_usage = 0;
        while let Some(event) = parent_turn.next().await {
            parent_usage += usize::from(matches!(event, AgentEvent::Usage(_)));
        }
        assert!(parent_turn.take_result().unwrap().is_ok());
        assert_eq!(parent_usage, 1);
        drop(parent_turn);

        for (index, task) in ["First task.", "Second task.", "New session task."]
            .iter()
            .enumerate()
        {
            if index == 2 {
                agent.llm_mut().session_id = Some("new-session".parse().unwrap());
            }
            let mut usage_events = Vec::<TokenUsage>::new();
            let mut finished = false;
            let expected_model = agent.llm().model.clone();
            let mut record = |event: AgentEvent| {
                if let AgentEvent::SpawnedEvent { model, event, .. } = event {
                    assert_eq!(model.as_ref(), Some(&expected_model));
                    match *event {
                        AgentEvent::Usage(usage) => usage_events.push(usage),
                        AgentEvent::Done(_) => finished = true,
                        _ => {}
                    }
                }
            };
            let call = ToolCall {
                id: "spawn".into(),
                name: "delegate".into(),
                arguments: json!({"task": task, "name": "worker"}),
            };
            for batch in agent.tool_batches(&[call]) {
                let mut execution = agent.execute_tool_batch(&batch, &cancel);
                while let Some(event) = execution.next().await {
                    record(event);
                }
                for done in execution.take_result().unwrap() {
                    assert!(done.result.is_success(), "{}", done.result.output());
                }
            }
            let worker = subagents.resolve("worker").await.unwrap();
            subagents.wait(worker).await.unwrap();
            for event in agent.drain_background_events() {
                record(event);
            }
            assert!(finished);
            assert_eq!(usage_events.len(), 1);
            assert_eq!(usage_events[0].cache_read_tokens, 800);
            assert_eq!(usage_events[0].cache_creation_tokens, 100);
        }
        let requests = provider.requests.lock().unwrap();
        assert_eq!(requests.len(), 4);
        assert_eq!(requests[0].session_id, requests[1].session_id);
        assert_eq!(requests[1].session_id, requests[2].session_id);
        assert_eq!(
            requests[3].session_id.as_ref().unwrap().as_str(),
            "new-session"
        );
        let system = |request: &CompletionRequest| {
            request
                .messages
                .iter()
                .find(|message| message.role == Role::System)
                .unwrap()
                .content
                .clone()
        };
        assert!(system(&requests[1]).contains("Working directory: /srv/project/.worktrees/task"));
        assert_eq!(system(&requests[1]), system(&requests[2]));
        assert_eq!(system(&requests[2]), system(&requests[3]));
        assert!(!system(&requests[1]).contains("First task."));
        assert_eq!(requests[1].messages.last().unwrap().content, "First task.");
        assert_eq!(
            serde_json::to_value(&requests[1].tools).unwrap(),
            serde_json::to_value(&requests[2].tools).unwrap()
        );
    }

    #[tokio::test]
    async fn configured_keys_are_kept_from_the_model() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let config: Config = crate::config::parse_config(
            r#"
            openrouter_api_key = "example-openrouter-key"
            firecrawl_api_key = "example-firecrawl-key"
            [providers.venice]
            api_key = "example-venice-key"
            [providers.xai]
            api_key = "example-xai-key"
            [[mcp_servers]]
            name = "docs"
            command = "docs-server"
            env = { DOCS_TOKEN = "example-docs-token", DOCS_ROOT = "/srv/example-docs" }
            "#,
        )
        .unwrap();
        let provider = Arc::new(OllamaProvider::new(None, None).unwrap());
        let llm = AgentLlmConfig::new("ollama:example".parse().unwrap());
        let skills = Arc::new(RwLock::new(
            DiskSkillProvider::discover(vec![]).await.unwrap(),
        ));
        let ToolSetup { registry, .. } = build_coding_tools(&config, provider, llm, skills).await;
        let cancel = CancellationToken::new();
        let run = |name: &str, arguments| {
            let call = ToolCall {
                id: "call".into(),
                name: name.into(),
                arguments,
            };
            let (registry, cancel) = (&registry, &cancel);
            async move { registry.execute(&call, None, cancel).await }
        };

        let shown = run(
            "exec",
            json!({"command": "echo example-openrouter-key example-venice-key example-xai-key example-docs-token /srv/example-docs"}),
        )
        .await;
        assert_eq!(
            shown.output().trim(),
            "[exit code: 0]\n[REDACTED] [REDACTED] [REDACTED] [REDACTED] /srv/example-docs"
        );
        assert!(registry.get("xai_web_search").is_some());
        assert!(registry.get("xai_x_search").is_some());

        let private = [
            config_dir().unwrap().join("config.toml"),
            config_dir().unwrap().join("chatgpt.json"),
            config_dir().unwrap().join("xai.json"),
            data_dir().unwrap().join("mcp/server.json"),
        ];
        for path in private {
            let read = run("read", json!({"path": path})).await;
            assert!(!read.is_success());
            // Never print the output: it could be a real file.
            assert!(read.output().contains("protected"));
        }
        // A missing file, so that a broken guard would send nothing.
        let path = data_dir().unwrap().join("mcp/no-such-example.json");
        let sent = run("firecrawl_parse", json!({"file_path": path})).await;
        assert!(sent.output().contains("protected"), "{}", sent.output());
    }

    #[tokio::test]
    async fn vision_model_describes_images_for_a_text_only_model() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let config = Config {
            vision_model: Some("ollama:example-vision".into()),
            ollama_url: Some(format!("http://{}", listener.local_addr().unwrap())),
            ..Config::default()
        };
        // Answers both the model lookup and the chat request.
        let server = tokio::spawn(async move {
            let body = r#"{"capabilities":["vision"],"message":{"role":"assistant","content":"A red fox."},"done":true}"#;
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let _ = socket.read(&mut [0; 4096]).await.unwrap();
                let answer = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(answer.as_bytes()).await.unwrap();
            }
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fox.png");
        std::fs::write(&path, b"\x89PNG\r\n\x1a\n").unwrap();
        // A model whose server cannot be reached counts as text-only.
        let provider =
            Arc::new(OllamaProvider::new(Some("http://127.0.0.1:1".into()), None).unwrap());
        let llm = AgentLlmConfig::new("ollama:example".parse().unwrap());
        let ToolSetup { registry, .. } = build_tools(&config, provider.clone(), llm.clone()).await;
        let call = ToolCall {
            id: "call".into(),
            name: "attach".into(),
            arguments: json!({"path": path}),
        };
        let cancel = CancellationToken::new();
        let ctx = ToolContext::new(&call.id, call.arguments.clone(), None, &cancel)
            .with_llm(&llm)
            .with_provider(provider);
        let result = registry.execute_in_context(&call, ctx).await;
        server.abort();
        assert_eq!(result.output(), "A red fox.");
    }

    #[tokio::test]
    async fn subagents_get_the_project_instructions_of_their_directory() {
        let provider = Arc::new(UsageProvider {
            requests: Mutex::new(Vec::new()),
        });
        let llm = AgentLlmConfig::new("openrouter:openai/example".parse().unwrap());
        let skills = Arc::new(RwLock::new(
            DiskSkillProvider::discover(vec![]).await.unwrap(),
        ));
        let ToolSetup {
            subagents,
            registry,
            ..
        } = build_coding_tools(&Config::default(), provider.clone(), llm.clone(), skills).await;
        let dir = tempfile::tempdir().unwrap();
        for name in ["first", "second"] {
            let cwd = dir.path().join(name);
            std::fs::create_dir(&cwd).unwrap();
            std::fs::write(cwd.join("AGENTS.md"), format!("Rules of {name}.")).unwrap();
            let call = ToolCall {
                id: name.into(),
                name: "delegate".into(),
                arguments: json!({"task": "Example task.", "name": name}),
            };
            let cancel = CancellationToken::new();
            let ctx = ToolContext::new(&call.id, call.arguments.clone(), Some(&cwd), &cancel)
                .with_llm(&llm);
            let result = registry.execute_in_context(&call, ctx).await;
            assert!(result.is_success(), "{}", result.output());
            let worker = subagents.resolve(name).await.unwrap();
            subagents.wait(worker).await.unwrap();
        }

        let requests = provider.requests.lock().unwrap();
        let count = |request: usize, text: &str| {
            let system = requests[request]
                .messages
                .iter()
                .find(|message| message.role == Role::System)
                .unwrap();
            system.content.matches(text).count()
        };
        assert_eq!(requests.len(), 2);
        assert_eq!(count(0, "Rules of first."), 1);
        assert_eq!(count(0, "Rules of second."), 0);
        assert_eq!(count(1, "Rules of first."), 0);
        assert_eq!(count(1, "Rules of second."), 1);
    }

    #[tokio::test]
    async fn no_tool_result_is_larger_than_the_limit() {
        let provider = Arc::new(OllamaProvider::new(None, None).unwrap());
        let llm = AgentLlmConfig::new("ollama:example".parse().unwrap());
        let skills = Arc::new(RwLock::new(
            DiskSkillProvider::discover(vec![]).await.unwrap(),
        ));
        let ToolSetup { registry, .. } =
            build_coding_tools(&Config::default(), provider, llm, skills).await;
        let call = ToolCall {
            id: "shell".into(),
            name: "exec".into(),
            arguments: json!({"command": "for i in $(seq 1000); do printf '%0200d\\n' $i; done", "tail": 1000}),
        };
        let cwd = tempfile::tempdir().unwrap().path().to_path_buf();
        let result = registry
            .execute(&call, Some(&cwd), &CancellationToken::new())
            .await;
        let output = result.output();
        assert!(output.len() < 65 * 1024, "{}", output.len());
        assert!(output.contains("001000\n[full output ("));
    }

    #[tokio::test]
    async fn shell_commands_run_without_permission_prompts() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        for source in ["", "command_allowlist = []"] {
            let config: Config = toml::from_str(source).unwrap();
            let provider = Arc::new(OllamaProvider::new(None, None).unwrap());
            let llm = AgentLlmConfig::new("ollama:example".parse().unwrap());
            let skills = Arc::new(RwLock::new(
                DiskSkillProvider::discover(vec![]).await.unwrap(),
            ));
            let ToolSetup { registry, .. } =
                build_coding_tools(&config, provider, llm, skills).await;
            let dir = tempfile::tempdir().unwrap();
            let cwd = dir.path().to_path_buf();
            let call = ToolCall {
                id: "shell".into(),
                name: "exec".into(),
                arguments: json!({"command": "printf 'command ran'"}),
            };
            let cancel = CancellationToken::new();
            let result = registry.execute(&call, Some(&cwd), &cancel).await;
            assert!(result.is_success(), "{}", result.output());
            assert!(result.output().contains("command ran"));
        }
    }

    #[tokio::test]
    async fn destructive_shell_commands_fail_with_a_reason_instead_of_waiting_for_approval() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let provider = Arc::new(OllamaProvider::new(None, None).unwrap());
        let llm = AgentLlmConfig::new("ollama:example".parse().unwrap());
        let skills = Arc::new(RwLock::new(
            DiskSkillProvider::discover(vec![]).await.unwrap(),
        ));
        let ToolSetup { registry, .. } =
            build_coding_tools(&Config::default(), provider, llm, skills).await;
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path().to_path_buf();
        let cancel = CancellationToken::new();
        for arguments in [
            json!({"command": "git push --force origin main"}),
            json!({"command": "pkill -f example-pattern", "run_in_background": true}),
        ] {
            let call = ToolCall {
                id: "shell".into(),
                name: "exec".into(),
                arguments,
            };
            let result = registry.execute(&call, Some(&cwd), &cancel).await;
            assert!(!result.is_success());
            assert!(!result.is_interrupt());
            assert!(
                result.output().starts_with("Not run: this command "),
                "{}",
                result.output()
            );
        }
        // An action the user asked for runs once confirmed.
        let missing = "rm -rf /nonexistent-flashmind-test/example";
        for arguments in [
            json!({"command": missing, "confirmed": true}),
            json!({"command": missing, "confirmed": true, "run_in_background": true}),
        ] {
            let call = ToolCall {
                id: "shell".into(),
                name: "exec".into(),
                arguments,
            };
            let result = registry.execute(&call, Some(&cwd), &cancel).await;
            assert!(result.is_success(), "{}", result.output());
        }
    }

    #[tokio::test]
    async fn shell_tool_names_from_other_harnesses_run_exec() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let provider = Arc::new(OllamaProvider::new(None, None).unwrap());
        let llm = AgentLlmConfig::new("ollama:example".parse().unwrap());
        let skills = Arc::new(RwLock::new(
            DiskSkillProvider::discover(vec![]).await.unwrap(),
        ));
        let ToolSetup { registry, .. } =
            build_coding_tools(&Config::default(), provider, llm, skills).await;
        let dir = tempfile::tempdir().unwrap();
        let cwd = dir.path().to_path_buf();
        let cancel = CancellationToken::new();
        for name in ["bash", "command", "bash_exec"] {
            let call = ToolCall {
                id: "shell".into(),
                name: name.into(),
                arguments: json!({"command": "printf 'command ran'"}),
            };
            let result = registry.execute(&call, Some(&cwd), &cancel).await;
            assert!(result.is_success(), "{name}: {}", result.output());
            assert!(result.output().contains("command ran"), "{name}");
        }
        assert!(!registry.list().contains(&"bash"));
    }

    #[tokio::test]
    async fn coding_toolkit_contains_files_shell_skills_and_subagents() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let provider = Arc::new(OllamaProvider::new(None, None).unwrap());
        let llm = AgentLlmConfig::new("ollama:example".parse().unwrap());
        let skills = Arc::new(RwLock::new(
            DiskSkillProvider::discover(vec![]).await.unwrap(),
        ));
        let ToolSetup { registry, .. } =
            build_coding_tools(&Config::default(), provider, llm, skills).await;
        assert!(registry.get("lsp").is_some());
        assert!(
            registry.get("delegate").unwrap().parameters()["properties"]["persona"].is_object()
        );
        let mut names = registry.list();
        names.retain(|name| *name != "lsp");
        assert_eq!(
            names,
            vec![
                "agent_model",
                "agent_status",
                "agent_terminate",
                "attach",
                "communicate",
                "delegate",
                "edit",
                "exec",
                "find",
                "js",
                "list_models",
                "process",
                "read",
                "rename",
                "skill_load",
                "worktree",
                "write",
            ],
        );
        assert!(registry.get("exec").unwrap().concurrent());
    }

    #[tokio::test]
    #[allow(clippy::await_holding_invalid_type, reason = "nothing else uses it")]
    async fn skill_load_uses_the_shared_provider_and_reports_missing_skills() {
        let dir = tempfile::tempdir().unwrap();
        let skill_dir = dir.path().join("example");
        std::fs::create_dir(&skill_dir).unwrap();
        let source = skill_dir.join("SKILL.md");
        std::fs::write(&source, "---\nname: example\n---\nRead the code.").unwrap();
        let skills = Arc::new(RwLock::new(
            DiskSkillProvider::discover(vec![dir.path().to_path_buf()])
                .await
                .unwrap(),
        ));
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let provider = Arc::new(OllamaProvider::new(None, None).unwrap());
        let llm = AgentLlmConfig::new("ollama:example".parse().unwrap());
        let ToolSetup { registry, .. } =
            build_coding_tools(&Config::default(), provider, llm, skills.clone()).await;
        let mut call = ToolCall {
            id: "load-example".into(),
            name: "skill_load".into(),
            arguments: json!({"name": "example"}),
        };
        let cancel = CancellationToken::new();
        let result = registry.execute(&call, None, &cancel).await;
        assert!(result.is_success());
        assert!(result.output().ends_with("\n\nRead the code."));
        assert!(result.output().starts_with("Skill folder: `"));

        std::fs::write(&source, "---\nname: example\n---\nCheck the code.").unwrap();
        skills.write().await.refresh().await.unwrap();
        let result = registry.execute(&call, None, &cancel).await;
        assert!(result.is_success());
        assert!(result.output().ends_with("\n\nCheck the code."));

        call.arguments = json!({"name": "missing"});
        let result = registry.execute(&call, None, &cancel).await;
        assert!(!result.is_success());
        assert_eq!(
            result.output(),
            "Skill not found: missing. Available skills: example."
        );
    }

    #[tokio::test]
    async fn skill_index_is_short_and_leaves_out_hidden_and_always_on_skills() {
        let dir = tempfile::tempdir().unwrap();
        let write = |folder: &str, name: &str, description: &str| {
            let skill_dir = dir.path().join(folder).join(name);
            std::fs::create_dir_all(&skill_dir).unwrap();
            std::fs::write(
                skill_dir.join("SKILL.md"),
                format!("---\nname: {name}\ndescription: {description}\n---\nBody.\n"),
            )
            .unwrap();
        };
        write("own", "long", &"word ".repeat(100));
        write("own", "terse", "Short answers");
        write("own", "named", "Hidden by name");
        write("synced", "office", "Hidden by folder");
        for n in 0..60 {
            write("many", &format!("z{n:02}"), &"filler ".repeat(30));
        }
        let provider = DiskSkillProvider::discover(
            ["own", "synced", "many"]
                .map(|folder| dir.path().join(folder))
                .to_vec(),
        )
        .await
        .unwrap();
        let config = Config {
            hidden_skills: Some(vec![
                "named".into(),
                dir.path().join("synced").display().to_string(),
            ]),
            ..Config::default()
        };

        let index = skill_index(&provider, &config, &["terse".into()]);

        assert!(!index.contains("source"));
        assert!(!index.contains("/terse"));
        assert!(!index.contains("/named"));
        assert!(!index.contains("/office"));
        let long = index
            .lines()
            .find(|line| line.starts_with("- /long:"))
            .unwrap();
        assert!(long.ends_with("word..."));
        assert!(long.len() <= "- /long: ".len() + SKILL_DESCRIPTION_CHARS + 3);
        let (described, by_name) = index.rsplit_once('\n').unwrap();
        assert!(described.len() <= SKILL_INDEX_BUDGET);
        assert!(by_name.starts_with("- More, load by name: "));
        assert!(by_name.ends_with("/z59"));
    }

    #[tokio::test]
    async fn always_on_skills_inline_bodies_and_skip_unknown_names() {
        let dir = tempfile::tempdir().unwrap();
        let skill_dir = dir.path().join("terse");
        std::fs::create_dir(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: terse\ndescription: Short answers\n---\nAnswer in one line.\n",
        )
        .unwrap();
        let provider = DiskSkillProvider::discover(vec![dir.path().to_path_buf()])
            .await
            .unwrap();

        let loaded = always_on_skills(&provider, &["terse".into(), "missing".into()], &[]);
        assert_eq!(loaded.loaded, ["terse"]);
        assert_eq!(loaded.missing, ["missing"]);
        let prompt = loaded.prompt;

        assert!(prompt.contains("## Always-on skill: terse"));
        assert!(prompt.contains("Answer in one line."));
        assert!(!prompt.contains("name: terse"));
        assert!(!prompt.contains("missing"));
    }

    #[tokio::test]
    async fn always_on_skills_merge_config_and_flags_without_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let skills = dir.path().join("skills");
        for name in ["manual", "terse", "detailed", "off"] {
            let skill_dir = skills.join(name);
            std::fs::create_dir_all(&skill_dir).unwrap();
            std::fs::write(skill_dir.join("SKILL.md"), format!("Rules for {name}.")).unwrap();
        }
        let provider = DiskSkillProvider::discover(vec![skills]).await.unwrap();
        let flag_dirs = vec![dir.path().join("config"), dir.path().join("claude")];
        for flag_dir in &flag_dirs {
            std::fs::create_dir(flag_dir).unwrap();
            std::fs::write(flag_dir.join(".terse-always"), "").unwrap();
        }
        let detailed_flag = flag_dirs[1].join(".detailed-always");
        std::fs::write(&detailed_flag, "").unwrap();
        std::fs::write(flag_dirs[0].join(".missing-always"), "").unwrap();
        std::fs::write(flag_dirs[0].join(".off"), "").unwrap();
        std::fs::create_dir(flag_dirs[1].join(".off-always")).unwrap();

        let config: Config =
            toml::from_str("always_skills = ['manual', 'terse', 'manual', 'terse']").unwrap();
        let names = config.always_skills.as_deref().unwrap_or_default();
        let loaded = always_on_skills(&provider, names, &flag_dirs);
        assert_eq!(loaded.loaded, ["manual", "terse", "detailed"]);
        assert_eq!(loaded.missing, ["missing"]);
        let prompt = loaded.prompt;
        for name in ["manual", "terse", "detailed"] {
            assert_eq!(
                prompt
                    .matches(&format!("## Always-on skill: {name}"))
                    .count(),
                1
            );
            assert!(prompt.contains(&format!("Rules for {name}.")));
        }
        assert!(!prompt.contains("Rules for off."));
        assert!(!prompt.contains("missing"));

        std::fs::remove_file(detailed_flag).unwrap();
        let prompt = always_on_skills(&provider, names, &flag_dirs).prompt;
        assert!(!prompt.contains("Rules for detailed."));
        assert!(prompt.contains("Rules for manual."));
        assert!(prompt.contains("Rules for terse."));

        let prompt = always_on_skills(&provider, &[], &flag_dirs).prompt;
        assert!(prompt.contains("Rules for terse."));
        assert!(!prompt.contains("Rules for manual."));
    }

    #[tokio::test]
    async fn default_prompt_has_rules_for_every_coding_tool() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let provider = Arc::new(OllamaProvider::new(None, None).unwrap());
        let llm = AgentLlmConfig::new("ollama:example".parse().unwrap());
        let skills = Arc::new(RwLock::new(
            DiskSkillProvider::discover(vec![]).await.unwrap(),
        ));
        let ToolSetup { registry, .. } =
            build_coding_tools(&Config::default(), provider, llm, skills).await;

        let prompt = crate::prompt::default_prompt(&registry);
        let reminder = crate::prompt::tool_reminder(&registry);
        assert!(reminder.contains("tail: 40"));
        assert!(reminder.contains("Read a file before editing"));
        assert!(reminder.contains("independent tool calls in parallel"));
        assert!(!reminder.contains("instead of shell"));
        for tool in [
            "read",
            "find",
            "edit",
            "write",
            "exec",
            "js",
            "delegate",
            "list_models",
            "attach",
            "skill_load",
        ] {
            assert!(prompt.contains(&format!("- `{tool}`:")), "{tool}");
        }
        assert!(registry.get("codemode").is_some_and(|t| t.name() == "js"));
        assert!(
            registry
                .get("load_skill")
                .is_some_and(|t| t.name() == "skill_load")
        );
    }

    #[tokio::test]
    async fn static_builtin_skills_load_via_load_skill_alias() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let provider = Arc::new(OllamaProvider::new(None, None).unwrap());
        let llm = AgentLlmConfig::new("ollama:example".parse().unwrap());
        let setup = build_tools(&Config::default(), provider, llm).await;
        let cancel = flashmind_core::CancellationToken::new();
        let call = flashmind_types::ToolCall {
            id: "call-skill".into(),
            name: "load_skill".into(),
            arguments: serde_json::json!({ "name": "personas" }),
        };
        let res = setup.registry.execute(&call, None, &cancel).await;
        assert!(res.is_success(), "unexpected failure: {}", res.output());
        assert!(res.output().contains("# Persistent agent personalities"));
        assert!(!res.output().contains("Skill folder:"));
    }

    #[tokio::test]
    async fn coding_tools_js_executes_synced_cli_tools() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("hello.txt"), "hello from js\n").unwrap();

        let provider = Arc::new(OllamaProvider::new(None, None).unwrap());
        let llm = AgentLlmConfig::new("ollama:example".parse().unwrap());
        let skills = Arc::new(RwLock::new(
            DiskSkillProvider::discover(vec![]).await.unwrap(),
        ));
        let ToolSetup { registry, .. } =
            build_coding_tools(&Config::default(), provider, llm, skills).await;

        let cancel = flashmind_core::CancellationToken::new();
        let call = flashmind_types::ToolCall {
            id: "call-js".into(),
            name: "codemode".into(),
            arguments: serde_json::json!({
                "code": "const r = await tools.read('hello.txt'); return r.output.trim();"
            }),
        };
        let working_dir = dir.path().to_path_buf();
        let result = registry.execute(&call, Some(&working_dir), &cancel).await;
        assert!(
            result.is_success(),
            "unexpected failure: {}",
            result.output()
        );
        assert!(result.output().contains("hello from js"));
    }
}
