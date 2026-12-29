//! Tool implementations for skill operations.
//!
//! Provides four tools that expose skill functionality to the agent:
//! [`SkillListTool`], [`SkillLoadTool`], [`SkillRunTool`], and [`SkillInstallTool`].

#![allow(
    clippy::await_holding_invalid_type,
    reason = "the registry changes rarely"
)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::RwLock;

use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use crate::installer::{SkillInstaller, skill_dir};
use crate::registry::DiskSkillProvider;
use crate::runner::SkillRunner;
use crate::skill::{Skill, SkillProvider};

/// Directory new skills are written to: the first search dir, else the
/// working directory, else the process's current directory.
fn skill_base_dir(provider: &DiskSkillProvider, working_dir: Option<&Path>) -> PathBuf {
    provider
        .search_dirs()
        .first()
        .cloned()
        .or_else(|| working_dir.map(Path::to_path_buf))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
}

// ---------------------------------------------------------------------------
// SkillListTool
// ---------------------------------------------------------------------------

/// Lists all discovered skills with name and description.
pub struct SkillListTool {
    pub provider: Arc<RwLock<dyn SkillProvider>>,
}

#[async_trait]
impl Tool for SkillListTool {
    fn name(&self) -> &str {
        "skill_list"
    }

    fn description(&self) -> &str {
        "List all discovered skills with their names and descriptions."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {}
        })
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let provider = self.provider.read().await;
        let skills = provider.list();

        if skills.is_empty() {
            return Ok(ToolResult::success(
                ctx.tool_call_id,
                "No skills discovered.",
            ));
        }

        let listing: Vec<Value> = skills
            .iter()
            .map(|s| {
                json!({
                    "name": s.meta.name,
                    "description": s.meta.description,
                })
            })
            .collect();

        let output = serde_json::to_string_pretty(&listing)?;
        Ok(ToolResult::success(ctx.tool_call_id, output))
    }
}

// ---------------------------------------------------------------------------
// SkillLoadTool
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct SkillLoadArgs {
    name: String,
}

/// Loads a skill's body content by name.
pub struct SkillLoadTool {
    pub provider: Arc<RwLock<dyn SkillProvider>>,
}

#[async_trait]
impl Tool for SkillLoadTool {
    fn name(&self) -> &str {
        "skill_load"
    }

    fn description(&self) -> &str {
        "Load a skill's full content by name. Returns the skill's markdown body."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Name of the skill to load."
                }
            },
            "required": ["name"]
        })
    }

    fn humanize(&self, args: &Value) -> String {
        let name = args.get("name").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Loading skill {name}")
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: SkillLoadArgs = ctx.parse_args(self.name())?;
        let provider = self.provider.read().await;

        match provider.get(&args.name) {
            Some(skill) => {
                let content = if skill.dir.as_os_str().is_empty() {
                    skill.body.clone()
                } else {
                    format!("Skill folder: `{}`\n\n{}", skill.dir.display(), skill.body)
                };
                Ok(ToolResult::success(ctx.tool_call_id, content))
            }
            None => Ok(ToolResult::failure(
                ctx.tool_call_id,
                not_found(&args.name, &provider.list()),
            )),
        }
    }
}

/// Skill names listed when a name is not found, at most.
const LISTED_NAMES: usize = 60;

/// Says `name` is not a skill and lists the ones there are, close names first.
fn not_found(name: &str, skills: &[&Skill]) -> String {
    if skills.is_empty() {
        return format!("Skill not found: {name}. No skills are installed.");
    }
    let wanted = name.trim().to_lowercase();
    let mut names: Vec<&str> = skills.iter().map(|s| s.meta.name.as_str()).collect();
    names.sort_by_key(|candidate| {
        let candidate = candidate.to_lowercase();
        let close = !wanted.is_empty()
            && (candidate.contains(&wanted) || wanted.contains(candidate.as_str()));
        !close
    });
    let shown = names.len().min(LISTED_NAMES);
    let mut message = format!(
        "Skill not found: {name}. Available skills: {}",
        names[..shown].join(", ")
    );
    if names.len() > shown {
        message.push_str(&format!(" and {} more", names.len() - shown));
    }
    message.push('.');
    message
}

// ---------------------------------------------------------------------------
// SkillRunTool
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct SkillRunArgs {
    name: String,
    command: String,
}

/// Executes a command in a skill's directory.
pub struct SkillRunTool {
    pub provider: Arc<RwLock<dyn SkillProvider>>,
    pub runner: Arc<SkillRunner>,
}

#[async_trait]
impl Tool for SkillRunTool {
    fn name(&self) -> &str {
        "skill_run"
    }

    fn description(&self) -> &str {
        "Execute a shell command in a skill's directory. The skill's .env is loaded and secrets are redacted from output."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Name of the skill to run in."
                },
                "command": {
                    "type": "string",
                    "description": "Shell command to execute in the skill's directory."
                }
            },
            "required": ["name", "command"]
        })
    }

    fn humanize(&self, args: &Value) -> String {
        let name = args.get("name").and_then(|v| v.as_str()).unwrap_or("?");
        let cmd = args.get("command").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Running {cmd} in skill {name}")
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: SkillRunArgs = ctx.parse_args(self.name())?;
        let provider = self.provider.read().await;

        let skill = match provider.get(&args.name) {
            Some(s) => s.clone(),
            None => {
                return Ok(ToolResult::failure(
                    ctx.tool_call_id,
                    format!("Skill not found: {}", args.name),
                ));
            }
        };
        drop(provider);

        match self.runner.run(&skill, &args.command).await {
            Ok(output) => {
                let result = json!({
                    "exit_code": output.exit_code,
                    "stdout": output.stdout,
                    "stderr": output.stderr,
                });
                Ok(ToolResult::success(ctx.tool_call_id, result.to_string()))
            }
            Err(e) => Ok(ToolResult::failure(ctx.tool_call_id, e.to_string())),
        }
    }
}

// ---------------------------------------------------------------------------
// SkillSaveTool
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct SkillSaveArgs {
    name: String,
    description: String,
    procedure: String,
}

/// Create or update a skill. Writes a `SKILL.md` file with the given
/// name, description, and procedure body. Use after figuring out a
/// multi-step workflow the user might want to repeat.
pub struct SkillSaveTool {
    pub provider: Arc<RwLock<DiskSkillProvider>>,
}

#[async_trait]
impl Tool for SkillSaveTool {
    fn name(&self) -> &str {
        "skill_save"
    }

    fn description(&self) -> &str {
        "Save a reusable skill — a multi-step procedure you've figured out. \
         Creates the skill if it doesn't exist, updates it if it does. \
         The name and description appear in your system prompt for future recall."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Kebab-case name (e.g. 'deploy-staging')"
                },
                "description": {
                    "type": "string",
                    "description": "One-line summary of what the skill does"
                },
                "procedure": {
                    "type": "string",
                    "description": "Full step-by-step instructions including commands, parameters, pitfalls, and verification"
                }
            },
            "required": ["name", "description", "procedure"]
        })
    }

    fn humanize(&self, args: &Value) -> String {
        let name = args.get("name").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Saving skill '{name}'")
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: SkillSaveArgs = ctx.parse_args(self.name())?;

        if args.name.is_empty() || args.description.is_empty() || args.procedure.is_empty() {
            return Ok(ToolResult::failure(
                ctx.tool_call_id,
                "name, description, and procedure are all required",
            ));
        }

        let provider = self.provider.read().await;
        let base_dir = skill_base_dir(&provider, ctx.working_dir.map(PathBuf::as_path));
        let existed = provider.get(&args.name).is_some();
        drop(provider);

        let skill_dir = skill_dir(&base_dir, &args.name)?;
        tokio::fs::create_dir_all(&skill_dir).await?;

        let content = format!(
            "---\nname: {}\ndescription: {}\n---\n{}",
            args.name, args.description, args.procedure
        );
        tokio::fs::write(skill_dir.join("SKILL.md"), &content).await?;

        self.provider.write().await.refresh().await?;

        let verb = if existed { "updated" } else { "created" };
        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("Skill '{}' {verb}", args.name),
        ))
    }
}

// ---------------------------------------------------------------------------
// SkillInstallTool
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct SkillInstallArgs {
    name: String,
    #[serde(default)]
    env: Option<HashMap<String, String>>,
}

/// Creates a new skill directory with optional environment variables.
pub struct SkillInstallTool {
    pub provider: Arc<RwLock<DiskSkillProvider>>,
}

#[async_trait]
impl Tool for SkillInstallTool {
    fn name(&self) -> &str {
        "skill_install"
    }

    fn description(&self) -> &str {
        "Create a new skill directory. Optionally provide env vars as key-value pairs to write a .env file."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Name for the new skill."
                },
                "env": {
                    "type": "object",
                    "description": "Optional environment variables as KEY:VALUE pairs for the skill's .env file.",
                    "additionalProperties": { "type": "string" }
                }
            },
            "required": ["name"]
        })
    }

    fn humanize(&self, args: &Value) -> String {
        let name = args.get("name").and_then(|v| v.as_str()).unwrap_or("?");
        format!("Installing skill {name}")
    }

    async fn execute(&self, ctx: ToolContext<'_>) -> anyhow::Result<ToolResult> {
        let args: SkillInstallArgs = ctx.parse_args(self.name())?;

        let provider = self.provider.read().await;
        let base_dir = skill_base_dir(&provider, ctx.working_dir.map(PathBuf::as_path));
        drop(provider);

        let env_vars = args.env.map(|m| m.into_iter().collect::<Vec<_>>());

        let skill_dir = SkillInstaller::install(&base_dir, &args.name, env_vars).await?;

        self.provider.write().await.refresh().await?;

        Ok(ToolResult::success(
            ctx.tool_call_id,
            format!("Skill '{}' installed at {}", args.name, skill_dir.display()),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_util::sync::CancellationToken;

    #[tokio::test]
    async fn a_missing_skill_lists_the_available_names_closest_first() {
        let tmp = tempfile::tempdir().unwrap();
        for name in ["alpha", "report-writer", "zeta"] {
            let dir = tmp.path().join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("SKILL.md"), "Instructions.").unwrap();
        }
        let provider = DiskSkillProvider::discover(vec![tmp.path().to_path_buf()])
            .await
            .unwrap();
        let tool = SkillLoadTool {
            provider: Arc::new(RwLock::new(provider)),
        };
        let cancel = CancellationToken::new();
        let result = tool
            .execute(ToolContext::new(
                "call",
                json!({"name": "report"}),
                None,
                &cancel,
            ))
            .await
            .unwrap();
        assert!(!result.is_success());
        assert_eq!(
            result.output(),
            "Skill not found: report. Available skills: report-writer, alpha, zeta."
        );
    }

    /// Runs skill_save and skill_install with `name`, each in its own parent folder.
    async fn save_and_install(name: &str) -> Vec<(tempfile::TempDir, ToolResult)> {
        let mut results = Vec::new();
        for save in [true, false] {
            let parent = tempfile::tempdir().unwrap();
            let skills = parent.path().join("a/skills");
            std::fs::create_dir_all(&skills).unwrap();
            let provider = DiskSkillProvider::discover(vec![skills]).await.unwrap();
            let provider = Arc::new(RwLock::new(provider));
            let cancel = CancellationToken::new();
            let args = json!({"name": name, "description": "d", "procedure": "p"});
            let ctx = ToolContext::new("call", args, None, &cancel);
            let result = if save {
                SkillSaveTool { provider }.execute(ctx).await
            } else {
                SkillInstallTool { provider }.execute(ctx).await
            };
            let result = result.unwrap_or_else(|e| ToolResult::failure("call", e.to_string()));
            results.push((parent, result));
        }
        results
    }

    #[tokio::test]
    async fn skill_names_that_are_not_one_folder_are_refused() {
        let outside = tempfile::tempdir().unwrap();
        let absolute = outside.path().join("x");
        for name in [
            "../../x",
            "..\\..\\x",
            "a/b",
            "a\\b",
            "..",
            ".",
            ".. ",
            "...",
            "",
            absolute.to_str().unwrap(),
        ] {
            for (parent, result) in save_and_install(name).await {
                assert!(!result.is_success(), "{name:?}: {}", result.output());
                assert!(!parent.path().join("x").exists(), "{name:?}");
                let skills = parent.path().join("a/skills");
                assert_eq!(std::fs::read_dir(skills).unwrap().count(), 0, "{name:?}");
            }
        }
        assert!(!absolute.exists());
    }

    #[tokio::test]
    async fn skill_names_keep_spaces_and_dots() {
        for name in ["deploy", "my skill v1.2", ".hidden", "a..b"] {
            for (parent, result) in save_and_install(name).await {
                assert!(result.is_success(), "{name:?}: {}", result.output());
                assert!(parent.path().join("a/skills").join(name).is_dir());
            }
        }
    }

    #[tokio::test]
    async fn loading_a_builtin_skill_omits_empty_folder_header() {
        let provider = DiskSkillProvider::discover(vec![])
            .await
            .unwrap()
            .with_builtins(vec![Skill::builtin(
                "personas",
                "Manage personas",
                "# Personas\n\nBody.",
            )]);
        let tool = SkillLoadTool {
            provider: Arc::new(RwLock::new(provider)),
        };
        let cancel = CancellationToken::new();
        let result = tool
            .execute(ToolContext::new(
                "call",
                json!({"name": "personas"}),
                None,
                &cancel,
            ))
            .await
            .unwrap();
        assert!(result.is_success());
        assert_eq!(result.output(), "# Personas\n\nBody.");
    }
}
