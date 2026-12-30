//! [`SkillLoadTool`], which gives the agent a skill's instructions.

use std::sync::Arc;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::RwLock;

use flashmind_types::tool::{Tool, ToolContext, ToolResult};

use crate::skill::{Skill, SkillProvider};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::DiskSkillProvider;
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
