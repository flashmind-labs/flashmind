//! Core skill types and the [`SkillProvider`] trait.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Metadata parsed from the YAML frontmatter of a `SKILL.md` file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillMeta {
    /// Unique identifier used to reference this skill in tools and the prompt.
    pub name: String,
    /// One-line human-readable summary shown in the system prompt.
    #[serde(default)]
    pub description: Option<String>,
    /// Example invocation string (e.g. `skill_run deploy "make deploy"`).
    #[serde(default)]
    pub usage: Option<String>,
}

/// A discovered skill — a self-contained directory with a `SKILL.md` definition
/// file and optional `.env` for secrets.
///
/// The [`meta`](Self::meta) fields come from the YAML frontmatter while
/// [`body`](Self::body) holds the markdown content after the frontmatter.
/// [`dir`](Self::dir) is the filesystem directory the skill was loaded from;
/// commands executed via the skill runner run inside this directory.
#[derive(Debug, Clone)]
pub struct Skill {
    /// Parsed frontmatter metadata.
    pub meta: SkillMeta,
    /// Markdown body (everything after the YAML frontmatter).
    pub body: String,
    /// Directory the skill was discovered in. Empty for static built-in skills.
    pub dir: PathBuf,
    /// File containing the skill's instructions. Empty for static built-in skills.
    pub source_path: PathBuf,
}

impl Skill {
    /// Create a static in-memory skill bundled with the binary.
    pub fn builtin(
        name: impl Into<String>,
        description: impl Into<String>,
        body: impl Into<String>,
    ) -> Self {
        Self {
            meta: SkillMeta {
                name: name.into(),
                description: Some(description.into()),
                usage: None,
            },
            body: body.into(),
            dir: PathBuf::new(),
            source_path: PathBuf::new(),
        }
    }
}

/// Read-only access to a collection of skills.
///
/// Implemented by [`DiskSkillProvider`](crate::DiskSkillProvider) for
/// filesystem-backed discovery. Tools and the system prompt builder depend
/// on this trait so they stay decoupled from the storage backend.
pub trait SkillProvider: Send + Sync {
    /// List all skills, sorted by name.
    fn list(&self) -> Vec<&Skill>;

    /// Look up a skill by name.
    fn get(&self, name: &str) -> Option<&Skill>;
}
