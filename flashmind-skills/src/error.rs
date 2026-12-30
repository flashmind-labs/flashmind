//! Skill-specific error types.

/// Errors that can occur when a skill is parsed.
#[derive(Debug, thiserror::Error)]
pub enum SkillError {
    #[error("invalid SKILL.md: {0}")]
    InvalidFormat(String),
}
