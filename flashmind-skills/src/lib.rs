//! Skill discovery and loading for Flashmind.
//!
//! Skills are self-contained directories with a `SKILL.md` definition file.
//! This crate provides:
//!
//! - **Parsing**: extract YAML frontmatter and markdown body from `SKILL.md`
//! - **Discovery**: scan directories for skill definitions
//! - **Loading**: a tool that gives the agent a skill's instructions

pub mod error;
pub mod parser;
pub mod registry;
pub mod skill;
pub mod tools;

pub use error::SkillError;
pub use parser::parse_skill_md;
pub use registry::DiskSkillProvider;
pub use skill::{Skill, SkillMeta, SkillProvider};
pub use tools::SkillLoadTool;
