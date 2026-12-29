//! Skill directory creation and `.env` file setup.

use std::path::{Path, PathBuf};

/// The folder of the skill `name` in `base_dir`. Fails unless `name` is one
/// plain folder name, so a skill cannot be written outside `base_dir`.
pub(crate) fn skill_dir(base_dir: &Path, name: &str) -> anyhow::Result<PathBuf> {
    // Windows drops trailing dots and spaces, so ".. " would mean "..", and
    // reads "C:x" as a path on another drive.
    let plain = !name.trim_end_matches(['.', ' ']).is_empty()
        && !name.contains(['/', '\\', '\0'])
        && (!cfg!(windows) || !name.contains(':'));
    anyhow::ensure!(
        plain,
        "invalid skill name {name:?}: use one plain folder name without path separators"
    );
    Ok(base_dir.join(name))
}

/// Creates skill directories and writes initial configuration files.
pub struct SkillInstaller;

impl SkillInstaller {
    /// Create a new skill directory with an optional `.env` file.
    ///
    /// Creates `{base_dir}/{name}/` and writes a `.env` file if `env_vars` is
    /// provided. Returns the path to the created skill directory. Fails when
    /// `name` is not one plain folder name.
    pub async fn install(
        base_dir: &Path,
        name: &str,
        env_vars: Option<Vec<(String, String)>>,
    ) -> anyhow::Result<PathBuf> {
        let skill_dir = skill_dir(base_dir, name)?;
        tokio::fs::create_dir_all(&skill_dir).await?;

        if let Some(vars) = env_vars {
            let content: String = vars
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("\n");
            tokio::fs::write(skill_dir.join(".env"), content).await?;
        }

        tracing::info!(name, dir = %skill_dir.display(), "skill installed");
        Ok(skill_dir)
    }
}
