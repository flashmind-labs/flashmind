//! Project instructions for the system prompt of a Flashmind agent.

use std::path::Path;

/// Build project-specific instructions from CLAUDE.md or AGENTS.md files.
///
/// Tells the agent which project instruction files exist so it can read them.
/// Does not inline file contents — the agent reads them on its first turn.
pub fn build_project_instructions(workspace: &Path) -> String {
    let files: Vec<String> = ["CLAUDE.md", "AGENTS.md"]
        .iter()
        .filter(|name| workspace.join(name).is_file())
        .map(|name| workspace.join(name).display().to_string())
        .collect();

    if files.is_empty() {
        return String::new();
    }

    let mut instructions =
        String::from("## Project Instructions\n\nThe following project files exist:\n\n");
    for f in &files {
        instructions.push_str(&format!("- `{f}` — read this on your first turn\n"));
    }
    instructions.push_str(
        "\n**You are a software developer working on this project.** \
         When the user asks you to change, add, fix, or configure anything — \
         including tools, limits, features, or behavior — they mean modify the \
         source code. Do not confuse yourself with the software being built.\n",
    );
    instructions
}

#[cfg(test)]
mod tests {
    use super::build_project_instructions;

    #[test]
    fn project_instructions_empty_without_instruction_files() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(build_project_instructions(dir.path()), "");
    }

    #[test]
    fn project_instructions_lists_existing_files_in_order() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("AGENTS.md"), "agents").unwrap();
        std::fs::write(dir.path().join("CLAUDE.md"), "claude").unwrap();
        std::fs::create_dir(dir.path().join("IGNORED.md")).unwrap();

        let instructions = build_project_instructions(dir.path());
        let claude = dir.path().join("CLAUDE.md").display().to_string();
        let agents = dir.path().join("AGENTS.md").display().to_string();

        assert!(instructions.contains(&format!("`{claude}`")));
        assert!(instructions.contains(&format!("`{agents}`")));
        assert!(instructions.find(&claude) < instructions.find(&agents));
        assert!(!instructions.contains("IGNORED.md"));
    }

    #[test]
    fn project_instructions_ignores_directories() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("CLAUDE.md")).unwrap();

        assert_eq!(build_project_instructions(dir.path()), "");
    }
}
