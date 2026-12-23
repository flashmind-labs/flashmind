//! Git worktree discovery, creation and per-agent switching.

use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::process::Command;

use crate::bash::CommandApproval;
use flashmind_types::tool::{CommandAllowList, Tool, ToolContext, ToolResult};

/// Manage worktrees without changing another agent's directory.
#[derive(Default)]
pub struct WorktreeTool {
    pub(crate) allowlist: Option<Arc<dyn CommandAllowList>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Action {
    List,
    Status,
    Create,
    Switch,
    Remove,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    action: Action,
    path: Option<PathBuf>,
    name: Option<String>,
    branch: Option<String>,
    base: Option<String>,
    #[serde(default)]
    switch: bool,
    #[serde(default)]
    force: bool,
}

fn validate_action_args(args: &Value) -> Result<()> {
    let action = args["action"].as_str().unwrap_or_default();
    let allowed: &[&str] = match action {
        "create" => &["action", "name", "path", "branch", "base", "switch"],
        "status" | "switch" => &["action", "path"],
        "remove" => &["action", "path", "name", "force"],
        "list" => &["action"],
        _ => return Ok(()),
    };
    if let Some(args) = args.as_object() {
        for key in args.keys() {
            if !allowed.contains(&key.as_str()) {
                let accepted = match &allowed[1..] {
                    [] => "no other arguments".to_owned(),
                    keys => keys.join(", "),
                };
                bail!("{key} is not supported by {action}; {action} accepts {accepted}");
            }
        }
    }
    Ok(())
}

#[derive(Default, Serialize)]
struct Worktree {
    path: PathBuf,
    branch: Option<String>,
    head: Option<String>,
    bare: bool,
    current: bool,
    available: bool,
    dirty: bool,
    changes: Vec<String>,
}

async fn git(cwd: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .current_dir(cwd)
        .args(args)
        .env("GIT_TERMINAL_PROMPT", "0")
        .kill_on_drop(true)
        .output()
        .await
        .with_context(|| format!("could not run git in {}", cwd.display()))?;
    if !output.status.success() {
        bail!(
            "git failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    String::from_utf8(output.stdout).context("git returned non-UTF-8 output")
}

const LIST: &[&str] = &["worktree", "list", "--porcelain", "-z"];

fn not_a_repository(error: &anyhow::Error) -> bool {
    error.to_string().contains("not a git repository")
}

fn parse_worktrees(output: &str) -> Result<Vec<Worktree>> {
    let mut trees = Vec::new();
    for record in output.split("\0\0").filter(|record| !record.is_empty()) {
        let mut tree = Worktree::default();
        for field in record.split('\0') {
            if let Some(path) = field.strip_prefix("worktree ") {
                tree.path = PathBuf::from(path);
            } else if let Some(branch) = field.strip_prefix("branch ") {
                tree.branch = Some(
                    branch
                        .strip_prefix("refs/heads/")
                        .unwrap_or(branch)
                        .to_owned(),
                );
            } else if let Some(head) = field.strip_prefix("HEAD ") {
                tree.head = Some(head.to_owned());
            } else if field == "bare" {
                tree.bare = true;
            }
        }
        if tree.path.as_os_str().is_empty() {
            bail!("git returned a worktree without a path");
        }
        trees.push(tree);
        if trees.len() > 256 {
            bail!("repository has more than 256 worktrees");
        }
    }
    if trees.is_empty() {
        bail!("not a Git repository with worktrees");
    }
    Ok(trees)
}

async fn inspect(tree: &mut Worktree, current: Option<&Path>) -> Result<()> {
    tree.current = current == Some(tree.path.as_path());
    tree.available = match tokio::fs::metadata(&tree.path).await {
        Ok(metadata) => metadata.is_dir(),
        Err(error) if error.kind() == ErrorKind::NotFound => false,
        Err(error) => return Err(error.into()),
    };
    if tree.available && !tree.bare {
        tree.changes = git(
            &tree.path,
            &["status", "--short", "--untracked-files=normal"],
        )
        .await?
        .lines()
        .map(str::to_owned)
        .collect();
    }
    tree.dirty = !tree.changes.is_empty();
    Ok(())
}

/// The session's directory, or its nearest existing parent once it is gone.
struct Location {
    dir: PathBuf,
    /// The session's directory, when it no longer exists.
    missing: Option<PathBuf>,
}

async fn locate(dir: &Path) -> Result<Location> {
    match tokio::fs::canonicalize(dir).await {
        Ok(path) => Ok(Location {
            dir: path,
            missing: None,
        }),
        Err(error) if error.kind() == ErrorKind::NotFound => {
            for parent in dir.ancestors().skip(1) {
                if let Ok(path) = tokio::fs::canonicalize(parent).await {
                    return Ok(Location {
                        dir: path,
                        missing: Some(dir.to_path_buf()),
                    });
                }
            }
            bail!(
                "the working directory {} no longer exists, nor does any parent",
                dir.display()
            )
        }
        Err(error) => Err(error)
            .with_context(|| format!("cannot open the working directory {}", dir.display())),
    }
}

/// `path` as an existing directory. A relative path is tried against the
/// repository root first, then against the session's directory.
async fn resolve(path: &Path, root: &Path, dir: Option<&Path>) -> Result<PathBuf> {
    let candidates: Vec<PathBuf> = if path.is_absolute() {
        vec![path.to_path_buf()]
    } else {
        let mut candidates = vec![root.join(path)];
        if let Some(dir) = dir.filter(|dir| *dir != root) {
            candidates.push(dir.join(path));
        }
        candidates
    };
    for candidate in &candidates {
        if let Ok(path) = tokio::fs::canonicalize(candidate).await {
            return Ok(path);
        }
    }
    let tried: Vec<String> = candidates
        .iter()
        .map(|path| path.display().to_string())
        .collect();
    bail!(
        "worktree path does not exist: {}; use a path from list",
        tried.join(" or ")
    )
}

/// The worktree `create` makes: its name, from `name` or from `path`.
async fn create_name(name: Option<String>, path: Option<&Path>, root: &Path) -> Result<String> {
    let Some(path) = path else {
        return name.context("create requires name");
    };
    let directory = root.join(".worktrees");
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    };
    let parent_matches = match path.parent() {
        Some(parent) if parent == directory => true,
        Some(parent) => match (
            tokio::fs::canonicalize(parent).await,
            tokio::fs::canonicalize(&directory).await,
        ) {
            (Ok(parent), Ok(directory)) => parent == directory,
            _ => false,
        },
        None => false,
    };
    let file = path.file_name().and_then(|file| file.to_str());
    match (parent_matches, file, name) {
        (true, Some(file), None) => Ok(file.to_owned()),
        (true, Some(file), Some(name)) if file == name => Ok(name),
        _ => bail!(
            "create always puts a worktree at {}/<name>, so {} cannot be used; pass name (and branch if it differs) without path",
            directory.display(),
            path.display()
        ),
    }
}

impl WorktreeTool {
    fn approval(&self, ctx: &ToolContext<'_>, label: String) -> Option<ToolResult> {
        let policy = self.allowlist.as_ref()?;
        (!policy.is_allowed(&label)).then(|| {
            ToolResult::interrupt(
                ctx.tool_call_id,
                Arc::new(CommandApproval::new(label, policy.clone())),
            )
        })
    }

    async fn run(&self, ctx: &ToolContext<'_>, args: Args) -> Result<ToolResult> {
        let session_dir = ctx
            .working_dir
            .context("worktree requires an agent working directory")?;
        let location = locate(session_dir).await?;
        let mut notes = Vec::new();
        let (listing, in_repository) = match git(&location.dir, LIST).await {
            Ok(listing) => (listing, true),
            Err(error) if not_a_repository(&error) => {
                let outside = match &location.missing {
                    Some(missing) => format!(
                        "the working directory {} no longer exists, and its parent {} is not inside a Git repository",
                        missing.display(),
                        location.dir.display()
                    ),
                    None => format!(
                        "the working directory {} is not inside a Git repository",
                        location.dir.display()
                    ),
                };
                let path = args
                    .path
                    .as_deref()
                    .filter(|path| path.is_absolute())
                    .filter(|_| matches!(args.action, Action::Switch | Action::Status));
                let Some(path) = path else {
                    bail!(
                        "{outside}. Switch to a worktree by its absolute path first, for example {{\"action\":\"switch\",\"path\":\"/path/to/repo\"}}"
                    );
                };
                let path = tokio::fs::canonicalize(path)
                    .await
                    .with_context(|| format!("{outside}, and {} does not exist", path.display()))?;
                let listing = git(&path, LIST)
                    .await
                    .with_context(|| format!("{outside}, and neither is {}", path.display()))?;
                (listing, false)
            }
            Err(error) => return Err(error),
        };
        let mut trees = parse_worktrees(&listing)?;
        let root = trees[0].path.clone();
        let current = if !in_repository {
            None
        } else if trees[0].bare && location.dir.starts_with(&root) {
            Some(root.clone())
        } else {
            let top = git(&location.dir, &["rev-parse", "--show-toplevel"]).await?;
            Some(PathBuf::from(top.strip_suffix('\n').unwrap_or(&top)))
        };
        // A session whose directory was deleted moves to the worktree around it.
        let healed =
            match (&location.missing, &current) {
                (Some(missing), Some(current)) => {
                    notes.push(if matches!(args.action, Action::Switch) {
                    format!("The working directory {} no longer exists.", missing.display())
                } else {
                    format!(
                        "The working directory {} no longer exists; this session now works in {}.",
                        missing.display(),
                        current.display()
                    )
                });
                    Some(current.clone())
                }
                _ => None,
            };
        let dir = in_repository.then_some(location.dir.as_path());
        let finish = |notes: Vec<String>, body: String, working_dir: Option<PathBuf>| {
            let mut output = notes.join("\n");
            if !output.is_empty() {
                output.push('\n');
            }
            output.push_str(&body);
            let result = ToolResult::success(ctx.tool_call_id, output);
            match working_dir {
                Some(path) => result.with_working_dir(path),
                None => result,
            }
        };
        let target = match args.action {
            Action::List => {
                for tree in &mut trees {
                    inspect(tree, current.as_deref()).await?;
                }
                return Ok(finish(notes, serde_json::to_string_pretty(&trees)?, healed));
            }
            Action::Remove => {
                let removal = Removal {
                    trees: &mut trees,
                    current: current.as_deref(),
                    dir,
                    healed,
                    notes,
                };
                return Ok(match self.remove(ctx, args, removal).await? {
                    Removed::Approval(result) => result,
                    Removed::Done {
                        notes,
                        body,
                        working_dir,
                    } => finish(notes, body, working_dir),
                });
            }
            Action::Create => {
                let name = create_name(args.name, args.path.as_deref(), &root).await?;
                let mut components = Path::new(&name).components();
                if !matches!(components.next(), Some(Component::Normal(_)))
                    || components.next().is_some()
                {
                    bail!("name must be a single directory name");
                }
                let branch = args.branch.unwrap_or_else(|| name.clone());
                git(&root, &["check-ref-format", "--branch", &branch]).await?;
                let exists = git(
                    &root,
                    &[
                        "show-ref",
                        "--verify",
                        "--quiet",
                        &format!("refs/heads/{branch}"),
                    ],
                )
                .await
                .is_ok();
                let revision = match (exists, &args.base) {
                    (true, Some(base)) => bail!(
                        "branch {branch} already exists, so base {base} cannot apply; omit base to check out {branch} in a new worktree, or pick a new branch name"
                    ),
                    (true, None) => None,
                    (false, base) => {
                        let base = format!("{}^{{commit}}", base.as_deref().unwrap_or("HEAD"));
                        let anchor = dir.unwrap_or(&root);
                        let revision = git(
                            anchor,
                            &["rev-parse", "--verify", "--end-of-options", &base],
                        )
                        .await?;
                        Some(revision.trim().to_owned())
                    }
                };
                let directory = root.join(".worktrees");
                match tokio::fs::symlink_metadata(&directory).await {
                    Ok(metadata) if metadata.file_type().is_symlink() => {
                        bail!(".worktrees must be a directory inside the repository")
                    }
                    Ok(_) => {}
                    Err(error) if error.kind() == ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
                let path = directory.join(&name);
                let path_text = path.to_str().context("worktree path is not UTF-8")?;
                let (label, command): (String, Vec<&str>) = match &revision {
                    Some(revision) => (
                        format!(
                            "git -C {root:?} worktree add -b {branch:?} -- {path:?} {revision:?}"
                        ),
                        vec!["worktree", "add", "-b", &branch, "--", path_text, revision],
                    ),
                    None => (
                        format!("git -C {root:?} worktree add -- {path:?} {branch:?}"),
                        vec!["worktree", "add", "--", path_text, &branch],
                    ),
                };
                if let Some(interrupt) = self.approval(ctx, label) {
                    return Ok(interrupt);
                }
                tokio::fs::create_dir_all(&directory).await?;
                git(&root, &command).await?;
                if revision.is_none() {
                    notes.push(format!("Checked out the existing branch {branch}."));
                }
                trees = parse_worktrees(&git(&root, LIST).await?)?;
                tokio::fs::canonicalize(&path)
                    .await
                    .with_context(|| format!("the new worktree {} is missing", path.display()))?
            }
            Action::Status | Action::Switch => match (&args.path, &current) {
                (Some(path), _) => resolve(path, &root, dir).await?,
                (None, Some(current)) if matches!(args.action, Action::Status) => current.clone(),
                (None, _) => bail!("{} requires path from list", action_name(&args.action)),
            },
        };
        let tree = trees
            .iter_mut()
            .find(|tree| tree.path == target)
            .with_context(|| {
                format!(
                    "{} is not a worktree of the repository at {}; use a path from list",
                    target.display(),
                    root.display()
                )
            })?;
        if tree.bare && (matches!(args.action, Action::Switch) || args.switch) {
            bail!("cannot switch to a bare repository");
        }
        inspect(tree, current.as_deref()).await?;
        let switching = matches!(args.action, Action::Switch)
            || (matches!(args.action, Action::Create) && args.switch);
        if switching {
            tree.current = true;
        }
        let body = serde_json::to_string_pretty(tree)?;
        Ok(finish(
            notes,
            body,
            if switching { Some(target) } else { healed },
        ))
    }

    /// Remove a worktree, moving this session to the main checkout first
    /// when it works inside it.
    async fn remove(
        &self,
        ctx: &ToolContext<'_>,
        args: Args,
        removal: Removal<'_>,
    ) -> Result<Removed> {
        let Removal {
            trees,
            current,
            dir,
            healed,
            mut notes,
        } = removal;
        let root = trees[0].path.clone();
        let main_is_bare = trees[0].bare;
        let path = match (args.path, args.name) {
            (Some(path), None) => path,
            (None, Some(name)) => root.join(".worktrees").join(name),
            (Some(_), Some(_)) => bail!("remove takes path or name, not both"),
            (None, None) => bail!("remove requires path from list, or name"),
        };
        let target = resolve(&path, &root, dir).await?;
        if target == root {
            bail!("cannot remove the main checkout {}", root.display());
        }
        let tree = trees
            .iter_mut()
            .find(|tree| tree.path == target)
            .with_context(|| {
                format!(
                    "{} is not a worktree of the repository at {}; use a path from list",
                    target.display(),
                    root.display()
                )
            })?;
        inspect(tree, current).await?;
        if tree.dirty && !args.force {
            bail!(
                "{} has uncommitted changes:\n{}\nCommit or discard them first, or pass force: true to delete them with the worktree",
                target.display(),
                tree.changes.join("\n")
            );
        }
        let inside = ctx
            .working_dir
            .is_some_and(|session| session.starts_with(&target))
            || dir.is_some_and(|dir| dir.starts_with(&target));
        if inside && main_is_bare {
            bail!(
                "this session works inside {}, and the main repository is bare; switch to another worktree first",
                target.display()
            );
        }
        let target_text = target.to_str().context("worktree path is not UTF-8")?;
        let mut command = vec!["worktree", "remove"];
        if args.force {
            command.push("--force");
        }
        command.extend(["--", target_text]);
        if let Some(interrupt) =
            self.approval(ctx, format!("git -C {root:?} {}", command.join(" ")))
        {
            return Ok(Removed::Approval(interrupt));
        }
        git(&root, &command).await?;
        let branch = tree.branch.as_deref().map_or_else(String::new, |branch| {
            format!(" Its branch {branch} is kept.")
        });
        let body = format!("Removed the worktree {}.{branch}", target.display());
        if inside {
            notes.push(format!(
                "This session worked inside the removed worktree and now works in {}.",
                root.display()
            ));
            Ok(Removed::Done {
                notes,
                body,
                working_dir: Some(root),
            })
        } else {
            Ok(Removed::Done {
                notes,
                body,
                working_dir: healed,
            })
        }
    }
}

/// What `remove` works from.
struct Removal<'a> {
    trees: &'a mut [Worktree],
    current: Option<&'a Path>,
    /// The session's directory, when it is inside the repository.
    dir: Option<&'a Path>,
    /// Where the session moves when its directory was deleted.
    healed: Option<PathBuf>,
    notes: Vec<String>,
}

enum Removed {
    /// The command needs approval first.
    Approval(ToolResult),
    Done {
        notes: Vec<String>,
        body: String,
        working_dir: Option<PathBuf>,
    },
}

fn action_name(action: &Action) -> &'static str {
    match action {
        Action::List => "list",
        Action::Status => "status",
        Action::Create => "create",
        Action::Switch => "switch",
        Action::Remove => "remove",
    }
}

#[async_trait]
impl Tool for WorktreeTool {
    fn name(&self) -> &str {
        "worktree"
    }
    fn description(&self) -> &str {
        "List Git worktrees and their changes, inspect status, create a worktree under the main repository's .worktrees directory (an existing branch is checked out), switch this agent to an existing worktree, or remove one. Switching changes the session's working directory for subsequent commands and file tools; removing the worktree this session works in moves it to the main checkout first. Other agents keep their own directories."
    }
    fn parameters(&self) -> Value {
        json!({"type":"object", "additionalProperties":false, "properties":{
            "action":{"type":"string","enum":["list","status","create","switch","remove"]},
            "path":{"type":"string","description":"Worktree root from list, absolute or relative to the repository root. Status defaults to the current worktree. Switch requires a path; remove takes a path or name. Create accepts only <root>/.worktrees/<name>."},
            "name":{"type":"string","description":"Directory name under .worktrees, for create or remove."},
            "branch":{"type":"string","description":"Branch for create; defaults to name. An existing branch is checked out, a new one starts at base."},
            "base":{"type":"string","description":"Starting commit or ref for a new branch on create; defaults to HEAD."},
            "switch":{"type":"boolean","description":"Also attach this session when creating a worktree; default false."},
            "force":{"type":"boolean","description":"Remove even with uncommitted changes, deleting them; default false."}
        },"required":["action"]})
    }
    fn concurrent(&self) -> bool {
        true
    }
    fn concurrency(
        &self,
        args: &Value,
        _working_dir: Option<&PathBuf>,
    ) -> flashmind_types::tool::ToolConcurrency {
        match args.get("action").and_then(Value::as_str) {
            Some("list" | "status") => flashmind_types::tool::ToolConcurrency::Parallel,
            _ => flashmind_types::tool::ToolConcurrency::Serial,
        }
    }
    async fn execute(&self, ctx: ToolContext<'_>) -> Result<ToolResult> {
        let args = ctx.parse_args(self.name())?;
        validate_action_args(&ctx.args)?;
        match self.run(&ctx, args).await {
            Ok(result) => Ok(result),
            Err(error) => Ok(ToolResult::failure(ctx.tool_call_id, format!("{error:#}"))),
        }
    }
    fn humanize(&self, args: &Value) -> String {
        format!("Worktree {}", args["action"].as_str().unwrap_or("status"))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn actions_reject_ignored_parameters() {
        for args in [
            serde_json::json!({"action":"list","path":"unused"}),
            serde_json::json!({"action":"status","name":"unused"}),
            serde_json::json!({"action":"switch","switch":false}),
            serde_json::json!({"action":"create","force":true}),
            serde_json::json!({"action":"remove","branch":"unused"}),
        ] {
            assert!(super::validate_action_args(&args).is_err());
        }
    }

    #[test]
    fn args_rejects_unknown_fields() {
        let error = serde_json::from_value::<Args>(json!({"unexpected_parameter": true}))
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("unknown field `unexpected_parameter`")
        );
    }

    use super::*;
    use tempfile::TempDir;
    use tokio_util::sync::CancellationToken;

    async fn repository() -> TempDir {
        let dir = tempfile::tempdir().unwrap();
        git(dir.path(), &["init", "-q", "-b", "main"])
            .await
            .unwrap();
        tokio::fs::write(dir.path().join("example.txt"), "main content\n")
            .await
            .unwrap();
        git(dir.path(), &["add", "example.txt"]).await.unwrap();
        git(
            dir.path(),
            &[
                "-c",
                "user.name=Example",
                "-c",
                "user.email=user@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "Initial example",
            ],
        )
        .await
        .unwrap();
        dir
    }

    async fn run(tool: &WorktreeTool, cwd: &Path, args: Value) -> ToolResult {
        let cwd = cwd.to_path_buf();
        let cancel = CancellationToken::new();
        tool.execute(ToolContext::new("test", args, Some(&cwd), &cancel))
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn create_list_status_and_switch_keep_checkout_state_separate() {
        let repo = repository().await;
        let root = repo.path().canonicalize().unwrap();
        let tool = WorktreeTool::default();
        let result = run(
            &tool,
            &root,
            json!({"action":"create", "name":"task", "branch":"feature/task", "switch":true}),
        )
        .await;
        assert!(result.is_success(), "{}", result.output());
        let target = root.join(".worktrees/task").canonicalize().unwrap();
        assert_eq!(result.working_dir(), Some(target.as_path()));
        assert_eq!(
            git(&root, &["branch", "--show-current"])
                .await
                .unwrap()
                .trim(),
            "main"
        );
        assert_eq!(
            git(&target, &["branch", "--show-current"])
                .await
                .unwrap()
                .trim(),
            "feature/task"
        );
        tokio::fs::write(target.join("example.txt"), "worktree change\n")
            .await
            .unwrap();
        let result = run(&tool, &target, json!({"action":"status"})).await;
        let status: Value = serde_json::from_str(&result.output()).unwrap();
        assert_eq!(status["current"], true);
        assert_eq!(status["changes"][0], " M example.txt");
        let subdir = target.join("subdir");
        tokio::fs::create_dir(&subdir).await.unwrap();
        let result = run(&tool, &subdir, json!({"action":"list"})).await;
        let list: Value = serde_json::from_str(&result.output()).unwrap();
        assert_eq!(list.as_array().unwrap().len(), 2);
        assert_eq!(list[1]["current"], true);
        let switched = run(&tool, &target, json!({"action":"switch", "path":root})).await;
        assert_eq!(switched.working_dir(), Some(root.as_path()));
        assert_eq!(
            tokio::fs::read_to_string(root.join("example.txt"))
                .await
                .unwrap(),
            "main content\n"
        );
    }

    #[tokio::test]
    async fn invalid_targets_and_failed_creation_do_not_switch() {
        let repo = repository().await;
        let other = repository().await;
        let tool = WorktreeTool::default();
        for args in [
            json!({"action":"switch"}),
            json!({"action":"switch", "path":other.path()}),
            json!({"action":"create", "name":"../outside", "switch":true}),
            json!({"action":"create", "name":"task", "branch":"main", "switch":true}),
            json!({"action":"create", "name":"task", "base":"--invalid", "switch":true}),
        ] {
            let result = run(&tool, repo.path(), args).await;
            assert!(!result.is_success(), "{}", result.output());
            assert!(result.working_dir().is_none());
        }
        assert_eq!(
            parse_worktrees(
                &git(repo.path(), &["worktree", "list", "--porcelain", "-z"])
                    .await
                    .unwrap()
            )
            .unwrap()
            .len(),
            1
        );
    }

    #[tokio::test]
    async fn creation_obeys_command_approval_before_mutating_the_repository() {
        struct Deny;
        impl CommandAllowList for Deny {
            fn is_allowed(&self, _: &str) -> bool {
                false
            }
            fn add_session_pattern(&self, _: &str) {}
        }
        let repo = repository().await;
        let tool = WorktreeTool {
            allowlist: Some(Arc::new(Deny)),
        };
        let result = run(
            &tool,
            repo.path(),
            json!({"action":"create", "name":"task", "switch":true}),
        )
        .await;
        assert!(result.is_interrupt());
        assert!(!repo.path().join(".worktrees").exists());
        assert!(
            git(repo.path(), &["show-ref", "--verify", "refs/heads/task"])
                .await
                .is_err()
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn creation_rejects_an_escaping_worktree_directory_symlink() {
        use std::os::unix::fs::symlink;
        let repo = repository().await;
        let outside = tempfile::tempdir().unwrap();
        symlink(outside.path(), repo.path().join(".worktrees")).unwrap();
        let result = run(
            &WorktreeTool::default(),
            repo.path(),
            json!({"action":"create", "name":"task"}),
        )
        .await;
        assert!(!result.is_success());
        assert!(!outside.path().join("task").exists());
    }

    #[tokio::test]
    async fn a_deleted_working_directory_falls_back_to_the_main_checkout() {
        let repo = repository().await;
        let root = repo.path().canonicalize().unwrap();
        let tool = WorktreeTool::default();
        run(&tool, &root, json!({"action":"create", "name":"gone"})).await;
        let gone = root.join(".worktrees/gone");
        git(
            &root,
            &["worktree", "remove", "--force", gone.to_str().unwrap()],
        )
        .await
        .unwrap();
        assert!(!gone.exists());

        let listed = run(&tool, &gone, json!({"action":"list"})).await;
        assert!(listed.is_success(), "{}", listed.output());
        assert!(listed.output().contains(gone.to_str().unwrap()));
        assert_eq!(listed.working_dir(), Some(root.as_path()));

        let switched = run(&tool, &gone, json!({"action":"switch", "path":root})).await;
        assert!(switched.is_success(), "{}", switched.output());
        assert_eq!(switched.working_dir(), Some(root.as_path()));
    }

    #[tokio::test]
    async fn outside_a_repository_says_so_and_switch_by_absolute_path_still_works() {
        let repo = repository().await;
        let root = repo.path().canonicalize().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let tool = WorktreeTool::default();
        let listed = run(&tool, outside.path(), json!({"action":"list"})).await;
        assert!(!listed.is_success());
        assert!(
            listed.output().contains("is not inside a Git repository"),
            "{}",
            listed.output()
        );
        let switched = run(
            &tool,
            outside.path(),
            json!({"action":"switch", "path":root}),
        )
        .await;
        assert!(switched.is_success(), "{}", switched.output());
        assert_eq!(switched.working_dir(), Some(root.as_path()));
    }

    #[tokio::test]
    async fn remove_refuses_changes_unless_forced_and_moves_the_session_out() {
        let repo = repository().await;
        let root = repo.path().canonicalize().unwrap();
        let tool = WorktreeTool::default();
        run(&tool, &root, json!({"action":"create", "name":"task"})).await;
        let target = root.join(".worktrees/task");
        tokio::fs::write(target.join("example.txt"), "changed\n")
            .await
            .unwrap();

        let refused = run(&tool, &target, json!({"action":"remove", "name":"task"})).await;
        assert!(!refused.is_success());
        assert!(
            refused.output().contains("example.txt"),
            "{}",
            refused.output()
        );
        assert!(target.exists());

        let removed = run(
            &tool,
            &target,
            json!({"action":"remove", "path":".worktrees/task", "force":true}),
        )
        .await;
        assert!(removed.is_success(), "{}", removed.output());
        assert!(!target.exists());
        assert_eq!(removed.working_dir(), Some(root.as_path()));
        assert!(
            git(&root, &["show-ref", "--verify", "refs/heads/task"])
                .await
                .is_ok()
        );

        let main = run(&tool, &root, json!({"action":"remove", "path":root})).await;
        assert!(!main.is_success());
    }

    #[tokio::test]
    async fn create_checks_out_an_existing_branch_and_accepts_its_own_path() {
        let repo = repository().await;
        let root = repo.path().canonicalize().unwrap();
        git(&root, &["branch", "existing"]).await.unwrap();
        let tool = WorktreeTool::default();
        let created = run(
            &tool,
            &root,
            json!({"action":"create", "path":".worktrees/existing", "switch":true}),
        )
        .await;
        assert!(created.is_success(), "{}", created.output());
        assert!(created.output().contains("existing branch existing"));
        let target = root.join(".worktrees/existing");
        assert_eq!(
            git(&target, &["branch", "--show-current"])
                .await
                .unwrap()
                .trim(),
            "existing"
        );

        let with_base = run(
            &tool,
            &root,
            json!({"action":"create", "name":"again", "branch":"existing", "base":"HEAD"}),
        )
        .await;
        assert!(!with_base.is_success());
        assert!(
            with_base.output().contains("omit base"),
            "{}",
            with_base.output()
        );

        let elsewhere = run(
            &tool,
            &root,
            json!({"action":"create", "name":"task", "path":"/elsewhere/task"}),
        )
        .await;
        assert!(!elsewhere.is_success());
        assert!(
            elsewhere.output().contains(".worktrees/<name>"),
            "{}",
            elsewhere.output()
        );
    }

    #[tokio::test]
    async fn switch_resolves_a_relative_path_against_the_repository_root() {
        let repo = repository().await;
        let root = repo.path().canonicalize().unwrap();
        let tool = WorktreeTool::default();
        run(&tool, &root, json!({"action":"create", "name":"one"})).await;
        run(&tool, &root, json!({"action":"create", "name":"two"})).await;
        let one = root.join(".worktrees/one");
        let switched = run(
            &tool,
            &one,
            json!({"action":"switch", "path":".worktrees/two"}),
        )
        .await;
        assert!(switched.is_success(), "{}", switched.output());
        assert_eq!(
            switched.working_dir(),
            Some(root.join(".worktrees/two").as_path())
        );
        let missing = run(
            &tool,
            &one,
            json!({"action":"switch", "path":".worktrees/three"}),
        )
        .await;
        assert!(
            missing
                .output()
                .contains(root.join(".worktrees/three").to_str().unwrap()),
            "{}",
            missing.output()
        );
    }
}
