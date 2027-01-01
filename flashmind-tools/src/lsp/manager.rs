//! Keeps one language server per workspace root and stops idle ones.

use std::collections::{BTreeMap, HashMap};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Weak};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use super::AsyncMutex;
use super::client::LspClient;
use super::history::DiagnosticHistory;
use super::servers::{LanguageServerConfig, builtins, executable};
use anyhow::{Context, bail};
use tokio_util::sync::CancellationToken;

const IDLE_TIMEOUT: Duration = Duration::from_secs(2 * 60);
const MAX_SERVERS: usize = 2;

#[derive(Clone, Hash, PartialEq, Eq)]
pub(super) struct ServerKey {
    root: PathBuf,
    name: String,
}

pub(super) struct Selection {
    key: ServerKey,
    config: LanguageServerConfig,
}

type Servers = AsyncMutex<HashMap<ServerKey, Arc<LspClient>>>;

/// Starts language servers on demand and shares them between tool calls.
///
/// At most two servers run at once, and one rust-analyzer, since it can hold
/// gigabytes. Starting another stops the least recently used server no call
/// is holding; a held one is left running. A server unused for two minutes is
/// stopped.
pub struct LspManager {
    configs: BTreeMap<String, LanguageServerConfig>,
    servers: Arc<Servers>,
    reported: Mutex<DiagnosticHistory>,
}

impl LspManager {
    /// Create a manager for a particular rust-analyzer executable.
    pub fn new(command: PathBuf) -> Self {
        let mut configs = builtins();
        configs.retain(|name, _| name == "rust");
        if let Some(config) = configs.get_mut("rust") {
            config.command = vec![command.to_string_lossy().into_owned()];
        }
        Self {
            configs,
            servers: Arc::default(),
            reported: Mutex::default(),
        }
    }

    /// Discover built-in servers and apply named configuration overrides.
    pub fn with_servers(overrides: BTreeMap<String, LanguageServerConfig>) -> Self {
        let mut configs = builtins();
        for (name, mut config) in overrides {
            if let Some(default) = configs.get(&name) {
                if config.command.is_empty() {
                    config.command = default.command.clone();
                }
                if config.extensions.is_empty() {
                    config.extensions = default.extensions.clone();
                }
                if config.root_markers.is_empty() {
                    config.root_markers = default.root_markers.clone();
                }
            }
            configs.insert(name, config);
        }
        Self {
            configs,
            servers: Arc::default(),
            reported: Mutex::default(),
        }
    }

    pub(super) async fn select(
        &self,
        file: Option<&Path>,
        cwd: Option<&Path>,
    ) -> anyhow::Result<Selection> {
        let start = file
            .and_then(Path::parent)
            .or(cwd)
            .context("pass a file or working directory")?;
        let mut candidates = Vec::new();
        for (name, config) in &self.configs {
            if config.disabled || file.is_some_and(|file| !config.supports(file)) {
                continue;
            }
            let project = start.ancestors().enumerate().find(|(_, directory)| {
                config
                    .root_markers
                    .iter()
                    .any(|marker| directory.join(marker).exists())
            });
            let (distance, root) = match project {
                Some(found) => found,
                None if file.is_some() => {
                    let root = cwd.filter(|cwd| start.starts_with(cwd)).unwrap_or(start);
                    (usize::MAX, root)
                }
                None => continue,
            };
            let key = ServerKey {
                root: root.to_path_buf(),
                name: name.clone(),
            };
            let config = config.clone();
            candidates.push((distance, Selection { key, config }));
        }
        candidates.sort_by_key(|(distance, _)| *distance);
        let mut selection = candidates
            .into_iter()
            .next()
            .map(|(_, selection)| selection)
            .context(
                "No language server matches this project. Pass a file or configure lsp servers.",
            )?;
        if selection.key.name == "rust"
            && let Some(root) = cwd
                .and_then(find_cargo_root)
                .filter(|_| file.is_some_and(is_dependency_source))
                .or_else(|| find_cargo_root(start))
        {
            selection.key.root = root;
        }
        let command = selection
            .config
            .command
            .first()
            .context("language server command is empty")?;
        if executable(command).is_none() {
            bail!("Language server `{command}` is not installed or is not on PATH.");
        }
        Ok(selection)
    }

    /// Return diagnostics after an edit when a matching server is installed.
    ///
    /// Diagnostics this `conversation` was already told about for the file are
    /// counted instead of repeated.
    pub async fn diagnostics_after_edit(
        &self,
        path: &Path,
        cwd: Option<&Path>,
        cancel: &CancellationToken,
        conversation: u64,
    ) -> anyhow::Result<Option<String>> {
        // Missing optional servers do not make an otherwise successful edit fail.
        if !self.configs.values().any(|config| {
            !config.disabled
                && config.supports(path)
                && config
                    .command
                    .first()
                    .is_some_and(|command| executable(command).is_some())
        }) {
            return Ok(None);
        }
        let selection = self.select(Some(path), cwd).await?;
        let client = self.client(&selection).await?;
        let diagnostics = client.diagnostics(path, cancel).await?;
        client.touch();
        let mut reported = self.reported.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(Some(reported.report(conversation, path, diagnostics)))
    }

    /// Tell every running server about open files that changed on disk.
    pub async fn refresh_documents(&self) -> anyhow::Result<()> {
        let clients: Vec<_> = self.servers.lock().await.values().cloned().collect();
        for client in clients.iter().filter(|client| client.is_alive()) {
            client.refresh_documents().await?;
        }
        Ok(())
    }

    /// Return the running server for `root`, starting one if needed.
    #[allow(
        clippy::await_holding_invalid_type,
        reason = "starts one server at a time"
    )]
    pub(super) async fn client(&self, selection: &Selection) -> anyhow::Result<Arc<LspClient>> {
        let key = &selection.key;
        let root = &key.root;
        let mut servers = self.servers.lock().await;
        if let Some(client) = servers.get(key) {
            if client.is_alive() {
                client.touch();
                let client = client.clone();
                trim(&mut servers, None);
                return Ok(client);
            }
            servers.remove(key);
        }

        trim(&mut servers, Some(key));

        tracing::info!(root = %root.display(), server = %key.name, "starting language server");
        let client = LspClient::start(&selection.config, root, key.name == "rust").await?;
        servers.insert(key.clone(), client.clone());
        tokio::spawn(reap_when_idle(
            Arc::downgrade(&self.servers),
            Arc::downgrade(&client),
            key.clone(),
        ));
        Ok(client)
    }
}

/// Whether no call holds `client`: the map holds one reference and
/// `others` more are known (the reaper's own), any further one is a call.
fn unused(client: &Arc<LspClient>, others: usize) -> bool {
    Arc::strong_count(client) == 1 + others && !client.busy()
}

/// Stops unused servers, most idle first, until the caps hold with `adding`
/// started too. Servers a call is using stay, even over the caps.
fn trim(servers: &mut HashMap<ServerKey, Arc<LspClient>>, adding: Option<&ServerKey>) {
    let adding_rust = adding.is_some_and(|key| key.name == "rust");
    loop {
        let rust = servers.keys().filter(|key| key.name == "rust").count();
        let too_many_rust = rust + usize::from(adding_rust) > 1;
        let too_many = servers.len() + usize::from(adding.is_some()) > MAX_SERVERS;
        if !too_many_rust && !too_many {
            return;
        }
        let most_idle = |rust_only: bool| {
            servers
                .iter()
                .filter(|(key, client)| unused(client, 0) && (!rust_only || key.name == "rust"))
                .max_by_key(|(_, client)| client.idle_for())
                .map(|(key, _)| key.clone())
        };
        let doomed = if too_many_rust { most_idle(true) } else { None }
            .or_else(|| too_many.then(|| most_idle(false)).flatten());
        let Some(doomed) = doomed else {
            return;
        };
        if let Some(evicted) = servers.remove(&doomed) {
            tracing::info!(root = %doomed.root.display(), "stopping least recently used language server");
            tokio::spawn(async move { evicted.shutdown().await });
        }
    }
}

#[allow(
    clippy::await_holding_invalid_type,
    reason = "dropped before each await"
)]
async fn reap_when_idle(servers: Weak<Servers>, client: Weak<LspClient>, key: ServerKey) {
    let mut wait = IDLE_TIMEOUT;
    loop {
        tokio::time::sleep(wait).await;
        let (Some(servers), Some(client)) = (servers.upgrade(), client.upgrade()) else {
            return;
        };
        let idle = client.idle_for();
        if client.is_alive() && (client.busy() || idle < IDLE_TIMEOUT) {
            // Used since, or still answering: sleep until the next deadline.
            wait = IDLE_TIMEOUT
                .saturating_sub(idle)
                .max(Duration::from_secs(1));
            continue;
        }
        let mut map = servers.lock().await;
        let ours = map
            .get(&key)
            .is_some_and(|current| Arc::ptr_eq(current, &client));
        // A call may have taken it while this waited for the lock.
        if ours && client.is_alive() && (!unused(&client, 1) || client.idle_for() < IDLE_TIMEOUT) {
            drop(map);
            wait = IDLE_TIMEOUT
                .saturating_sub(client.idle_for())
                .max(Duration::from_secs(1));
            continue;
        }
        if ours {
            map.remove(&key);
        }
        drop(map);
        tracing::info!(root = %client.root().display(), "stopping idle language server");
        client.shutdown().await;
        return;
    }
}

/// Find the Cargo workspace that contains `start`.
///
/// Prefers the outermost ancestor whose `Cargo.toml` declares `[workspace]`,
/// and falls back to the nearest `Cargo.toml`.
pub(crate) fn find_cargo_root(start: &Path) -> Option<PathBuf> {
    let mut nearest = None;
    let mut workspace = None;
    for dir in start.ancestors() {
        let manifest = dir.join("Cargo.toml");
        let Ok(text) = std::fs::read_to_string(&manifest) else {
            continue;
        };
        if nearest.is_none() {
            nearest = Some(dir.to_path_buf());
        }
        if text.lines().any(|line| line.trim() == "[workspace]") {
            workspace = Some(dir.to_path_buf());
        }
    }
    workspace.or(nearest)
}

/// Whether `path` is dependency or toolchain source rather than a project.
///
/// Such files are served by the project's server, not a server of their own.
pub(crate) fn is_dependency_source(path: &Path) -> bool {
    let names: Vec<_> = path
        .components()
        .filter_map(|component| match component {
            Component::Normal(name) => name.to_str(),
            _ => None,
        })
        .collect();
    names.windows(2).any(|pair| {
        matches!(
            pair,
            [".cargo", "registry" | "git"] | [".rustup", "toolchains"]
        )
    }) || ["CARGO_HOME", "RUSTUP_HOME"]
        .iter()
        .filter_map(std::env::var_os)
        .any(|home| path.starts_with(home))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cargo_root_prefers_outer_workspace() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let root = dir.path();
        std::fs::write(root.join("Cargo.toml"), "[workspace]\nmembers = [\"a\"]\n")
            .expect("write manifest");
        std::fs::create_dir_all(root.join("a/src")).expect("create member");
        std::fs::write(root.join("a/Cargo.toml"), "[package]\nname = \"a\"\n")
            .expect("write manifest");

        assert_eq!(
            find_cargo_root(&root.join("a/src")),
            Some(root.to_path_buf())
        );
    }

    #[test]
    fn cargo_root_falls_back_to_nearest_package() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let package = dir.path().join("pkg");
        std::fs::create_dir_all(package.join("src")).expect("create package");
        std::fs::write(package.join("Cargo.toml"), "[package]\nname = \"pkg\"\n")
            .expect("write manifest");

        assert_eq!(find_cargo_root(&package.join("src")), Some(package));
    }

    #[test]
    fn registry_and_toolchain_paths_are_dependencies() {
        assert!(is_dependency_source(Path::new(
            "/home/u/.cargo/registry/src/index/serde-1.0.0/src/lib.rs"
        )));
        assert!(is_dependency_source(Path::new(
            "/home/u/.rustup/toolchains/stable/lib/rustlib/src/rust/library/core/src/lib.rs"
        )));
        assert!(!is_dependency_source(Path::new("/srv/project/src/lib.rs")));
    }
}
