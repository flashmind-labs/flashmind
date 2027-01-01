//! Semantic code navigation through installed stdio language servers.
//!
//! [`LspTool`] answers definition, reference, implementation, hover and
//! symbol queries and diagnostics. [`LspManager`] starts servers on demand
//! for each language and project, and stops them when idle.

mod client;
mod history;
mod manager;
mod protocol;
mod rename;
mod servers;
mod tool;

use std::path::PathBuf;

pub use manager::LspManager;
pub use rename::{LineChange, PlannedFile, RenamePlan, RenameRequest};
pub use servers::LanguageServerConfig;
pub use tool::LspTool;

type AsyncMutex<T> = tokio::sync::Mutex<T>;

/// Find a `rust-analyzer` executable on `PATH`.
pub fn find_rust_analyzer() -> Option<PathBuf> {
    servers::executable("rust-analyzer")
}
