//! GitHub Copilot subscription provider using the official Copilot CLI JSON-RPC server.
//!
//! [`CopilotProvider`] speaks the documented JSON-RPC 2.0 protocol exposed by
//! `copilot --server --stdio` and external `copilot-runtime --server` TCP
//! listeners. It never calls private Copilot HTTP endpoints or borrows editor
//! OAuth client identifiers.

mod client;
mod login;
mod provider;
mod types;

pub use login::login;
pub use provider::{CopilotProvider, CopilotProviderBuilder};
pub use types::{CopilotAuth, CopilotError, CopilotTransport};

#[cfg(test)]
mod tests;
