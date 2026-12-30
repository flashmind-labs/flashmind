//! Native Google API tool implementations.
//!
//! Provides authenticated access to Gmail, Calendar, and Contacts APIs
//! without requiring external MCP servers.

pub mod auth;
pub mod auth_tool;
pub mod client;

#[cfg(feature = "google-calendar")]
pub mod calendar;
#[cfg(feature = "google-contacts")]
pub mod contacts;
#[cfg(feature = "gmail")]
pub mod gmail;

pub use client::GoogleConfig;

use std::sync::Arc;

use anyhow::Result;
use flashmind_types::Tool;

/// The tools of every enabled Google service, each service with its own client.
pub(crate) fn service_tools(config: &GoogleConfig, readonly: bool) -> Result<Vec<Arc<dyn Tool>>> {
    let client =
        |base_url, scope| client::GoogleClient::new(config.clone(), base_url, scope).map(Arc::new);
    let mut tools = Vec::new();
    #[cfg(feature = "gmail")]
    tools.extend(gmail::tools::service_tools(
        client(gmail::BASE_URL, gmail::scope(readonly))?,
        readonly,
    ));
    #[cfg(feature = "google-calendar")]
    tools.extend(calendar::tools::service_tools(
        client(calendar::BASE_URL, calendar::scope(readonly))?,
        readonly,
    ));
    #[cfg(feature = "google-contacts")]
    tools.extend(contacts::tools::service_tools(
        client(contacts::BASE_URL, contacts::scope(readonly))?,
        readonly,
    ));
    Ok(tools)
}
