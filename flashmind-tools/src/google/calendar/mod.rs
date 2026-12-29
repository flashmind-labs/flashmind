//! Native Google Calendar API tools.
//!
//! Provides 6 tools for listing calendars, listing/creating/updating/deleting
//! events via the Google Calendar v3 REST API.

pub mod tools;
pub mod types;

use anyhow::Result;

use super::client::{GoogleClient, GoogleConfig};

pub const BASE_URL: &str = "https://www.googleapis.com/calendar/v3";
pub const SCOPE: &str = "https://www.googleapis.com/auth/calendar";
/// Scopes of the read tools: the calendar list and the events.
pub const READONLY_SCOPE: &str = "https://www.googleapis.com/auth/calendar.calendarlist.readonly \
     https://www.googleapis.com/auth/calendar.events.readonly";

/// The scope to request for all tools, or for the read tools only.
pub(crate) fn scope(readonly: bool) -> &'static str {
    if readonly { READONLY_SCOPE } else { SCOPE }
}

/// Type alias for a Google client configured for the Calendar API.
pub type CalendarClient = GoogleClient;

/// Create a new authenticated Google Calendar API client.
pub fn new_client(config: &GoogleConfig) -> Result<CalendarClient> {
    GoogleClient::new(config.clone(), BASE_URL, SCOPE)
}
