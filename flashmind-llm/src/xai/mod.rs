//! xAI Grok provider supporting the Responses API, server-side search,
//! Grok Imagine image and video generation, and text-to-speech.
//!
//! Authentication supports either a direct xAI API key (`https://api.x.ai/v1`)
//! or an eligible subscription token routed through
//! `https://cli-chat-proxy.grok.com/v1` without silent fallback between them.

mod media;
mod models;
mod provider;
mod responses;
mod search;
mod speech;

pub use provider::{XAI_API_BASE_URL, XAI_SUBSCRIPTION_PROXY_URL, XaiProvider};
pub use search::{
    XaiSearchConfig, XaiSearchOutput, XaiUserLocation, XaiWebSearchOptions, XaiXSearchOptions,
};
