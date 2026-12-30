//! xAI server-side `web_search` and `x_search` configuration, serialization, and execution.

use anyhow::{Context, Result, bail, ensure};
use chrono::NaiveDate;
use flashmind_types::TokenUsage;
use reqwest::Client;
use secrecy::ExposeSecret;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use url::Url;

use crate::media_download::endpoint;
use crate::responses::AccessTokenSource;

use super::models::parse_usage;

const MAX_WEB_SEARCH_DOMAINS: usize = 5;
const MAX_X_SEARCH_HANDLES: usize = 20;

/// Approximate user location passed to xAI `web_search` to localize results.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaiUserLocation {
    /// Two-letter ISO 3166-1 alpha-2 country code (e.g. `"US"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub country: Option<String>,
    /// City name (e.g. `"Austin"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub city: Option<String>,
    /// Region or state name (e.g. `"Texas"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// IANA time zone identifier (e.g. `"America/Chicago"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timezone: Option<String>,
}

impl XaiUserLocation {
    fn is_empty(&self) -> bool {
        self.country.is_none()
            && self.city.is_none()
            && self.region.is_none()
            && self.timezone.is_none()
    }

    fn to_wire(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("type".into(), json!("approximate"));
        if let Some(country) = &self.country {
            obj.insert("country".into(), json!(country));
        }
        if let Some(city) = &self.city {
            obj.insert("city".into(), json!(city));
        }
        if let Some(region) = &self.region {
            obj.insert("region".into(), json!(region));
        }
        if let Some(timezone) = &self.timezone {
            obj.insert("timezone".into(), json!(timezone));
        }
        Value::Object(obj)
    }
}

/// Options for xAI's built-in `web_search` Responses API tool.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaiWebSearchOptions {
    /// Restrict search and browsing to these domains (at most 5). Mutually exclusive with `excluded_domains`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_domains: Vec<String>,
    /// Exclude these domains from search results (at most 5). Mutually exclusive with `allowed_domains`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded_domains: Vec<String>,
    /// Allow Grok to inspect images encountered on browsed pages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_image_understanding: Option<bool>,
    /// Allow Grok to run image searches and embed Markdown images in the answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_image_search: Option<bool>,
    /// Approximate user location for localized search queries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_location: Option<XaiUserLocation>,
}

impl XaiWebSearchOptions {
    pub fn to_tool_value(&self) -> Result<Value> {
        ensure!(
            self.allowed_domains.is_empty() || self.excluded_domains.is_empty(),
            "xAI web_search cannot set both allowed_domains and excluded_domains"
        );
        ensure!(
            self.allowed_domains.len() <= MAX_WEB_SEARCH_DOMAINS,
            "xAI web_search supports at most {MAX_WEB_SEARCH_DOMAINS} allowed_domains"
        );
        ensure!(
            self.excluded_domains.len() <= MAX_WEB_SEARCH_DOMAINS,
            "xAI web_search supports at most {MAX_WEB_SEARCH_DOMAINS} excluded_domains"
        );
        let mut tool = Map::new();
        tool.insert("type".into(), json!("web_search"));
        if !self.allowed_domains.is_empty() {
            tool.insert("allowed_domains".into(), json!(self.allowed_domains));
        }
        if !self.excluded_domains.is_empty() {
            tool.insert("excluded_domains".into(), json!(self.excluded_domains));
        }
        if let Some(enabled) = self.enable_image_understanding {
            tool.insert("enable_image_understanding".into(), json!(enabled));
        }
        if let Some(enabled) = self.enable_image_search {
            tool.insert("enable_image_search".into(), json!(enabled));
        }
        if let Some(location) = &self.user_location
            && !location.is_empty()
        {
            tool.insert("user_location".into(), location.to_wire());
        }
        Ok(Value::Object(tool))
    }
}

/// Options for xAI's built-in `x_search` Responses API tool.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaiXSearchOptions {
    /// Only search posts from these X handles, without `@` (at most 20). Mutually exclusive with `excluded_x_handles`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_x_handles: Vec<String>,
    /// Ignore posts from these X handles, without `@` (at most 20). Mutually exclusive with `allowed_x_handles`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub excluded_x_handles: Vec<String>,
    /// Inclusive start date in `YYYY-MM-DD` format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_date: Option<String>,
    /// Exclusive end date in `YYYY-MM-DD` format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_date: Option<String>,
    /// Allow Grok to inspect images in X posts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_image_understanding: Option<bool>,
    /// Allow Grok to inspect videos in X posts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_video_understanding: Option<bool>,
}

fn normalize_handles(handles: &[String], field: &str) -> Result<Vec<String>> {
    ensure!(
        handles.len() <= MAX_X_SEARCH_HANDLES,
        "xAI x_search supports at most {MAX_X_SEARCH_HANDLES} {field}"
    );
    let mut out = Vec::with_capacity(handles.len());
    for raw in handles {
        let trimmed = raw.trim().trim_start_matches('@');
        ensure!(
            !trimmed.is_empty(),
            "xAI x_search {field} cannot contain empty handles"
        );
        out.push(trimmed.to_owned());
    }
    Ok(out)
}

fn validate_iso_date(date: &str, field: &str) -> Result<()> {
    if date.len() != 10 || NaiveDate::parse_from_str(date, "%Y-%m-%d").is_err() {
        bail!("xAI x_search {field} must use YYYY-MM-DD format (got '{date}')");
    }
    Ok(())
}

impl XaiXSearchOptions {
    pub fn to_tool_value(&self) -> Result<Value> {
        ensure!(
            self.allowed_x_handles.is_empty() || self.excluded_x_handles.is_empty(),
            "xAI x_search cannot set both allowed_x_handles and excluded_x_handles"
        );
        let allowed = normalize_handles(&self.allowed_x_handles, "allowed_x_handles")?;
        let excluded = normalize_handles(&self.excluded_x_handles, "excluded_x_handles")?;
        if let Some(from) = &self.from_date {
            validate_iso_date(from, "from_date")?;
        }
        if let Some(to) = &self.to_date {
            validate_iso_date(to, "to_date")?;
        }
        let mut tool = Map::new();
        tool.insert("type".into(), json!("x_search"));
        if !allowed.is_empty() {
            tool.insert("allowed_x_handles".into(), json!(allowed));
        }
        if !excluded.is_empty() {
            tool.insert("excluded_x_handles".into(), json!(excluded));
        }
        if let Some(from) = &self.from_date {
            tool.insert("from_date".into(), json!(from));
        }
        if let Some(to) = &self.to_date {
            tool.insert("to_date".into(), json!(to));
        }
        if let Some(enabled) = self.enable_image_understanding {
            tool.insert("enable_image_understanding".into(), json!(enabled));
        }
        if let Some(enabled) = self.enable_video_understanding {
            tool.insert("enable_video_understanding".into(), json!(enabled));
        }
        Ok(Value::Object(tool))
    }
}

/// Server-side search tools enabled on `XaiProvider` completion turns.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XaiSearchConfig {
    /// Enable server-side `web_search`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub web_search: Option<XaiWebSearchOptions>,
    /// Enable server-side `x_search`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_search: Option<XaiXSearchOptions>,
    /// Cap the number of server-side agentic search turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_turns: Option<u32>,
}

impl XaiSearchConfig {
    pub(crate) fn server_tools(&self) -> Result<Vec<Value>> {
        let mut tools = Vec::new();
        if let Some(web) = &self.web_search {
            tools.push(web.to_tool_value()?);
        }
        if let Some(x) = &self.x_search {
            tools.push(x.to_tool_value()?);
        }
        Ok(tools)
    }
}

/// Grounded answer, citation URLs, and usage returned by a direct xAI search call.
#[derive(Debug, Clone)]
pub struct XaiSearchOutput {
    /// Answer text (including inline Markdown citations when emitted by Grok).
    pub text: String,
    /// Deduplicated source URLs from `response.citations` and `url_citation` annotations.
    pub citations: Vec<String>,
    /// Token and billing usage when reported by xAI.
    pub usage: Option<TokenUsage>,
}

pub(crate) fn extract_citations(response: &Value) -> Vec<String> {
    let mut urls = Vec::new();
    let mut push_unique = |candidate: &str| {
        if !candidate.is_empty() && !urls.iter().any(|existing| existing == candidate) {
            urls.push(candidate.to_owned());
        }
    };

    if let Some(list) = response.get("citations").and_then(Value::as_array) {
        for entry in list {
            if let Some(url) = entry.as_str() {
                push_unique(url);
            } else if let Some(url) = entry.get("url").and_then(Value::as_str) {
                push_unique(url);
            }
        }
    }

    if let Some(output) = response.get("output").and_then(Value::as_array) {
        for item in output {
            let Some(contents) = item.get("content").and_then(Value::as_array) else {
                continue;
            };
            for content in contents {
                let Some(annotations) = content.get("annotations").and_then(Value::as_array) else {
                    continue;
                };
                for annotation in annotations {
                    if let Some(url) = annotation.get("url").and_then(Value::as_str) {
                        push_unique(url);
                    }
                }
            }
        }
    }
    urls
}

fn extract_output_text(response: &Value) -> String {
    if let Some(text) = response.get("output_text").and_then(Value::as_str)
        && !text.is_empty()
    {
        return text.to_owned();
    }
    let mut sections = Vec::new();
    if let Some(output) = response.get("output").and_then(Value::as_array) {
        for item in output {
            if item.get("type").and_then(Value::as_str) != Some("message") {
                continue;
            }
            let Some(contents) = item.get("content").and_then(Value::as_array) else {
                continue;
            };
            for part in contents {
                if part.get("type").and_then(Value::as_str) == Some("output_text")
                    && let Some(text) = part.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    sections.push(text);
                }
            }
        }
    }
    sections.join("\n\n")
}

pub(crate) struct SearchCall<'a> {
    pub(crate) client: &'a Client,
    pub(crate) base_url: &'a Url,
    pub(crate) tokens: &'a dyn AccessTokenSource,
    pub(crate) model: &'a str,
    pub(crate) query: &'a str,
    pub(crate) tool: Value,
    pub(crate) max_turns: Option<u32>,
    pub(crate) extra: &'a Map<String, Value>,
}

pub(crate) async fn execute_search(call: SearchCall<'_>) -> Result<XaiSearchOutput> {
    ensure!(
        !call.query.trim().is_empty(),
        "xAI search query cannot be empty"
    );
    let mut body = json!({
        "model": call.model,
        "input": [{"role": "user", "content": call.query}],
        "tools": [call.tool],
        "store": false,
        "stream": false,
    });
    if let Some(turns) = call.max_turns {
        ensure!(turns > 0, "xAI search max_turns must be at least 1");
        body["max_turns"] = json!(turns);
    }
    let body = crate::http::add_extra_args(body, call.extra)?;
    let url = endpoint(call.base_url, &["responses"])?;
    let token = call.tokens.access_token().await?;
    let response = call
        .client
        .post(url)
        .bearer_auth(token.expose_secret())
        .json(&body)
        .send()
        .await
        .context("xAI search request failed")?;
    let status = response.status();
    let bytes = response
        .bytes()
        .await
        .context("cannot read xAI search response")?;
    if !status.is_success() {
        bail!(
            "xAI search failed ({status}): {}",
            String::from_utf8_lossy(&bytes)
        );
    }
    let payload: Value =
        serde_json::from_slice(&bytes).context("invalid JSON in xAI search response")?;
    let text = extract_output_text(&payload);
    let citations = extract_citations(&payload);
    let response_model = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let usage = payload
        .get("usage")
        .map(|u| parse_usage(u, response_model))
        .transpose()?;
    Ok(XaiSearchOutput {
        text,
        citations,
        usage,
    })
}
