//! Shared HTTP client, error handling, and response types for the Firecrawl v2 API.

use std::time::Duration;

use reqwest::Method;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use tracing::{Instrument, info_span};
use url::Url;

use crate::utils::http_client;

pub(super) const FIRECRAWL_BASE_V2: &str = "https://api.firecrawl.dev/v2";
pub(super) const POLL_INTERVAL: Duration = Duration::from_secs(3);
pub(super) const JOB_TIMEOUT: Duration = Duration::from_secs(120);
/// Most characters of a scraped or parsed document handed to the model.
pub(super) const MAX_SCRAPE_CHARS: usize = 30_000;
/// Longest wait for a Firecrawl request that sets no `timeout` of its own.
pub(super) const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
/// Added to a request's own `timeout`, for Firecrawl to answer once it gives up.
pub(super) const REQUEST_MARGIN: Duration = Duration::from_secs(15);

/// What the model sees when Firecrawl refuses a request. Only the short
/// `error` field of a client error is kept, never the raw body, which can
/// echo the request.
pub(super) fn api_error(status: reqwest::StatusCode, body: &str) -> String {
    let code = status.as_u16();
    let reason = match code {
        401 => "credentials were rejected".to_owned(),
        402 => "credits are exhausted".to_owned(),
        429 => "rate limited, try again shortly".to_owned(),
        400..=499 => serde_json::from_str::<Value>(body)
            .ok()
            .and_then(|v| {
                let error = v.get("error")?.as_str()?;
                // A 400 names what was wrong in `details`, as in "Maximum of
                // 10 URLs allowed per request".
                let details: Vec<&str> = v
                    .get("details")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|d| d.get("message")?.as_str())
                    .collect();
                let reason = if details.is_empty() {
                    error.to_owned()
                } else {
                    format!("{error}: {}", details.join("; "))
                };
                Some(reason.chars().take(300).collect())
            })
            .unwrap_or_else(|| "the request was rejected".to_owned()),
        _ => "temporarily unavailable".to_owned(),
    };
    format!("Firecrawl HTTP {code}: {reason}")
}

/// Cuts `text` to [`MAX_SCRAPE_CHARS`], saying how long it was.
pub(super) fn cap(text: &str) -> String {
    let total = text.chars().count();
    if total <= MAX_SCRAPE_CHARS {
        return text.to_owned();
    }
    let kept: String = text.chars().take(MAX_SCRAPE_CHARS).collect();
    format!("{kept}\n\n[truncated: {total} characters in total]")
}

/// Names one Firecrawl call: `error` prefixes errors returned to the caller,
/// `log` prefixes log lines.
#[derive(Clone, Copy)]
pub(super) struct Tags {
    pub(super) error: &'static str,
    pub(super) log: &'static str,
}

/// How a polled Firecrawl job ended.
pub(super) enum PollOutcome<T> {
    Completed(T),
    Failed(T),
    TimedOut,
    Cancelled,
}

/// Authenticated client for the Firecrawl v2 API, shared by every tool here.
#[derive(Clone)]
pub(super) struct FirecrawlApi {
    client: reqwest::Client,
    api_key: String,
    base_url: String,
    poll_interval: Duration,
    job_timeout: Duration,
}

struct RequestSpec<'a> {
    method: Method,
    url: &'a str,
    query: Option<&'a [(&'a str, String)]>,
    body: Option<&'a Value>,
    wait: Duration,
    tags: Tags,
    detail: String,
}

impl FirecrawlApi {
    pub(super) fn new(api_key: String) -> Self {
        Self {
            client: http_client(),
            api_key,
            base_url: FIRECRAWL_BASE_V2.to_owned(),
            poll_interval: POLL_INTERVAL,
            job_timeout: JOB_TIMEOUT,
        }
    }

    #[cfg(test)]
    pub(super) fn with_base_url(api_key: String, base_url: String) -> Self {
        Self {
            client: http_client(),
            api_key,
            base_url: base_url.trim_end_matches('/').to_owned(),
            poll_interval: Duration::from_millis(10),
            job_timeout: Duration::from_secs(5),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    /// Computes request timeout from an optional JSON `timeout` field (in ms).
    fn request_wait(body: Option<&Value>) -> Duration {
        body.and_then(|v| v.get("timeout"))
            .and_then(Value::as_u64)
            .map_or(REQUEST_TIMEOUT, |ms| {
                Duration::from_millis(ms) + REQUEST_MARGIN
            })
            .max(REQUEST_TIMEOUT)
    }

    async fn send_request(
        &self,
        req_spec: RequestSpec<'_>,
    ) -> anyhow::Result<Result<String, String>> {
        let mut retried = false;
        let response = loop {
            let mut req = self
                .client
                .request(req_spec.method.clone(), req_spec.url)
                .header("Authorization", format!("Bearer {}", self.api_key))
                .timeout(req_spec.wait);
            if let Some(q) = req_spec.query
                && !q.is_empty()
            {
                req = req.query(q);
            }
            if let Some(json_body) = req_spec.body {
                req = req.json(json_body);
            }
            let sent = req
                .send()
                .instrument(info_span!(target: "prompt_trace", "step",
                    step = "api_call",
                    detail = req_spec.detail.as_str(),
                ))
                .await;
            match sent {
                Ok(response) => break response,
                // A connection that never opened sent nothing, so one more
                // try cannot run the request twice.
                Err(e) if e.is_connect() && !retried => {
                    tracing::warn!(err = %e, "{}: connect failed, retrying", req_spec.tags.log);
                    retried = true;
                }
                Err(e) if e.is_timeout() => {
                    anyhow::bail!(
                        "{}: Firecrawl did not answer within {}s",
                        req_spec.tags.error,
                        req_spec.wait.as_secs()
                    )
                }
                Err(e) => anyhow::bail!("{}: could not reach Firecrawl: {e}", req_spec.tags.error),
            }
        };

        let status = response.status();
        let body_text = response.text().await.unwrap_or_default();

        if !status.is_success() {
            if status.as_u16() == 429 {
                tracing::warn!("{}: rate limited (429)", req_spec.tags.log);
            } else {
                tracing::error!(status = status.as_u16(), "{}: API error", req_spec.tags.log);
            }
            return Ok(Err(api_error(status, &body_text)));
        }

        Ok(Ok(body_text))
    }

    pub(super) async fn get(
        &self,
        path: &str,
        query: &[(&str, String)],
        tags: Tags,
        detail: String,
    ) -> anyhow::Result<Result<String, String>> {
        let url = self.url(path);
        self.send_request(RequestSpec {
            method: Method::GET,
            url: &url,
            query: Some(query),
            body: None,
            wait: REQUEST_TIMEOUT,
            tags,
            detail,
        })
        .await
    }

    /// Follow a pagination `next` URL returned by Firecrawl. Refuses URLs that
    /// point to a different origin than `self.base_url` so credentials are
    /// never sent elsewhere.
    pub(super) async fn get_next_url(
        &self,
        next_url: &str,
        tags: Tags,
        detail: String,
    ) -> anyhow::Result<Result<String, String>> {
        let base = Url::parse(&self.base_url)
            .map_err(|e| anyhow::anyhow!("{}: invalid base url: {e}", tags.error))?;
        let target = Url::parse(next_url)
            .map_err(|e| anyhow::anyhow!("{}: invalid next url: {e}", tags.error))?;
        if base.origin() != target.origin() {
            anyhow::bail!(
                "{}: refusing to follow pagination URL on different origin",
                tags.error
            );
        }
        self.send_request(RequestSpec {
            method: Method::GET,
            url: target.as_str(),
            query: None,
            body: None,
            wait: REQUEST_TIMEOUT,
            tags,
            detail,
        })
        .await
    }

    pub(super) async fn post(
        &self,
        path: &str,
        body: &Value,
        tags: Tags,
        detail: String,
    ) -> anyhow::Result<Result<String, String>> {
        let url = self.url(path);
        let wait = Self::request_wait(Some(body));
        self.send_request(RequestSpec {
            method: Method::POST,
            url: &url,
            query: None,
            body: Some(body),
            wait,
            tags,
            detail,
        })
        .await
    }

    pub(super) async fn post_with_wait(
        &self,
        path: &str,
        body: &Value,
        wait: Duration,
        tags: Tags,
        detail: String,
    ) -> anyhow::Result<Result<String, String>> {
        let url = self.url(path);
        self.send_request(RequestSpec {
            method: Method::POST,
            url: &url,
            query: None,
            body: Some(body),
            wait,
            tags,
            detail,
        })
        .await
    }

    pub(super) async fn patch(
        &self,
        path: &str,
        body: &Value,
        tags: Tags,
        detail: String,
    ) -> anyhow::Result<Result<String, String>> {
        let url = self.url(path);
        let wait = Self::request_wait(Some(body));
        self.send_request(RequestSpec {
            method: Method::PATCH,
            url: &url,
            query: None,
            body: Some(body),
            wait,
            tags,
            detail,
        })
        .await
    }

    pub(super) async fn delete(
        &self,
        path: &str,
        tags: Tags,
        detail: String,
    ) -> anyhow::Result<Result<String, String>> {
        let url = self.url(path);
        self.send_request(RequestSpec {
            method: Method::DELETE,
            url: &url,
            query: None,
            body: None,
            wait: REQUEST_TIMEOUT,
            tags,
            detail,
        })
        .await
    }

    pub(super) async fn post_multipart(
        &self,
        path: &str,
        form: reqwest::multipart::Form,
        wait: Duration,
        tags: Tags,
        detail: String,
    ) -> anyhow::Result<Result<String, String>> {
        let url = self.url(path);
        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .timeout(wait)
            .multipart(form)
            .send()
            .instrument(info_span!(target: "prompt_trace", "step",
                step = "api_call",
                detail = detail.as_str(),
            ))
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    anyhow::anyhow!(
                        "{}: Firecrawl did not answer within {}s",
                        tags.error,
                        wait.as_secs()
                    )
                } else {
                    anyhow::anyhow!("{}: could not reach Firecrawl: {e}", tags.error)
                }
            })?;

        let status = response.status();
        let body_text = response.text().await.unwrap_or_default();

        if !status.is_success() {
            if status.as_u16() == 429 {
                tracing::warn!("{}: rate limited (429)", tags.log);
            } else {
                tracing::error!(status = status.as_u16(), "{}: API error", tags.log);
            }
            return Ok(Err(api_error(status, &body_text)));
        }

        Ok(Ok(body_text))
    }

    /// Poll the job `id` under `path` until it completes, fails, times out, or
    /// is cancelled. Transient HTTP or JSON errors are retried until timeout.
    pub(super) async fn poll<T: DeserializeOwned>(
        &self,
        path: &str,
        id: &str,
        tags: Tags,
        cancel: &CancellationToken,
        status_of: fn(&T) -> &str,
    ) -> anyhow::Result<PollOutcome<T>> {
        let poll_url = self.url(&format!("{path}/{id}"));
        let deadline = tokio::time::Instant::now() + self.job_timeout;
        let mut poll_count = 0u32;

        loop {
            tokio::select! {
                _ = cancel.cancelled() => {
                    tracing::debug!(job_id = %id, "{}: cancelled while polling", tags.log);
                    return Ok(PollOutcome::Cancelled);
                }
                _ = tokio::time::sleep(self.poll_interval) => {}
            }

            if tokio::time::Instant::now() > deadline {
                tracing::warn!(
                    job_id = %id,
                    polls = poll_count,
                    timeout_secs = self.job_timeout.as_secs(),
                    "{}: timed out",
                    tags.log
                );
                return Ok(PollOutcome::TimedOut);
            }

            poll_count += 1;
            tracing::debug!(job_id = %id, poll = poll_count, "{}: polling status", tags.log);

            let resp = self
                .client
                .get(&poll_url)
                .header("Authorization", format!("Bearer {}", self.api_key))
                .timeout(REQUEST_TIMEOUT)
                .send()
                .instrument(info_span!(target: "prompt_trace", "step",
                    step = "api_call",
                    detail = format!("GET {path}/{id} poll={poll_count}").as_str(),
                ))
                .await
                .map_err(|e| anyhow::anyhow!("{}: {e}", tags.error))?;

            if !resp.status().is_success() {
                tracing::warn!(
                    status = resp.status().as_u16(),
                    "{}: poll request failed",
                    tags.log
                );
                continue;
            }

            let poll_body = resp.text().await.unwrap_or_default();
            let status_resp: T = match serde_json::from_str(&poll_body) {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!(err = %e, "{}: failed to parse poll response", tags.log);
                    continue;
                }
            };

            let status = status_of(&status_resp);
            tracing::debug!(status = %status, "{}: poll result", tags.log);

            match status {
                "completed" => return Ok(PollOutcome::Completed(status_resp)),
                "failed" | "cancelled" => return Ok(PollOutcome::Failed(status_resp)),
                _ => continue, // "scraping", "processing", "queued", etc.
            }
        }
    }

    /// Best-effort cancel of a running job (crawl, batch scrape, or agent).
    pub(super) async fn cancel_best_effort(&self, path: &str, id: &str, tags: Tags) {
        let cancel_path = format!("{path}/{id}");
        let detail = format!("DELETE {cancel_path}");
        if let Err(e) = self.delete(&cancel_path, tags, detail).await {
            tracing::debug!(err = %e, job_id = %id, "{}: best-effort cancel failed", tags.log);
        }
    }
}

/// A string, or the first string of a list; anything else is `None`.
pub(super) fn first_string<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(match Value::deserialize(deserializer)? {
        Value::String(s) => Some(s),
        Value::Array(items) => items
            .into_iter()
            .find_map(|v| v.as_str().map(str::to_owned)),
        _ => None,
    })
}

/// Accepts either a single string or a list of strings/JSON format objects.
pub(super) fn deserialize_format_list<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<Value>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de;

    struct FormatList;

    impl<'de> de::Visitor<'de> for FormatList {
        type Value = Option<Vec<Value>>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a format string or array of format strings/objects")
        }

        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(Some(vec![Value::String(v.to_owned())]))
        }

        fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut v = Vec::new();
            while let Some(item) = seq.next_element::<Value>()? {
                v.push(item);
            }
            Ok(Some(v))
        }
    }

    deserializer.deserialize_any(FormatList)
}

/// Supported string format names for `/scrape` and `/batch/scrape`.
pub(super) const SUPPORTED_SCRAPE_FORMATS: &[&str] = &[
    "markdown",
    "html",
    "rawHtml",
    "rawBase64",
    "links",
    "linksWithText",
    "images",
    "emails",
    "phoneNumbers",
    "screenshot",
    "summary",
    "highlights",
    "branding",
    "changeTracking",
    "json",
    "question",
    "product",
    "menu",
    "audio",
    "video",
    "attributes",
    "parse",
    "network",
];

/// Validate and normalize format specs (string names or format objects with a `type` field).
pub(super) fn normalize_scrape_formats(formats: Option<&[Value]>) -> anyhow::Result<Vec<Value>> {
    let Some(items) = formats else {
        return Ok(vec![json!({"type": "markdown"})]);
    };
    anyhow::ensure!(!items.is_empty(), "formats must not be empty");
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Value::String(name) => {
                anyhow::ensure!(
                    SUPPORTED_SCRAPE_FORMATS.contains(&name.as_str()),
                    "unsupported scrape format: {name}"
                );
                out.push(json!({ "type": name }));
            }
            Value::Object(obj) => {
                let kind = obj
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("format object must include a string 'type'"))?;
                anyhow::ensure!(
                    SUPPORTED_SCRAPE_FORMATS.contains(&kind),
                    "unsupported scrape format: {kind}"
                );
                out.push(Value::Object(obj.clone()));
            }
            _ => anyhow::bail!("each format must be a string or an object with a 'type' field"),
        }
    }
    Ok(out)
}

/// Page metadata returned by `/scrape`, `/batch/scrape`, `/crawl`, and `/parse`.
/// Repeated meta tags arrive as a JSON array, so each string field accepts
/// either a string or the first string of an array.
#[derive(Deserialize, Serialize, Default, Clone)]
pub(super) struct ScrapeMetadata {
    #[serde(default, deserialize_with = "first_string")]
    pub(super) title: Option<String>,
    #[serde(default, deserialize_with = "first_string")]
    pub(super) description: Option<String>,
    #[serde(rename = "sourceURL", default, deserialize_with = "first_string")]
    pub(super) source_url: Option<String>,
    #[serde(default, deserialize_with = "first_string")]
    pub(super) url: Option<String>,
    #[serde(default, deserialize_with = "first_string")]
    pub(super) keywords: Option<String>,
    #[serde(rename = "scrapeId", default, deserialize_with = "first_string")]
    pub(super) scrape_id: Option<String>,
    #[serde(rename = "statusCode", default)]
    pub(super) status_code: Option<u16>,
    #[serde(rename = "contentType", default, deserialize_with = "first_string")]
    pub(super) content_type: Option<String>,
}

/// Shared `/scrape` and `/parse` data payload.
#[derive(Deserialize, Serialize, Default)]
pub(super) struct ScrapeData {
    #[serde(default)]
    pub(super) markdown: Option<String>,
    #[serde(default)]
    pub(super) summary: Option<String>,
    #[serde(default)]
    pub(super) html: Option<String>,
    #[serde(rename = "rawHtml", default)]
    pub(super) raw_html: Option<String>,
    #[serde(rename = "rawBase64", default)]
    pub(super) raw_base64: Option<String>,
    #[serde(default)]
    pub(super) links: Option<Vec<String>>,
    #[serde(rename = "linksWithText", default)]
    pub(super) links_with_text: Option<Value>,
    #[serde(default)]
    pub(super) images: Option<Value>,
    #[serde(default)]
    pub(super) emails: Option<Vec<String>>,
    #[serde(rename = "phoneNumbers", default)]
    pub(super) phone_numbers: Option<Vec<String>>,
    #[serde(default)]
    pub(super) screenshot: Option<String>,
    #[serde(default)]
    pub(super) answer: Option<String>,
    #[serde(default)]
    pub(super) highlights: Option<Value>,
    #[serde(default)]
    pub(super) json: Option<Value>,
    #[serde(default)]
    pub(super) branding: Option<Value>,
    #[serde(rename = "changeTracking", default)]
    pub(super) change_tracking: Option<Value>,
    #[serde(default)]
    pub(super) product: Option<Value>,
    #[serde(default)]
    pub(super) menu: Option<Value>,
    #[serde(default)]
    pub(super) attributes: Option<Value>,
    #[serde(default)]
    pub(super) parsed: Option<Value>,
    #[serde(default)]
    pub(super) warning: Option<String>,
    #[serde(default)]
    pub(super) metadata: ScrapeMetadata,
}

/// Render a [`ScrapeData`] payload into readable markdown for the model.
pub(super) fn render_scrape_data(
    data: &ScrapeData,
    fallback_url: Option<&str>,
    top_warning: Option<&str>,
) -> String {
    let mut output = String::new();

    let title = data
        .metadata
        .title
        .clone()
        .unwrap_or_else(|| "Untitled".into());
    output.push_str(&format!("# {title}\n\n"));

    if let Some(ref desc) = data.metadata.description {
        output.push_str(&format!("**Description:** {desc}\n\n"));
    }

    if let Some(url) = data
        .metadata
        .source_url
        .as_deref()
        .or(data.metadata.url.as_deref())
        .or(fallback_url)
    {
        output.push_str(&format!("**URL:** {url}\n\n"));
    }

    if let Some(ref scrape_id) = data.metadata.scrape_id {
        output.push_str(&format!("**Scrape ID:** {scrape_id}\n\n"));
    }

    if let Some(warning) = data.warning.as_deref().or(top_warning) {
        output.push_str(&format!("**Warning:** {warning}\n\n"));
    }

    if let Some(ref summary) = data.summary {
        output.push_str("## Summary\n\n");
        output.push_str(&cap(summary));
        output.push_str("\n\n");
    }

    if let Some(ref answer) = data.answer {
        output.push_str("## Answer\n\n");
        output.push_str(&cap(answer));
        output.push_str("\n\n");
    }

    if let Some(ref highlights) = data.highlights {
        append_json_section(&mut output, "Highlights", highlights);
    }

    if let Some(ref md) = data.markdown {
        output.push_str("## Content\n\n");
        output.push_str(&cap(md));
        output.push('\n');
    }

    if let Some(ref html) = data.html {
        output.push_str("## HTML\n\n```html\n");
        output.push_str(&cap(html));
        output.push_str("\n```\n\n");
    }

    if let Some(ref raw_html) = data.raw_html {
        output.push_str("## Raw HTML\n\n```html\n");
        output.push_str(&cap(raw_html));
        output.push_str("\n```\n\n");
    }

    if let Some(ref raw_base64) = data.raw_base64 {
        output.push_str("## Raw Base64\n\n");
        output.push_str(&cap(raw_base64));
        output.push_str("\n\n");
    }

    if let Some(ref links) = data.links {
        output.push_str(&format!("## Links ({} found)\n\n", links.len()));
        for link in links.iter().take(50) {
            output.push_str(&format!("- {link}\n"));
        }
        if links.len() > 50 {
            output.push_str(&format!("\n... and {} more links\n", links.len() - 50));
        }
        output.push('\n');
    }

    if let Some(ref links_with_text) = data.links_with_text {
        append_json_section(&mut output, "Links With Text", links_with_text);
    }

    if let Some(ref images) = data.images {
        append_json_section(&mut output, "Images", images);
    }

    if let Some(ref emails) = data.emails
        && !emails.is_empty()
    {
        output.push_str("## Emails\n\n");
        for email in emails {
            output.push_str(&format!("- {email}\n"));
        }
        output.push('\n');
    }

    if let Some(ref phones) = data.phone_numbers
        && !phones.is_empty()
    {
        output.push_str("## Phone Numbers\n\n");
        for phone in phones {
            output.push_str(&format!("- {phone}\n"));
        }
        output.push('\n');
    }

    if let Some(ref screenshot) = data.screenshot {
        output.push_str(&format!("## Screenshot\n\n![Screenshot]({screenshot})\n\n"));
    }

    for (heading, value) in [
        ("JSON", &data.json),
        ("Branding", &data.branding),
        ("Change Tracking", &data.change_tracking),
        ("Product", &data.product),
        ("Menu", &data.menu),
        ("Attributes", &data.attributes),
        ("Parsed", &data.parsed),
    ] {
        if let Some(val) = value {
            append_json_section(&mut output, heading, val);
        }
    }

    output
}

fn append_json_section(output: &mut String, heading: &str, value: &Value) {
    let pretty = serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string());
    output.push_str(&format!(
        "## {heading}\n\n```json\n{}\n```\n\n",
        cap(&pretty)
    ));
}

/// Insert an optional field into a JSON object map.
pub(super) fn insert_opt<T: Serialize>(map: &mut Map<String, Value>, key: &str, val: Option<T>) {
    if let Some(v) = val
        && let Ok(serialized) = serde_json::to_value(v)
    {
        map.insert(key.to_owned(), serialized);
    }
}

/// Format any JSON value concisely, capping very large payloads.
pub(super) fn pretty_capped(value: &Value) -> String {
    let text = serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string());
    cap(&text)
}

#[cfg(test)]
pub(super) mod test_support {
    use std::sync::{Arc, Mutex};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// Captured HTTP request received by [`MockServer`].
    #[derive(Debug, Clone)]
    pub(in crate::firecrawl) struct RecordedRequest {
        pub(in crate::firecrawl) method: String,
        pub(in crate::firecrawl) path: String,
        pub(in crate::firecrawl) headers: String,
        pub(in crate::firecrawl) body: String,
    }

    /// Minimal scripted HTTP server for testing Firecrawl tools offline.
    pub(in crate::firecrawl) struct MockServer {
        pub(in crate::firecrawl) base_url: String,
        pub(in crate::firecrawl) requests: Arc<Mutex<Vec<RecordedRequest>>>,
    }

    impl MockServer {
        pub(in crate::firecrawl) async fn start(responses: Vec<(u16, String)>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let requests = Arc::new(Mutex::new(Vec::new()));
            let reqs_clone = Arc::clone(&requests);

            tokio::spawn(async move {
                let mut iter = responses.into_iter();
                while let Ok((mut socket, _)) = listener.accept().await {
                    let req = read_http_request(&mut socket).await;
                    reqs_clone.lock().unwrap().push(req);
                    let (status, body) = iter
                        .next()
                        .unwrap_or((500, r#"{"error":"unexpected extra request"}"#.into()));
                    let reason = match status {
                        200 => "OK",
                        400 => "Bad Request",
                        401 => "Unauthorized",
                        402 => "Payment Required",
                        403 => "Forbidden",
                        404 => "Not Found",
                        429 => "Too Many Requests",
                        _ => "Internal Server Error",
                    };
                    let reply = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(reply.as_bytes()).await;
                    let _ = socket.shutdown().await;
                }
            });

            Self {
                base_url: format!("http://{addr}"),
                requests,
            }
        }
    }

    async fn read_http_request(socket: &mut tokio::net::TcpStream) -> RecordedRequest {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            let n = socket.read(&mut chunk).await.unwrap_or(0);
            if n == 0 {
                break buf.len();
            }
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos;
            }
        };

        let headers_text = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let content_length = headers_text
            .lines()
            .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                k.eq_ignore_ascii_case("content-length")
                    .then(|| v.trim().parse::<usize>().ok())?
            })
            .unwrap_or(0);

        let body_start = (header_end + 4).min(buf.len());
        while buf.len().saturating_sub(body_start) < content_length {
            let n = socket.read(&mut chunk).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
        }

        let body = String::from_utf8_lossy(&buf[body_start..]).into_owned();
        let first_line = headers_text.lines().next().unwrap_or("");
        let mut parts = first_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_owned();
        let path = parts.next().unwrap_or("").to_owned();

        RecordedRequest {
            method,
            path,
            headers: headers_text,
            body,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn api_error_keeps_the_body_out() {
        let body = r#"{"success":false,"error":"Invalid URL","echo":"Bearer fc-secret"}"#;
        let msg = api_error(reqwest::StatusCode::BAD_REQUEST, body);
        assert_eq!(msg, "Firecrawl HTTP 400: Invalid URL");
        let msg = api_error(reqwest::StatusCode::UNAUTHORIZED, body);
        assert!(!msg.contains("fc-secret"));
        let unsupported = r#"{"success":false,"error":"We do not support this site."}"#;
        let msg = api_error(reqwest::StatusCode::FORBIDDEN, unsupported);
        assert_eq!(msg, "Firecrawl HTTP 403: We do not support this site.");
        let msg = api_error(reqwest::StatusCode::BAD_GATEWAY, "Bearer fc-secret");
        assert_eq!(msg, "Firecrawl HTTP 502: temporarily unavailable");
        let too_many = r#"{"success":false,"error":"Bad Request","details":[{"code":"too_big","message":"Maximum of 10 URLs allowed per request while in beta."}]}"#;
        let msg = api_error(reqwest::StatusCode::BAD_REQUEST, too_many);
        assert_eq!(
            msg,
            "Firecrawl HTTP 400: Bad Request: Maximum of 10 URLs allowed per request while in beta."
        );
    }

    #[test]
    fn cap_cuts_long_pages() {
        assert_eq!(cap("short"), "short");
        let long = "é".repeat(MAX_SCRAPE_CHARS + 5);
        let capped = cap(&long);
        assert!(capped.starts_with(&"é".repeat(MAX_SCRAPE_CHARS)));
        assert!(capped.ends_with(&format!(
            "[truncated: {} characters in total]",
            MAX_SCRAPE_CHARS + 5
        )));
    }

    #[tokio::test]
    async fn get_next_url_rejects_different_origin_and_sends_bearer_on_same_origin() {
        let server = test_support::MockServer::start(vec![(200, r#"{"ok":true}"#.into())]).await;
        let api = FirecrawlApi::with_base_url("fc-test-token".into(), server.base_url.clone());
        let tags = Tags {
            error: "test",
            log: "test",
        };
        let err = api
            .get_next_url("https://evil.invalid/steal", tags, "GET next".into())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("different origin"));

        let ok = api
            .get_next_url(
                &format!("{}/crawl/1?skip=1", server.base_url),
                tags,
                "GET next".into(),
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ok, r#"{"ok":true}"#);
        let reqs = server.requests.lock().unwrap();
        assert!(
            reqs[0]
                .headers
                .to_ascii_lowercase()
                .contains("authorization: bearer fc-test-token")
        );
    }
}
