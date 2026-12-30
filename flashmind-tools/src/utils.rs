//! Shared utilities for tool implementations.
//!
//! Mirrors `src/utils/` from the binary crate so tools can use the same
//! HTTP client, retry logic, and string helpers without a binary dependency.

#[cfg(feature = "http")]
use std::sync::LazyLock;
#[cfg(feature = "http")]
use std::time::Duration;

#[cfg(feature = "http")]
use reqwest::{Client, RequestBuilder, Response};

#[cfg(feature = "http")]
pub const MAX_RETRIES: u32 = 30;
#[cfg(feature = "http")]
const RETRY_INTERVAL: Duration = Duration::from_secs(2);
#[cfg(feature = "http")]
const RETRY_BUDGET: Duration = Duration::from_secs(120);

#[cfg(feature = "http")]
fn tls_config() -> rustls::ClientConfig {
    let config = flashmind_llm::http::tls_config();
    // Without this feature reqwest cannot speak HTTP/2, so do not offer it.
    #[cfg(not(feature = "http2"))]
    let config = {
        let mut config = config;
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        config
    };
    config
}

#[cfg(feature = "http")]
static HTTP_CLIENT: LazyLock<Client> = LazyLock::new(|| {
    http_client_builder()
        .build()
        .expect("failed to build HTTP client")
});

/// Returns a clone of the shared HTTP client (cheap — just an Arc bump).
#[cfg(feature = "http")]
pub fn http_client() -> Client {
    HTTP_CLIENT.clone()
}

/// Create a pre-configured reqwest client builder with rustls TLS.
#[cfg(feature = "http")]
pub fn http_client_builder() -> reqwest::ClientBuilder {
    Client::builder()
        .use_preconfigured_tls(tls_config())
        .user_agent("Flash/1.0 (Flashmind Labs)")
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(60))
}

/// Send an HTTP request with automatic retry on transient failures.
///
/// Retries on:
/// - **Connection errors** (DNS failures, refused connections, etc.)
/// - **Timeouts** (connection timeout, request timeout)
/// - **429 Rate Limit** responses
/// - **5xx Server Errors**
///
/// Uses a fixed 2s retry interval or respects the `Retry-After` header if provided.
/// Gives up after 120 seconds total elapsed time or after MAX_RETRIES attempts.
#[cfg(feature = "http")]
pub async fn send_with_retry(
    build_request: impl Fn() -> RequestBuilder,
) -> Result<Response, reqwest::Error> {
    send_retrying(build_request, true).await
}

/// Send a request that must not run twice, such as one that sends an email.
///
/// Retries only when the server cannot have acted on it: when the connection
/// failed, or on a 429, after the `Retry-After` the server asks for. Every
/// other response or error comes back at once, and so does a 429 whose wait
/// would go over the 120 second budget.
#[cfg(feature = "http")]
pub async fn send_action_with_retry(
    build_request: impl Fn() -> RequestBuilder,
) -> Result<Response, reqwest::Error> {
    send_retrying(build_request, false).await
}

/// `may_run_twice` also retries when the server may have acted on the request.
#[cfg(feature = "http")]
async fn send_retrying(
    build_request: impl Fn() -> RequestBuilder,
    may_run_twice: bool,
) -> Result<Response, reqwest::Error> {
    let start = std::time::Instant::now();
    let mut attempt = 0;

    loop {
        attempt += 1;
        let result = build_request().send().await;

        let wait = match &result {
            Err(e) if e.is_connect() || (may_run_twice && e.is_timeout()) => RETRY_INTERVAL,
            Ok(response)
                if response.status().as_u16() == 429
                    || (may_run_twice && response.status().is_server_error()) =>
            {
                response
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse().ok())
                    .map_or(RETRY_INTERVAL, Duration::from_secs)
            }
            _ => return result,
        };
        let mut spent = start.elapsed();
        if !may_run_twice {
            spent = spent.saturating_add(wait);
        }
        if attempt > MAX_RETRIES || spent > RETRY_BUDGET {
            return result;
        }

        let status = result.as_ref().ok().map(|r| r.status().as_u16());
        let error = result.as_ref().err();
        tracing::warn!(attempt, ?wait, status, ?error, "Request failed, retrying");
        tokio::time::sleep(wait).await;
    }
}

/// Truncate a string to at most `max` bytes, landing on a valid UTF-8 char boundary.
pub fn truncate_utf8(s: &str, max: usize) -> &str {
    &s[..s.floor_char_boundary(max)]
}

/// Strip ANSI escape codes from a string.
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();

    while let Some(c) = chars.next() {
        if c != '\x1b' {
            out.push(c);
            continue;
        }

        match chars.next() {
            Some('[') => {
                for ch in chars.by_ref() {
                    if ch.is_ascii_alphabetic() || ch == '~' || ch == '@' {
                        break;
                    }
                }
            }
            Some(']') => {
                for ch in chars.by_ref() {
                    if ch == '\x07' {
                        break;
                    }
                    if ch == '\x1b' {
                        chars.next();
                        break;
                    }
                }
            }
            Some(ch) if ch.is_ascii_alphabetic() => {}
            _ => {}
        }
    }

    out
}

/// Reject arguments outside a tool's advertised top-level properties.
pub(crate) fn validate_tool_args(
    args: &serde_json::Value,
    schema: &serde_json::Value,
) -> anyhow::Result<()> {
    let object = args
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("tool arguments must be an object"))?;
    let properties = schema
        .get("properties")
        .and_then(serde_json::Value::as_object);
    for key in object.keys() {
        anyhow::ensure!(
            properties.is_some_and(|properties| properties.contains_key(key)),
            "unknown argument `{key}`"
        );
    }
    Ok(())
}

#[cfg(test)]
mod argument_tests {
    use super::validate_tool_args;
    use serde_json::json;

    #[test]
    fn rejects_unknown_arguments_without_exposing_values() {
        let schema = json!({"properties": {"query": {"type": "string"}}});
        assert!(validate_tool_args(&json!({"query": "example"}), &schema).is_ok());
        let error = validate_tool_args(&json!({"typo": "private value"}), &schema).unwrap_err();
        assert_eq!(error.to_string(), "unknown argument `typo`");
        assert!(validate_tool_args(&json!([]), &schema).is_err());
    }
}

#[cfg(all(test, feature = "http"))]
mod retry_tests {
    use super::*;
    use crate::three_d::test_server::answer;
    use tokio::net::TcpListener;

    /// Sends one request with `send_with_retry` to a server that gives
    /// `replies`. Returns the last status and the number of requests.
    async fn send(replies: &[&str]) -> (u16, usize) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let client = http_client_builder()
            .timeout(Duration::from_millis(500))
            .build()
            .unwrap();
        let requests = std::cell::Cell::new(0);
        let server = async {
            for status in replies {
                if *status == "no reply" {
                    let _unanswered = listener.accept().await.unwrap();
                    tokio::time::sleep(Duration::from_millis(700)).await;
                } else {
                    answer(&listener, status, "{}").await;
                }
                requests.set(requests.get() + 1);
            }
            std::future::pending::<()>().await
        };
        tokio::select! {
            response = send_with_retry(|| client.get(&url)) => {
                (response.unwrap().status().as_u16(), requests.get())
            }
            () = server => unreachable!("the server never stops"),
        }
    }

    #[tokio::test]
    async fn requests_are_sent_again_after_failures_that_can_pass() {
        let replies = [
            "429 Too Many Requests\r\nRetry-After: 0",
            "503 Service Unavailable\r\nRetry-After: 0",
            "no reply",
            "200 OK",
        ];
        assert_eq!(send(&replies).await, (200, 4));
        assert_eq!(send(&["404 Not Found", "200 OK"]).await, (404, 1));
    }

    #[tokio::test]
    async fn retries_have_a_limit() {
        let replies = ["503 Service Unavailable\r\nRetry-After: 0"; MAX_RETRIES as usize + 2];
        assert_eq!(send(&replies).await, (503, MAX_RETRIES as usize + 1));
    }
}
