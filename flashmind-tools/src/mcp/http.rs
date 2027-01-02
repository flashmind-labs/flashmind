//! HTTP clients for MCP servers and their sign-in.
//!
//! Every request names a client in `User-Agent`: some CDNs answer 403 without one.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use futures_util::StreamExt;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use rmcp::transport::OAuthAddressPolicy;
use rmcp::transport::auth::{
    OAuthHttpClient, OAuthHttpClientError, OAuthHttpClientFuture, OAuthHttpRedirectPolicy,
    OAuthHttpRequest, OAuthState,
};
use url::Url;

const USER_AGENT: &str = concat!("flashmind/", env!("CARGO_PKG_VERSION"));
const OAUTH_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_OAUTH_BODY_BYTES: usize = 1024 * 1024;
const MAX_OAUTH_REDIRECTS: usize = 10;
const PROXY_ENV_VARS: [&str; 6] = [
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
];

/// The builder for every client that talks to an MCP server.
pub(super) fn client_builder() -> reqwest::ClientBuilder {
    reqwest::Client::builder().user_agent(USER_AGENT)
}

/// The sign-in state of the server at `url`.
pub(super) async fn oauth_state(url: &str) -> Result<OAuthState> {
    let base = Url::parse(url).context("invalid MCP server URL")?;
    let client = OAuthClient::new(&base)?;

    Ok(OAuthState::new_with_oauth_http_client(url, Arc::new(client)).await?)
}

/// rmcp's own client cannot set headers, and `OAuthState::new` with a caller's client drops
/// both the address checks and, for token requests, the client itself.
struct OAuthClient {
    follow_redirects: reqwest::Client,
    stop_redirects: reqwest::Client,
    policy: OAuthAddressPolicy,
}

impl OAuthClient {
    fn new(base: &Url) -> Result<Self> {
        let policy = OAuthAddressPolicy::new(base);
        // A proxied request resolves only the proxy's name, which may be private.
        let proxy_hosts: Arc<[String]> = PROXY_ENV_VARS
            .iter()
            .filter_map(|name| std::env::var(name).ok())
            .filter_map(|proxy| {
                let proxy = match proxy.contains("://") {
                    true => proxy,
                    false => format!("http://{proxy}"),
                };
                Url::parse(&proxy).ok()?.host_str().map(normalize_host)
            })
            .collect();
        let build = |redirect| {
            client_builder()
                .timeout(OAUTH_TIMEOUT)
                .redirect(redirect)
                .dns_resolver(Arc::new(AllowedAddresses {
                    policy,
                    proxy_hosts: proxy_hosts.clone(),
                }))
                .build()
                .context("failed to build HTTP client")
        };
        let follow = reqwest::redirect::Policy::custom(move |attempt| {
            if !policy.allows_url(attempt.url()) {
                attempt.error("redirect to an address that is not allowed")
            } else if attempt.previous().len() > MAX_OAUTH_REDIRECTS {
                attempt.error("too many redirects")
            } else {
                attempt.follow()
            }
        });

        Ok(Self {
            follow_redirects: build(follow)?,
            stop_redirects: build(reqwest::redirect::Policy::none())?,
            policy,
        })
    }

    async fn send(
        &self,
        request: OAuthHttpRequest,
    ) -> Result<http::Response<Vec<u8>>, OAuthHttpClientError> {
        let client = match request.redirect_policy {
            OAuthHttpRedirectPolicy::Follow => &self.follow_redirects,
            _ => &self.stop_redirects,
        };
        let request = reqwest::Request::try_from(request.request)?;

        if !self.policy.allows_url(request.url()) {
            return Err("request to an address that is not allowed".into());
        }

        let response = client.execute(request).await?;
        let mut answer = http::Response::builder()
            .status(response.status())
            .version(response.version());

        for (name, value) in response.headers() {
            answer = answer.header(name, value);
        }

        let mut body = Vec::new();
        let mut chunks = response.bytes_stream();

        while let Some(chunk) = chunks.next().await {
            let chunk = chunk?;

            if chunk.len() > MAX_OAUTH_BODY_BYTES - body.len() {
                return Err("OAuth response is too large".into());
            }

            body.extend_from_slice(&chunk);
        }

        Ok(answer.body(body)?)
    }
}

impl OAuthHttpClient for OAuthClient {
    fn execute(&self, request: OAuthHttpRequest) -> OAuthHttpClientFuture<'_> {
        Box::pin(self.send(request))
    }
}

/// Resolves a name to the addresses the sign-in of one server may reach.
struct AllowedAddresses {
    policy: OAuthAddressPolicy,
    proxy_hosts: Arc<[String]>,
}

impl Resolve for AllowedAddresses {
    fn resolve(&self, name: Name) -> Resolving {
        let policy = self.policy;
        let proxy = self.proxy_hosts.contains(&normalize_host(name.as_str()));

        Box::pin(async move {
            let allowed: Vec<SocketAddr> = tokio::net::lookup_host((name.as_str(), 0))
                .await?
                .filter(|address| proxy || policy.allows_resolved_ip(address.ip()))
                .collect();

            if allowed.is_empty() {
                return Err("no address of the host is allowed for this sign-in".into());
            }

            Ok(Box::new(allowed.into_iter()) as Addrs)
        })
    }
}

fn normalize_host(host: &str) -> String {
    host.trim_end_matches('.').to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_public_server_cannot_send_the_sign_in_to_this_machine() {
        let client = OAuthClient::new(&Url::parse("https://mcp.example.com/mcp").unwrap()).unwrap();

        let literal = Url::parse("http://127.0.0.1:9/token").unwrap();
        assert!(!client.policy.allows_url(&literal));

        let named = client.stop_redirects.get("http://localhost:9/token").send();
        let refused = named.await.unwrap_err();
        assert!(format!("{refused:?}").contains("no address of the host is allowed"));
    }
}
