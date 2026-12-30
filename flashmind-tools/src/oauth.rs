//! Shared OAuth2 token persistence utilities.
//!
//! Provides [`CachedToken`] and file-based load/save used by both Google and
//! Microsoft auth implementations.

use std::path::Path;

use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tracing::debug;

#[cfg(any(
    feature = "gmail",
    feature = "google-calendar",
    feature = "google-contacts",
    feature = "outlook",
    feature = "caldav",
    feature = "github"
))]
pub(crate) mod client_token;

/// Arguments and interrupt shared by the authorization code auth tools.
#[cfg(any(
    feature = "gmail",
    feature = "google-calendar",
    feature = "google-contacts",
    feature = "outlook",
    feature = "caldav",
    feature = "github",
    feature = "slack"
))]
pub(crate) mod code_flow {
    use flashmind_types::tool::InterruptPayload;
    use serde::Deserialize;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    pub(crate) struct AuthArgs {
        pub(crate) code: Option<String>,
    }

    impl AuthArgs {
        pub(crate) fn parameters() -> serde_json::Value {
            serde_json::json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Authorization code from the OAuth redirect (omit to get the auth URL)"
                    }
                }
            })
        }
    }

    #[derive(Debug)]
    pub(crate) struct OAuthInterrupt {
        pub(crate) message: String,
    }

    impl InterruptPayload for OAuthInterrupt {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn display_output(&self) -> String {
            self.message.clone()
        }
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn auth_args_reject_unknown_parameters() {
            crate::tests::assert_rejects_unknown::<super::AuthArgs>(serde_json::json!({}));
        }
    }
}

// ---------------------------------------------------------------------------
// CachedToken
// ---------------------------------------------------------------------------

/// An OAuth2 access token persisted to disk for reuse across runs.
///
/// Shared by both Google and Microsoft auth flows.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedToken {
    /// The bearer token sent in `Authorization` headers.
    pub access_token: String,
    /// Long-lived token used to obtain a new access token after expiry.
    /// `None` for service account credentials (which mint fresh JWTs).
    pub refresh_token: Option<String>,
    /// Unix timestamp (seconds) when `access_token` expires.
    pub expires_at: i64,
}

impl CachedToken {
    /// Returns `true` if the token expires within the next 60 seconds.
    pub fn is_expired(&self) -> bool {
        Utc::now().timestamp() >= self.expires_at - 60
    }
}

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

/// Load a cached OAuth token from disk, returning `None` if the file does not exist.
pub fn load_token(path: &Path) -> Result<Option<CachedToken>> {
    if !path.exists() {
        return Ok(None);
    }
    let data = std::fs::read_to_string(path).context("reading cached token")?;
    let token: CachedToken = serde_json::from_str(&data).context("parsing cached token")?;
    Ok(Some(token))
}

/// Check whether a usable cached token exists at `path`: one that has not
/// expired, or that has a refresh token to renew it on first use.
pub fn has_valid_cached_token(path: &Path) -> bool {
    load_token(path)
        .ok()
        .flatten()
        .is_some_and(|t| !t.is_expired() || t.refresh_token.is_some())
}

/// Persist an OAuth token to disk, creating parent directories as needed.
pub fn save_token(path: &Path, token: &CachedToken) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).context("creating token directory")?;
    }
    let data = serde_json::to_string_pretty(token)?;
    std::fs::write(path, data).context("writing cached token")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
            .context("restricting token file permissions")?;
    }
    debug!("persisted token to {}", path.display());
    Ok(())
}

/// Deserialized OAuth2 token response from any provider.
///
/// Used by both Google and Microsoft auth flows to parse the JSON body
/// returned by the token endpoint.
#[derive(Debug, Deserialize)]
pub struct TokenResponse {
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub expires_in: Option<i64>,
}

impl From<TokenResponse> for CachedToken {
    fn from(resp: TokenResponse) -> Self {
        Self {
            access_token: resp.access_token,
            refresh_token: resp.refresh_token,
            expires_at: Utc::now().timestamp() + resp.expires_in.unwrap_or(3600),
        }
    }
}

/// Helpers for the tests of the OAuth integrations.
#[cfg(all(test, feature = "http"))]
#[allow(dead_code, reason = "each integration uses some of them")]
pub(crate) mod test_support {
    use super::*;
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::{TcpListener, TcpStream};

    /// Saves a token named "old" that expires in `lifetime_secs`.
    pub(crate) fn save_test_token(path: &Path, refresh_token: Option<&str>, lifetime_secs: i64) {
        let token = CachedToken {
            access_token: "old".into(),
            refresh_token: refresh_token.map(str::to_owned),
            expires_at: Utc::now().timestamp() + lifetime_secs,
        };
        save_token(path, &token).unwrap();
    }

    /// The query parameters of the authorization URL the auth tool `name` gives.
    pub(crate) async fn auth_url_of(
        tools: &flashmind_types::tool::ToolRegistry,
        name: &str,
    ) -> std::collections::HashMap<String, String> {
        let tool = tools.get(name).unwrap().as_ref();
        let result = crate::tests::execute_tool(tool, "call", serde_json::json!({}))
            .await
            .unwrap();
        let output = result.output();
        let url = output
            .split_whitespace()
            .find(|word| word.starts_with("https://"))
            .unwrap();
        let url = url::Url::parse(url).unwrap();
        url.query_pairs().into_owned().collect()
    }

    thread_local! {
        static TOKEN_URL: RefCell<Option<String>> = const { RefCell::new(None) };
    }

    /// The endpoint to use in place of one with a fixed URL, set by
    /// [`MockService::replace_token_url`].
    pub(crate) fn token_url() -> Option<String> {
        TOKEN_URL.with_borrow(Clone::clone)
    }

    /// A local service: `/token` gives the replies of `token_replies`, every
    /// other path accepts only the bearer token `accepted`.
    pub(crate) struct MockService {
        pub(crate) url: String,
        state: Arc<Mutex<MockState>>,
    }

    struct MockState {
        accepted: &'static str,
        token_replies: VecDeque<(&'static str, &'static str)>,
        requests: Vec<Request>,
    }

    #[derive(Clone, Debug)]
    pub(crate) struct Request {
        /// Request line and headers.
        pub(crate) head: String,
        pub(crate) body: String,
    }

    /// A token reply that names no refresh token and no lifetime.
    pub(crate) const NEW_TOKEN: (&str, &str) = ("200 OK", r#"{"access_token":"new"}"#);

    impl MockService {
        pub(crate) async fn start(
            accepted: &'static str,
            token_replies: impl IntoIterator<Item = (&'static str, &'static str)>,
        ) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let state = Arc::new(Mutex::new(MockState {
                accepted,
                token_replies: token_replies.into_iter().collect(),
                requests: Vec::new(),
            }));
            let service = Self {
                url,
                state: state.clone(),
            };
            tokio::spawn(async move {
                loop {
                    let (socket, _) = listener.accept().await.unwrap();
                    let mut socket = BufReader::new(socket);
                    // Other tests probe free ports, so skip what is no request.
                    let Ok(request) = read_request(&mut socket).await else {
                        continue;
                    };
                    let (status, body) = state.lock().unwrap().reply(request);
                    let reply = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.get_mut().write_all(reply.as_bytes()).await;
                }
            });
            service
        }

        pub(crate) fn token_url(&self) -> String {
            format!("{}/token", self.url)
        }

        /// Makes the clients of this test ask here for tokens.
        pub(crate) fn replace_token_url(&self) {
            TOKEN_URL.set(Some(self.token_url()));
        }

        /// The requests since the last call.
        pub(crate) fn take_requests(&self) -> Vec<Request> {
            std::mem::take(&mut self.state.lock().unwrap().requests)
        }

        fn accept(&self, token: &'static str) {
            self.state.lock().unwrap().accepted = token;
        }
    }

    impl MockState {
        fn reply(&mut self, request: Request) -> (&'static str, &'static str) {
            let head = request.head.to_ascii_lowercase();
            let reply = if head.starts_with("post /token ") {
                self.token_replies
                    .pop_front()
                    .expect("no token request is left")
            } else if head.contains(&format!("authorization: bearer {}\r\n", self.accepted)) {
                ("200 OK", "{}")
            } else {
                ("401 Unauthorized", "refused")
            };
            self.requests.push(request);
            reply
        }
    }

    async fn read_request(socket: &mut BufReader<TcpStream>) -> std::io::Result<Request> {
        let mut head = String::new();
        while !head.ends_with("\r\n\r\n") {
            if socket.read_line(&mut head).await? == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
        }
        let length = head
            .to_ascii_lowercase()
            .lines()
            .find_map(|line| line.strip_prefix("content-length:")?.trim().parse().ok())
            .unwrap_or(0);
        let mut body = vec![0; length];
        socket.read_exact(&mut body).await?;
        Ok(Request {
            head,
            body: String::from_utf8_lossy(&body).into_owned(),
        })
    }

    /// Checks what a client does with its saved token. `connect` gives a
    /// client of the service that uses the token at the path, as a function
    /// that sends "payload" once. `refresh_body` is the form it must post.
    pub(crate) async fn check_saved_token<C: AsyncFn() -> Result<()>>(
        connect: impl Fn(&Path, &MockService) -> C,
        refresh_body: &str,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("token.json");
        let sent = |service: &MockService| -> Vec<String> {
            let requests = service.take_requests();
            let summaries = requests.into_iter().map(|request| {
                let head = request.head.to_ascii_lowercase();
                if head.starts_with("post /token ") {
                    return request.body;
                }
                assert!(request.body.contains("payload"), "{request:?}");
                let (_, token) = head.split_once("authorization: ").unwrap();
                token.lines().next().unwrap().to_string()
            });
            summaries.collect()
        };

        // A token that has not expired is only sent.
        save_test_token(&path, Some("refresh"), 3600);
        let service = MockService::start("old", []).await;
        connect(&path, &service)().await.unwrap();
        assert_eq!(sent(&service), ["bearer old"]);

        // An expired one is renewed once for all callers, and saved.
        save_test_token(&path, Some("refresh"), 0);
        let service = MockService::start("new", [NEW_TOKEN]).await;
        let call = connect(&path, &service);
        let (first, second) = tokio::join!(call(), call());
        first.unwrap();
        second.unwrap();
        assert_eq!(sent(&service), [refresh_body, "bearer new", "bearer new"]);
        let saved = std::fs::read_to_string(&path).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&saved).unwrap();
        assert_eq!(saved.as_object().unwrap().len(), 3);
        assert_eq!(saved["access_token"], "new");
        assert_eq!(saved["refresh_token"], "refresh");
        assert!(saved["expires_at"].as_i64().unwrap() > Utc::now().timestamp() + 3000);

        // One that cannot be renewed asks for a new sign-in.
        save_test_token(&path, None, 0);
        let error = connect(&path, &service)().await.unwrap_err().to_string();
        assert!(error.contains("no refresh token available"), "{error}");
        std::fs::remove_file(&path).unwrap();
        let error = connect(&path, &service)().await.unwrap_err().to_string();
        assert!(
            error.contains("Run the authorization flow first"),
            "{error}"
        );
        assert!(sent(&service).is_empty());
    }

    /// Checks that a client goes on after the service refused its token.
    /// `connect` is as in [`check_saved_token`].
    pub(crate) async fn check_refused_token<C: AsyncFn() -> Result<()>>(
        connect: impl Fn(&Path, &MockService) -> C,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("token.json");

        // The token is renewed once for all callers, and saved.
        save_test_token(&path, Some("refresh"), 3600);
        let service = MockService::start("new", [NEW_TOKEN]).await;
        let call = connect(&path, &service);
        let (first, second) = tokio::join!(call(), call());
        first.unwrap();
        second.unwrap();
        let saved = load_token(&path).unwrap().unwrap();
        assert_eq!(saved.access_token, "new");
        assert_eq!(saved.refresh_token.as_deref(), Some("refresh"));

        // A renewal that fails is tried again by the next call.
        save_test_token(&path, Some("refresh"), 3600);
        let service = MockService::start("new", [("400 Bad Request", "{}"), NEW_TOKEN]).await;
        let call = connect(&path, &service);
        let error = call().await.unwrap_err().to_string();
        assert!(error.contains("sign in again with the"), "{error}");
        assert_eq!(load_token(&path).unwrap().unwrap().access_token, "old");
        call().await.unwrap();

        // Without a refresh token, the client uses its token again.
        save_test_token(&path, None, 3600);
        let service = MockService::start("new", []).await;
        let call = connect(&path, &service);
        let error = call().await.unwrap_err().to_string();
        assert!(error.contains("no refresh token available"), "{error}");
        service.accept("old");
        call().await.unwrap();
    }

    /// Checks that `exchange` posts the form `body` and returns the token, or
    /// says `failure` when the service refuses the code.
    pub(crate) async fn check_code_exchange(
        service: &MockService,
        exchange: impl AsyncFn() -> Result<CachedToken>,
        body: &str,
        failure: &str,
    ) {
        assert_eq!(exchange().await.unwrap().access_token, "new");
        assert_eq!(service.take_requests()[0].body, body);
        assert_eq!(exchange().await.unwrap_err().to_string(), failure);
    }

    /// Replies for [`check_code_exchange`].
    pub(crate) const EXCHANGE_REPLIES: [(&str, &str); 2] = [NEW_TOKEN, ("400 Bad Request", "{}")];

    /// Completes the sign-in of the auth tool `name`. Returns the names of all
    /// tools after it, and those a new start then registers.
    pub(crate) async fn names_after_sign_in(
        builder: impl Fn() -> crate::ToolBuilder,
        name: &str,
    ) -> (Vec<String>, Vec<String>) {
        let sorted_names = |tools: &flashmind_types::tool::ToolRegistry| {
            let mut names: Vec<String> = tools.list().iter().map(ToString::to_string).collect();
            names.sort();
            names
        };
        let (mut tools, sync) = builder().build_with_sync().await;
        assert_eq!(sorted_names(&tools), [name]);
        let auth_tool = tools.get(name).unwrap().clone();
        for args in [serde_json::json!({}), serde_json::json!({"code": "code"})] {
            crate::tests::execute_tool(auth_tool.as_ref(), "call", args)
                .await
                .unwrap();
        }
        sync.sync(&mut tools).await;
        (sorted_names(&tools), sorted_names(&builder().build()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_expiry() {
        let fresh = CachedToken {
            access_token: "tok".into(),
            refresh_token: None,
            expires_at: Utc::now().timestamp() + 3600,
        };
        assert!(!fresh.is_expired());

        let stale = CachedToken {
            access_token: "tok".into(),
            refresh_token: None,
            expires_at: Utc::now().timestamp() - 10,
        };
        assert!(stale.is_expired());
    }
}
