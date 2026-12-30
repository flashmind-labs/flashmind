use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use chrono::Utc;
use clap::ValueEnum;
use flashmind_llm::{OpenAiCompatProfile, OpenAiProvider};
use flashmind_types::{
    CompletionRequest, CompletionStream, ImageEditRequest, ImageGenRequest, LlmProvider, Model,
    ModelCapabilities, ModelInfo, Provider, TtsRequest, VideoGenRequest, Voice,
};
use futures_util::{TryStreamExt, stream};
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize, Serializer};
use sha2::{Digest, Sha256};
use tokio::time::{Instant, sleep, timeout_at};
use url::Url;
use uuid::Uuid;

pub(super) const NAME: &str = "minimax-token-plan";
pub(crate) const CREDENTIALS_FILE: &str = "minimax-token-plan.json";
const LOGIN: &str = "flsh login minimax-token-plan";
const CLIENT_ID_ENV: &str = "MINIMAX_OAUTH_CLIENT_ID";
const REFRESH_BUFFER_MS: i64 = 5 * 60 * 1000;

#[derive(Clone, Copy, Deserialize, PartialEq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Region {
    Global,
    Cn,
}

impl Region {
    fn account_url(self) -> &'static str {
        match self {
            Self::Global => "https://account.minimax.io",
            Self::Cn => "https://account.minimaxi.com",
        }
    }

    fn api_url(self) -> &'static str {
        match self {
            Self::Global => "https://api.minimax.io/v1",
            Self::Cn => "https://api.minimax.cn/v1",
        }
    }
}

#[derive(Deserialize, Serialize)]
struct Credentials {
    region: Region,
    client_id: String,
    #[serde(serialize_with = "serialize_secret")]
    access_token: SecretString,
    #[serde(serialize_with = "serialize_secret")]
    refresh_token: SecretString,
    expires_at_ms: i64,
}

fn serialize_secret<S: Serializer>(
    secret: &SecretString,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(secret.expose_secret())
}

#[derive(Deserialize)]
struct DeviceCode {
    user_code: String,
    verification_uri: Url,
    expired_in: i64,
    interval: Option<u64>,
    state: String,
}

#[derive(Deserialize)]
struct Token {
    status: String,
    access_token: Option<SecretString>,
    refresh_token: Option<SecretString>,
    expired_in: Option<i64>,
}

impl Token {
    fn credentials(
        self,
        region: Region,
        client_id: String,
        previous_refresh: Option<SecretString>,
    ) -> Result<Credentials> {
        ensure!(
            self.status == "success",
            "MiniMax OAuth token exchange failed"
        );
        Ok(Credentials {
            region,
            client_id,
            access_token: self
                .access_token
                .filter(|token| !token.expose_secret().is_empty())
                .context("MiniMax OAuth did not return an access token")?,
            refresh_token: self
                .refresh_token
                .filter(|token| !token.expose_secret().is_empty())
                .or(previous_refresh)
                .context("MiniMax OAuth did not return a refresh token")?,
            expires_at_ms: self
                .expired_in
                .filter(|expiry| *expiry > Utc::now().timestamp_millis())
                .context("MiniMax OAuth returned an invalid token expiry")?,
        })
    }
}

#[derive(Clone)]
struct OAuth {
    client: Client,
    account_url: String,
}

impl OAuth {
    fn new(account_url: String) -> Result<Self> {
        Ok(Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(15))
                .redirect(reqwest::redirect::Policy::none())
                .build()?,
            account_url,
        })
    }

    async fn post<T: serde::de::DeserializeOwned>(
        &self,
        endpoint: &str,
        pairs: &[(&str, &str)],
    ) -> Result<T> {
        let form: String = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(pairs.iter().copied())
            .finish();
        let response = self
            .client
            .post(format!("{}/oauth2/{endpoint}", self.account_url))
            .header(
                reqwest::header::CONTENT_TYPE,
                "application/x-www-form-urlencoded",
            )
            .body(form)
            .send()
            .await
            .context("MiniMax OAuth request failed")?;
        ensure!(
            response.status().is_success(),
            "MiniMax OAuth returned HTTP {}",
            response.status()
        );
        response
            .json()
            .await
            .context("Invalid MiniMax OAuth response")
    }

    async fn authorize(
        &self,
        region: Region,
        client_id: String,
        show_code: impl FnOnce(&Url, &str),
    ) -> Result<Credentials> {
        let verifier = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        let state = Uuid::new_v4().to_string();
        let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
        let code: DeviceCode = self
            .post(
                "device/code",
                &[
                    ("client_id", &client_id),
                    ("scope", "openid profile coding_plan"),
                    ("code_challenge", &challenge),
                    ("code_challenge_method", "S256"),
                    ("state", &state),
                ],
            )
            .await?;
        ensure!(code.state == state, "MiniMax OAuth state mismatch");
        ensure!(
            code.verification_uri.scheme() == "https"
                && code.verification_uri.username().is_empty()
                && code.verification_uri.password().is_none()
                && !code.user_code.is_empty(),
            "MiniMax OAuth returned invalid verification details"
        );
        let remaining_ms = code
            .expired_in
            .saturating_sub(Utc::now().timestamp_millis());
        ensure!(remaining_ms > 0, "MiniMax OAuth device code expired");
        let deadline = Instant::now() + Duration::from_millis(remaining_ms as u64);
        let interval =
            Duration::from_millis(code.interval.filter(|ms| *ms > 0).unwrap_or(3000).max(1000));
        show_code(&code.verification_uri, &code.user_code);
        timeout_at(deadline, async {
            loop {
                sleep(interval).await;
                let token: Token = self
                    .post(
                        "token",
                        &[
                            ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                            ("client_id", &client_id),
                            ("user_code", &code.user_code),
                            ("code_verifier", &verifier),
                        ],
                    )
                    .await?;
                if token.status != "pending" {
                    return token.credentials(region, client_id, None);
                }
            }
        })
        .await
        .context("MiniMax OAuth device code expired")?
    }

    async fn refresh(&self, credentials: Credentials) -> Result<Credentials> {
        let token: Token = self
            .post(
                "token",
                &[
                    ("grant_type", "refresh_token"),
                    ("client_id", &credentials.client_id),
                    ("refresh_token", credentials.refresh_token.expose_secret()),
                ],
            )
            .await?;
        token.credentials(
            credentials.region,
            credentials.client_id,
            Some(credentials.refresh_token),
        )
    }
}

fn credentials_path() -> Result<PathBuf> {
    Ok(crate::paths::config_dir()?.join(CREDENTIALS_FILE))
}

fn read_credentials(path: &Path) -> Result<Option<Credentials>> {
    match std::fs::read(path) {
        Ok(contents) => Ok(Some(serde_json::from_slice(&contents).with_context(
            || format!("Invalid MiniMax OAuth credentials. Run {LOGIN}"),
        )?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn save_credentials(path: &Path, credentials: &Credentials) -> Result<()> {
    let dir = path.parent().context("Invalid MiniMax credentials path")?;
    std::fs::create_dir_all(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(&serde_json::to_vec(credentials)?)?;
    file.as_file().sync_all()?;
    file.persist(path).map_err(|error| error.error)?;
    Ok(())
}

fn lock_credentials(path: &Path) -> Result<std::fs::File> {
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path.with_extension("lock"))?;
    file.lock()?;
    Ok(file)
}

pub(crate) async fn login(region: Region) -> Result<()> {
    let client_id = std::env::var(CLIENT_ID_ENV)
        .ok()
        .filter(|id| !id.trim().is_empty())
        .with_context(|| {
            format!("Set {CLIENT_ID_ENV} to your registered MiniMax OAuth client ID")
        })?;
    let credentials = OAuth::new(region.account_url().into())?
        .authorize(region, client_id, |url, code| {
            eprintln!("Open {url} and enter code {code}.");
        })
        .await?;
    let path = credentials_path()?;
    tokio::task::spawn_blocking(move || {
        std::fs::create_dir_all(path.parent().context("Invalid MiniMax credentials path")?)?;
        let _lock = lock_credentials(&path)?;
        save_credentials(&path, &credentials)
    })
    .await??;
    eprintln!("Signed in to MiniMax Token Plan.");
    Ok(())
}

pub(super) struct PlanProvider {
    provider: OpenAiProvider,
    path: PathBuf,
    region: Region,
    oauth: OAuth,
}

pub(super) fn has_credentials() -> bool {
    credentials_path().is_ok_and(|path| path.is_file())
}

pub(super) fn oauth_provider(
    extra: &serde_json::Map<String, serde_json::Value>,
    endpoint: Option<&Url>,
) -> Result<Option<PlanProvider>> {
    let path = credentials_path()?;
    let Some(credentials) = read_credentials(&path)? else {
        return Ok(None);
    };
    let api_url = credentials.region.api_url();
    if let Some(endpoint) = endpoint
        && endpoint.as_str().trim_end_matches('/') != api_url
    {
        bail!("MiniMax OAuth requires its regional endpoint {api_url}");
    }
    let provider = OpenAiProvider::builder(api_url)
        .name(NAME)
        .provider(Provider::Custom(NAME.into()))
        .profile(OpenAiCompatProfile::MiniMax)
        .extra_args(extra.clone())
        .build()?;
    Ok(Some(PlanProvider {
        provider,
        path,
        region: credentials.region,
        oauth: OAuth::new(credentials.region.account_url().into())?,
    }))
}

impl PlanProvider {
    async fn access_token(path: PathBuf, region: Region, oauth: OAuth) -> Result<SecretString> {
        let runtime = tokio::runtime::Handle::current();
        tokio::task::spawn_blocking(move || {
            // Serialize refresh and persist any rotated token before another process can read it.
            let _lock = lock_credentials(&path)?;
            let credentials = read_credentials(&path)?.with_context(|| format!("Run {LOGIN}"))?;
            ensure!(
                credentials.region == region,
                "MiniMax region changed. Restart flsh"
            );
            if credentials.expires_at_ms > Utc::now().timestamp_millis() + REFRESH_BUFFER_MS {
                return Ok(credentials.access_token);
            }
            let credentials = runtime
                .block_on(oauth.refresh(credentials))
                .with_context(|| {
                    format!("Could not refresh MiniMax sign-in. Run {LOGIN} if it expired")
                })?;
            save_credentials(&path, &credentials)?;
            Ok(credentials.access_token)
        })
        .await?
    }

    async fn authenticated(&self) -> Result<OpenAiProvider> {
        let key = Self::access_token(self.path.clone(), self.region, self.oauth.clone()).await?;
        Ok(self.provider.with_request_api_key(key.expose_secret()))
    }

    fn request(
        &self,
        send: impl FnOnce(OpenAiProvider) -> CompletionStream + Send + 'static,
    ) -> CompletionStream {
        let (path, region, oauth) = (self.path.clone(), self.region, self.oauth.clone());
        let provider = self.provider.clone();
        Box::pin(
            stream::once(async move {
                let key = Self::access_token(path, region, oauth).await?;
                Ok::<_, anyhow::Error>(send(provider.with_request_api_key(key.expose_secret())))
            })
            .try_flatten(),
        )
    }
}

#[async_trait::async_trait]
impl LlmProvider for PlanProvider {
    fn name(&self) -> &str {
        NAME
    }

    fn provider(&self) -> Provider {
        self.provider.provider()
    }

    async fn context_window(&self, model: &Model) -> Option<u32> {
        self.authenticated().await.ok()?.context_window(model).await
    }

    async fn capabilities(&self, model: &Model) -> ModelCapabilities {
        match self.authenticated().await {
            Ok(provider) => provider.capabilities(model).await,
            Err(_) => ModelCapabilities::default(),
        }
    }

    async fn list_models(&self) -> Option<Vec<ModelInfo>> {
        self.authenticated().await.ok()?.list_models().await
    }

    async fn list_voices(&self, model: &str) -> Option<Vec<Voice>> {
        self.authenticated().await.ok()?.list_voices(model).await
    }

    fn complete(&self, request: CompletionRequest) -> CompletionStream {
        self.request(move |provider| provider.complete(request))
    }

    fn text_to_speech(&self, request: TtsRequest) -> CompletionStream {
        self.request(move |provider| provider.text_to_speech(request))
    }

    fn generate_image(&self, request: ImageGenRequest) -> CompletionStream {
        self.request(move |provider| provider.generate_image(request))
    }

    fn edit_image(&self, request: ImageEditRequest) -> CompletionStream {
        self.request(move |provider| provider.edit_image(request))
    }

    fn generate_video(&self, request: VideoGenRequest) -> CompletionStream {
        self.request(move |provider| provider.generate_video(request))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use flashmind_types::{Message, StreamEvent};
    use serde_json::json;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test]
    async fn minimax_device_login_then_refreshes_and_persists_rotated_credentials() {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let expiry = Utc::now().timestamp_millis() + 60_000;
        let server = tokio::spawn(async move {
            let mut challenge = String::new();
            for step in 0..5 {
                let (socket, _) = listener.accept().await.unwrap();
                let mut socket = BufReader::new(socket);
                let mut line = String::new();
                socket.read_line(&mut line).await.unwrap();
                let request = line.split_whitespace().nth(1).unwrap().to_owned();
                let mut length = 0;
                let mut bearer = String::new();
                loop {
                    line.clear();
                    socket.read_line(&mut line).await.unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.strip_prefix("content-length: ") {
                        length = value.trim().parse().unwrap();
                    }
                    if let Some(value) = line.strip_prefix("authorization: ") {
                        bearer = value.trim().to_owned();
                    }
                }
                let mut body = vec![0; length];
                socket.read_exact(&mut body).await.unwrap();
                let fields: HashMap<_, _> = url::form_urlencoded::parse(&body).collect();
                if step != 4 {
                    assert_eq!(fields["client_id"], "mock-client");
                }
                let (content_type, response) = match step {
                    0 => {
                        assert_eq!(request, "/oauth2/device/code");
                        assert_eq!(fields["scope"], "openid profile coding_plan");
                        assert_eq!(fields["code_challenge_method"], "S256");
                        challenge = fields["code_challenge"].to_string();
                        (
                            "application/json",
                            json!({
                                "state": fields["state"],
                                "user_code": "MOCK",
                                "verification_uri": "https://example.test/approve",
                                "interval": 1,
                                "expired_in": expiry,
                            })
                            .to_string(),
                        )
                    }
                    1 | 2 => {
                        assert_eq!(request, "/oauth2/token");
                        assert_eq!(
                            fields["grant_type"],
                            "urn:ietf:params:oauth:grant-type:device_code"
                        );
                        assert_eq!(fields["user_code"], "MOCK");
                        assert_eq!(
                            URL_SAFE_NO_PAD
                                .encode(Sha256::digest(fields["code_verifier"].as_bytes())),
                            challenge
                        );
                        let response = if step == 1 {
                            json!({"status": "pending"})
                        } else {
                            json!({
                                "status": "success",
                                "access_token": "mock-access",
                                "refresh_token": "mock-refresh",
                                "expired_in": expiry,
                            })
                        };
                        ("application/json", response.to_string())
                    }
                    3 => {
                        assert_eq!(request, "/oauth2/token");
                        assert_eq!(fields["grant_type"], "refresh_token");
                        assert_eq!(fields["refresh_token"], "mock-refresh");
                        (
                            "application/json",
                            json!({
                                "status": "success",
                                "access_token": "mock-new-access",
                                "refresh_token": "mock-new-refresh",
                                "expired_in": expiry + 600_000,
                            })
                            .to_string(),
                        )
                    }
                    _ => {
                        assert_eq!(request, "/v1/chat/completions");
                        assert_eq!(bearer, "Bearer mock-new-access");
                        ("text/event-stream", "data: {\"choices\":[{\"delta\":{\"content\":\"pong\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".into())
                    }
                };
                socket.write_all(format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",
                    response.len()
                ).as_bytes()).await.unwrap();
            }
        });

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(CREDENTIALS_FILE);
        let oauth = OAuth::new(base.clone()).unwrap();
        let credentials = oauth
            .authorize(Region::Cn, "mock-client".into(), |url, code| {
                assert_eq!(url.as_str(), "https://example.test/approve");
                assert_eq!(code, "MOCK");
            })
            .await
            .unwrap();
        save_credentials(&path, &credentials).unwrap();
        let provider = PlanProvider {
            provider: OpenAiProvider::builder(format!("{base}/v1"))
                .profile(OpenAiCompatProfile::MiniMax)
                .build()
                .unwrap(),
            path: path.clone(),
            region: Region::Cn,
            oauth,
        };
        let request = CompletionRequest::new(
            "minimax-token-plan:MiniMax-M4".parse().unwrap(),
            vec![Message::user("ping")],
        );
        let events: Vec<_> = provider.complete(request).try_collect().await.unwrap();
        assert!(
            events
                .iter()
                .any(|event| matches!(event, StreamEvent::ContentDelta(text) if text == "pong"))
        );
        server.await.unwrap();

        let saved = read_credentials(&path).unwrap().unwrap();
        assert_eq!(saved.refresh_token.expose_secret(), "mock-new-refresh");
        assert_eq!(saved.expires_at_ms, expiry + 600_000);
    }
}
