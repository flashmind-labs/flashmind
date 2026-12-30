//! SSH remote execution tools with persistent session support.
//!
//! Provides tools for executing commands, uploading, and downloading files on
//! remote hosts via SSH using the [`russh`] crate.  Connections are configured
//! through named [`SshProfile`]s stored in an [`SshConfig`].
//!
//! Sessions can be opened with [`SshOpenTool`](tools::SshOpenTool) and reused
//! across multiple commands via an opaque session ID, avoiding repeated
//! handshakes and preserving shell state (cwd, env vars).  The
//! [`SshSessionManager`] holds live sessions and can be cloned by the consumer
//! for custom cleanup.

mod readonly;
pub mod tools;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context, bail};
use russh::client::AuthResult;
use russh::keys::agent::AgentIdentity;
use russh::keys::agent::client::AgentClient;
use russh::keys::{PrivateKeyWithHashAlg, PublicKeyOrCertificate, load_secret_key};

use crate::bash::lock;

// ---------------------------------------------------------------------------
// Auth / Profile / Config
// ---------------------------------------------------------------------------

/// Authentication method for SSH connections.
#[derive(Clone)]
pub enum SshAuth {
    /// Authenticate with a private key file.
    Key {
        /// Path to the private key.
        path: PathBuf,
        /// Optional passphrase protecting the key.
        passphrase: Option<String>,
    },
    /// Authenticate with a password.
    Password {
        /// The password.
        password: String,
    },
    /// Use the system SSH agent (reads `SSH_AUTH_SOCK`).
    Agent,
}

/// A named SSH connection profile.
#[derive(Clone)]
pub struct SshProfile {
    /// Human-readable profile name used to select the target host.
    pub name: String,
    /// Hostname or IP address.
    pub host: String,
    /// TCP port (usually 22).
    pub port: u16,
    /// Remote username.
    pub user: String,
    /// Authentication method.
    pub auth: SshAuth,
}

/// Configuration for SSH tools.
pub struct SshConfig {
    /// Available connection profiles.
    pub profiles: Vec<SshProfile>,
}

// ---------------------------------------------------------------------------
// Session manager
// ---------------------------------------------------------------------------

/// Shared store for persistent SSH sessions.
///
/// Clone the `SshSessionManager` to inspect or reap sessions from outside the
/// tool layer.  When the last `SshSessionManager` is dropped, all connections
/// are closed.
#[derive(Clone, Default)]
pub struct SshSessionManager {
    sessions: Arc<Mutex<HashMap<String, SshSession>>>,
}

struct SshSession {
    handle: Arc<russh::client::Handle<SshHandler>>,
    profile: Option<String>,
}

impl SshSessionManager {
    /// Create an empty session manager.
    pub fn new() -> Self {
        Self::default()
    }

    /// Store a handle under `id`.
    pub fn insert(&self, id: String, handle: russh::client::Handle<SshHandler>) {
        self.insert_with_profile(id, None, handle);
    }

    /// Retrieve a session handle.
    pub fn get(&self, id: &str) -> Option<Arc<russh::client::Handle<SshHandler>>> {
        lock(&self.sessions)
            .get(id)
            .map(|session| Arc::clone(&session.handle))
    }

    pub(crate) fn insert_with_profile(
        &self,
        id: String,
        profile: Option<String>,
        handle: russh::client::Handle<SshHandler>,
    ) {
        lock(&self.sessions).insert(
            id,
            SshSession {
                handle: Arc::new(handle),
                profile,
            },
        );
    }

    pub(crate) fn get_for_profile(
        &self,
        id: &str,
        profile: &str,
    ) -> anyhow::Result<Arc<russh::client::Handle<SshHandler>>> {
        let sessions = lock(&self.sessions);
        let session = sessions.get(id).ok_or_else(|| {
            anyhow::anyhow!("Unknown session '{id}'. Open one with ssh_open first.")
        })?;
        validate_session_profile(session.profile.as_deref(), profile)?;
        Ok(Arc::clone(&session.handle))
    }

    /// Remove and close a session. Returns `true` if it existed.
    pub fn remove(&self, id: &str) -> bool {
        lock(&self.sessions).remove(id).is_some()
    }

    /// Number of open sessions.
    pub fn len(&self) -> usize {
        lock(&self.sessions).len()
    }

    /// Whether any sessions are open.
    pub fn is_empty(&self) -> bool {
        lock(&self.sessions).is_empty()
    }
}

fn validate_session_profile(session_profile: Option<&str>, requested: &str) -> anyhow::Result<()> {
    match session_profile {
        Some(profile) if profile == requested => Ok(()),
        Some(_) => anyhow::bail!("session_id belongs to a different SSH profile"),
        None => anyhow::bail!("session_id has no associated SSH profile; open one with ssh_open"),
    }
}

// ---------------------------------------------------------------------------
// Handler
// ---------------------------------------------------------------------------

/// Minimal [`russh::client::Handler`] that accepts all host keys.
pub struct SshHandler;

impl russh::client::Handler for SshHandler {
    type Error = anyhow::Error;

    async fn check_server_key(
        &mut self,
        _server_public_key: &PublicKeyOrCertificate,
    ) -> Result<bool, Self::Error> {
        // Accept all keys (equivalent to `StrictHostKeyChecking=no`).
        // In production this should verify against known_hosts.
        Ok(true)
    }
}

// ---------------------------------------------------------------------------
// connect()
// ---------------------------------------------------------------------------

/// Open an authenticated SSH session to `profile`.
pub(crate) async fn connect(
    profile: &SshProfile,
) -> anyhow::Result<russh::client::Handle<SshHandler>> {
    let config = Arc::new(russh::client::Config::default());

    let handler = SshHandler;
    let mut session =
        russh::client::connect(config, (profile.host.as_str(), profile.port), handler)
            .await
            .with_context(|| format!("SSH connect to {}:{}", profile.host, profile.port))?;

    let authenticated = match &profile.auth {
        SshAuth::Key { path, passphrase } => {
            let key = load_secret_key(path, passphrase.as_deref())
                .with_context(|| format!("Load SSH key from {}", path.display()))?;
            let hash_alg = session.best_supported_rsa_hash().await?.flatten();
            session
                .authenticate_publickey(
                    &profile.user,
                    PrivateKeyWithHashAlg::new(Arc::new(key), hash_alg),
                )
                .await
                .context("Public-key authentication")?
                .success()
        }
        SshAuth::Password { password } => session
            .authenticate_password(&profile.user, password)
            .await
            .context("Password authentication")?
            .success(),
        SshAuth::Agent => {
            let mut agent = AgentClient::connect_env()
                .await
                .context("Connect to SSH agent (SSH_AUTH_SOCK)")?;
            let identities = agent
                .request_identities()
                .await
                .context("List agent identities")?;

            let hash_alg = session.best_supported_rsa_hash().await?.flatten();
            let mut ok = false;
            for identity in identities {
                let result = match identity {
                    AgentIdentity::PublicKey { key, .. } => {
                        session
                            .authenticate_publickey_with(&profile.user, key, hash_alg, &mut agent)
                            .await
                    }
                    AgentIdentity::Certificate { certificate, .. } => {
                        session
                            .authenticate_certificate_with(
                                &profile.user,
                                certificate,
                                hash_alg,
                                &mut agent,
                            )
                            .await
                    }
                };
                match result {
                    Ok(AuthResult::Success) => {
                        ok = true;
                        break;
                    }
                    _ => continue,
                }
            }
            ok
        }
    };

    if !authenticated {
        bail!(
            "SSH authentication failed for {}@{}:{}",
            profile.user,
            profile.host,
            profile.port
        );
    }

    Ok(session)
}

#[cfg(test)]
mod tests {
    use russh::keys::{PrivateKey, ssh_key::private::Ed25519Keypair};
    use russh::{client, server};

    use super::*;

    struct TestServer;

    impl server::Handler for TestServer {
        type Error = anyhow::Error;
    }

    /// A connection to an SSH server in this process.
    async fn connected() -> client::Handle<SshHandler> {
        let (near, far) = tokio::io::duplex(64 * 1024);
        let mut config = server::Config::default();
        config.keys = vec![PrivateKey::from(Ed25519Keypair::from_seed(&[7; 32]))];
        let serving = tokio::spawn(server::run_stream(Arc::new(config), far, TestServer));
        let client = client::connect_stream(Default::default(), near, SshHandler)
            .await
            .unwrap();
        serving.await.unwrap().unwrap();
        client
    }

    #[tokio::test]
    async fn reused_sessions_require_the_requested_profile() {
        let sessions = SshSessionManager::new();
        assert!(sessions.is_empty());
        sessions.insert_with_profile("a".into(), Some("first".into()), connected().await);
        sessions.insert("b".into(), connected().await);

        // Clones share the sessions.
        let shared = sessions.clone();
        assert_eq!(shared.len(), 2);
        let reused = shared.get_for_profile("a", "first").unwrap();
        assert!(Arc::ptr_eq(&reused, &sessions.get("a").unwrap()));
        for (id, profile, expected) in [
            ("a", "second", "belongs to a different SSH profile"),
            ("b", "first", "has no associated SSH profile"),
            ("c", "first", "Unknown session 'c'"),
        ] {
            let error = shared.get_for_profile(id, profile).err().unwrap();
            assert!(error.to_string().contains(expected), "{error}");
        }

        assert!(shared.remove("a"));
        assert!(!sessions.remove("a"));
        assert!(sessions.get("a").is_none());
        assert_eq!(sessions.len(), 1);
    }
}
