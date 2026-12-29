//! Runs apart from the unit tests, which install a TLS provider at startup.
#![cfg(feature = "mcp")]

use flashmind_tools::mcp::{McpDiskConfig, McpRegistry, McpServerConfig};

/// Nothing listens on the discard port, so each attempt fails at once.
fn remote(bearer_token: Option<&str>, credentials: Option<serde_json::Value>) -> McpServerConfig {
    McpServerConfig {
        name: "remote".into(),
        url: Some("http://127.0.0.1:9/mcp".into()),
        bearer_token: bearer_token.map(Into::into),
        credentials,
        ..Default::default()
    }
}

#[tokio::test]
async fn remote_connections_work_without_a_tls_provider_from_the_host() {
    let signed_in = serde_json::json!({
        "client_id": "client",
        "token_response": {"access_token": "token", "token_type": "Bearer"},
        "granted_scopes": [],
        "token_received_at": 0
    });
    for config in [
        remote(None, None),
        remote(Some("token"), None),
        remote(None, Some(signed_in)),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let registry = McpRegistry::new(McpDiskConfig::new(dir.path().to_path_buf()), None);
        registry.add(config).await.unwrap();
        let error = registry.reconnect("remote").await.unwrap_err().to_string();
        assert!(error.contains("remote"), "{error}");
        assert!(
            registry
                .start_auth("remote", "http://127.0.0.1/callback")
                .await
                .is_err()
        );
    }
}
