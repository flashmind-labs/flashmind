use std::path::Path;
use std::time::Duration;

use serde::Deserialize;
use serde_json::json;
use tokio::process::Command;

use super::client::JsonRpcConnection;
use super::types::{CopilotAuth, CopilotError, CopilotTransport, JSONRPC_METHOD_NOT_FOUND};

/// Run the official Copilot CLI login with the caller's terminal.
///
/// Returns whether the runtime confirmed authentication. Older runtimes can
/// complete login without supporting the authentication status RPC.
pub async fn login(program: &Path) -> Result<bool, CopilotError> {
    let status = Command::new(program)
        .arg("login")
        .kill_on_drop(true)
        .status()
        .await
        .map_err(|source| CopilotError::Spawn {
            program: program.to_path_buf(),
            source,
        })?;
    if !status.success() {
        return Err(CopilotError::LoginFailed(status));
    }

    tokio::time::timeout(Duration::from_secs(15), verify_auth(program))
        .await
        .map_err(|_| CopilotError::AuthStatusTimeout)?
}

async fn verify_auth(program: &Path) -> Result<bool, CopilotError> {
    let transport = CopilotTransport::SpawnedStdio {
        program: program.to_path_buf(),
        prefix_args: Vec::new(),
    };
    let connection = JsonRpcConnection::connect(&transport, &CopilotAuth::LoggedInUser).await?;
    let result = match connection.call("auth.getStatus", Some(json!({}))).await {
        Ok(result) => result,
        Err(CopilotError::Rpc {
            code: JSONRPC_METHOD_NOT_FOUND,
            ..
        }) => return Ok(false),
        Err(error) => return Err(error),
    };

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct AuthStatus {
        is_authenticated: bool,
    }

    let status: AuthStatus = serde_json::from_value(result)
        .map_err(|error| CopilotError::Protocol(error.to_string()))?;
    if !status.is_authenticated {
        return Err(CopilotError::InvalidAuth(
            "Copilot CLI reports that it is not signed in".to_owned(),
        ));
    }
    Ok(true)
}
