//! Opening the provider WebSockets.

use std::time::Duration;

use anyhow::Context;
use tokio_rustls::TlsConnector;
use url::Url;
use yawc::{HttpRequestBuilder, Options, TcpWebSocket, WebSocket};

use crate::http::websocket_tls_config;

/// Limit for connecting, and again for the first message of a session.
pub(crate) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const CLOSE_TIMEOUT: Duration = Duration::from_secs(5);

/// Fast permessage-deflate, and no Nagle delay on audio.
pub(crate) fn socket_options() -> Options {
    Options::default()
        .with_low_latency_compression()
        .with_no_delay()
}

/// Connect to `url`. Errors name `service` and never the URL, which may carry a key.
pub(crate) async fn connect(
    url: Url,
    request: HttpRequestBuilder,
    service: &str,
) -> anyhow::Result<TcpWebSocket> {
    let connect = WebSocket::connect(url)
        .with_connector(TlsConnector::from(websocket_tls_config()))
        .with_options(socket_options())
        .with_request(request);
    tokio::time::timeout(HANDSHAKE_TIMEOUT, connect)
        .await
        .with_context(|| format!("timed out connecting to {service}"))?
        .with_context(|| format!("connecting to {service}"))
}

#[cfg(any(feature = "mistral-realtime", feature = "elevenlabs-realtime"))]
pub(crate) fn describe_close(frame: &yawc::Frame) -> String {
    let code = frame
        .close_code()
        .map_or_else(|| "no code".to_owned(), |code| format!("{code:?}"));
    match frame.close_reason() {
        Ok(Some(reason)) if !reason.is_empty() => format!("{code}, {reason}"),
        _ => code,
    }
}
