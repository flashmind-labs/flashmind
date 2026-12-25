//! Local HTTP server that gives scripted replies.

use std::net::Ipv4Addr;
use std::time::Duration;

use flashmind_types::{CompletionStream, StreamEvent};
use futures_util::StreamExt;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use url::Url;

pub(crate) struct Request {
    /// Request line and headers in lower case.
    pub(crate) headers: String,
    /// `Null` when the request has no JSON body.
    pub(crate) body: Value,
}

/// Runs the stream against one scripted reply per request. `{base}` in a reply
/// becomes the address of the server. Fails when a reply stays unused.
pub(crate) async fn run(
    start: impl FnOnce(Url) -> CompletionStream,
    replies: Vec<(u16, String)>,
) -> (Vec<anyhow::Result<StreamEvent>>, Vec<Request>) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let stream = start(Url::parse(&base).unwrap());
    let serve = async {
        let mut requests = Vec::new();
        for (status, body) in replies {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut headers = Vec::new();
            while !headers.ends_with(b"\r\n\r\n") {
                headers.push(socket.read_u8().await.unwrap());
            }
            let headers = String::from_utf8(headers).unwrap().to_ascii_lowercase();
            let length = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .map_or(0, |length| length.parse().unwrap());
            let mut sent = vec![0; length];
            socket.read_exact(&mut sent).await.unwrap();
            requests.push(Request {
                headers,
                body: serde_json::from_slice(&sent).unwrap_or_default(),
            });
            let body = body.replace("{base}", &base);
            let reply = format!(
                "HTTP/1.1 {status} Example\r\nContent-Type: video/mp4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(reply.as_bytes()).await.unwrap();
        }
        requests
    };
    tokio::time::timeout(Duration::from_secs(20), async {
        tokio::join!(stream.collect::<Vec<_>>(), serve)
    })
    .await
    .expect("the stream must use every scripted reply and then end")
}

pub(crate) fn files(events: &[anyhow::Result<StreamEvent>]) -> Vec<(&str, &[u8])> {
    events
        .iter()
        .filter_map(|event| match event {
            Ok(StreamEvent::FileAttachment {
                media_type, data, ..
            }) => Some((media_type.as_str(), data.as_slice())),
            _ => None,
        })
        .collect()
}

pub(crate) fn last_error(events: &[anyhow::Result<StreamEvent>]) -> String {
    match events.last() {
        Some(Err(error)) => format!("{error:#}"),
        _ => panic!("the stream must end with an error"),
    }
}
