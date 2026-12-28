//! Local HTTP server that gives scripted replies.

use flashmind_llm::three_d::{ThreeDClient, ThreeDProvider};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use url::Url;

pub(crate) struct Request {
    /// Request line and headers.
    pub(crate) head: String,
    /// `Null` when the request has no body.
    pub(crate) body: Value,
}

pub(crate) async fn listen(provider: ThreeDProvider) -> (ThreeDClient, TcpListener) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
    let client = ThreeDClient::new(provider, "fake-key")
        .unwrap()
        .with_base_url(base);
    (client, listener)
}

/// Read one request and answer it.
pub(crate) async fn answer(listener: &TcpListener, status: &str, reply: &str) -> Request {
    let (socket, _) = listener.accept().await.unwrap();
    let mut reader = BufReader::new(socket);
    let mut head = String::new();
    while !head.ends_with("\r\n\r\n") {
        assert_ne!(reader.read_line(&mut head).await.unwrap(), 0);
    }
    let length = head
        .to_ascii_lowercase()
        .lines()
        .find_map(|line| line.strip_prefix("content-length:")?.trim().parse().ok())
        .unwrap_or(0);
    let mut body = vec![0; length];
    reader.read_exact(&mut body).await.unwrap();
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
        reply.len()
    );
    reader
        .get_mut()
        .write_all(response.as_bytes())
        .await
        .unwrap();
    Request {
        head,
        body: if length == 0 {
            Value::Null
        } else {
            serde_json::from_slice(&body).unwrap()
        },
    }
}

/// Answer one request per entry, each of which must start as the entry says.
pub(crate) async fn serve(listener: &TcpListener, replies: Vec<(&str, Value)>) -> Vec<Request> {
    let mut requests = Vec::new();
    for (start, reply) in replies {
        let request = answer(listener, "200 OK", &reply.to_string()).await;
        assert!(request.head.starts_with(start), "{}", request.head);
        requests.push(request);
    }
    requests
}
