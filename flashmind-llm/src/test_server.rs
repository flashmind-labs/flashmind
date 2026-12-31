//! Local HTTP server that gives scripted replies.

use std::net::Ipv4Addr;
use std::sync::Arc;
use std::time::Duration;

use flashmind_types::{
    CompletionRequest, CompletionStream, LlmError, LlmErrorKind, LlmProvider, Message,
    ProviderUnreachable, StreamEvent,
};
use futures_util::StreamExt;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::{Barrier, mpsc};
use tokio::task::JoinHandle;
use url::Url;

pub(crate) struct Request {
    /// Request line as it was sent.
    pub(crate) line: String,
    /// Request line and headers in lower case.
    pub(crate) headers: String,
    /// `Null` when the request has no JSON body.
    pub(crate) body: Value,
    pub(crate) raw_body: Vec<u8>,
}

/// A status with a body and optional response headers. `{base}` in the body becomes the address of the server.
pub(crate) struct Reply {
    status: u16,
    content_type: &'static str,
    headers: Vec<(&'static str, &'static str)>,
    body: String,
}

impl From<(u16, &'static str, String)> for Reply {
    fn from((status, content_type, body): (u16, &'static str, String)) -> Self {
        Self {
            status,
            content_type,
            headers: Vec::new(),
            body,
        }
    }
}

impl From<(u16, &'static str, Vec<(&'static str, &'static str)>, String)> for Reply {
    fn from(
        (status, content_type, headers, body): (
            u16,
            &'static str,
            Vec<(&'static str, &'static str)>,
            String,
        ),
    ) -> Self {
        Self {
            status,
            content_type,
            headers,
            body,
        }
    }
}

/// Media jobs read the type of their file, and everything else ignores it.
impl From<(u16, String)> for Reply {
    fn from((status, body): (u16, String)) -> Self {
        (status, "video/mp4", body).into()
    }
}

pub(crate) struct Server {
    /// Address without a slash at the end.
    pub(crate) url: String,
    task: JoinHandle<Vec<Request>>,
}

/// An address on this machine where nothing listens.
pub(crate) async fn refused_url() -> String {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    format!("http://{}", listener.local_addr().unwrap())
}

/// Checks that a request that never reached the provider can be sent again,
/// and says that it never got there. Pause the clock: HTTP retries first.
pub(crate) async fn assert_unreachable(provider: &dyn LlmProvider, model: &str) {
    let request = CompletionRequest::new(model.parse().unwrap(), vec![Message::user("Hello")]);
    let events: Vec<_> = provider.complete(request).collect().await;
    let error = events.last().unwrap().as_ref().unwrap_err();
    assert_eq!(
        error.downcast_ref::<LlmError>().map(|error| error.kind),
        Some(LlmErrorKind::StreamError),
        "{error:#}"
    );
    let unreachable = error.downcast_ref::<ProviderUnreachable>().unwrap();
    assert!(unreachable.local);
}

/// Answers one connection with each reply, in order.
pub(crate) async fn serve<R: Into<Reply>>(replies: Vec<R>) -> Server {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let base = url.clone();
    let replies: Vec<Reply> = replies.into_iter().map(Into::into).collect();
    let task = tokio::spawn(async move {
        let mut requests = Vec::new();
        for reply in replies {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut head = Vec::new();
            while !head.ends_with(b"\r\n\r\n") {
                head.push(socket.read_u8().await.unwrap());
            }
            let head = String::from_utf8(head).unwrap();
            let headers = head.to_ascii_lowercase();
            let length = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .map_or(0, |length| length.parse().unwrap());
            let mut sent = vec![0; length];
            socket.read_exact(&mut sent).await.unwrap();
            requests.push(Request {
                line: head.lines().next().unwrap().to_owned(),
                headers,
                body: serde_json::from_slice(&sent).unwrap_or_default(),
                raw_body: sent,
            });
            let body = reply.body.replace("{base}", &base);
            let mut extra_headers = String::new();
            for (name, value) in reply.headers {
                extra_headers.push_str(name);
                extra_headers.push_str(": ");
                extra_headers.push_str(value);
                extra_headers.push_str("\r\n");
            }
            let answer = format!(
                "HTTP/1.1 {} Example\r\nContent-Type: {}\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                reply.status,
                reply.content_type,
                body.len()
            );
            socket.write_all(answer.as_bytes()).await.unwrap();
        }
        requests
    });
    Server { url, task }
}

/// Answers `expected` concurrent HTTP requests by matching each [`Request`] through `handler`.
pub(crate) async fn serve_routes(
    expected: usize,
    handler: impl Fn(&Request) -> (u16, String) + Send + Sync + 'static,
) -> Server {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let base = url.clone();
    let handler = Arc::new(handler);
    let task = tokio::spawn(async move {
        let mut handles = Vec::with_capacity(expected);
        for _ in 0..expected {
            let (mut socket, _) = listener.accept().await.unwrap();
            let handler = handler.clone();
            let base = base.clone();
            handles.push(tokio::spawn(async move {
                let mut head = Vec::new();
                while !head.ends_with(b"\r\n\r\n") {
                    head.push(socket.read_u8().await.unwrap());
                }
                let head = String::from_utf8(head).unwrap();
                let headers = head.to_ascii_lowercase();
                let length = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length: "))
                    .map_or(0, |length| length.parse().unwrap());
                let mut sent = vec![0; length];
                socket.read_exact(&mut sent).await.unwrap();
                let request = Request {
                    line: head.lines().next().unwrap().to_owned(),
                    headers,
                    body: serde_json::from_slice(&sent).unwrap_or_default(),
                    raw_body: sent,
                };
                let (status, body) = handler(&request);
                let body = body.replace("{base}", &base);
                let answer = format!(
                    "HTTP/1.1 {status} Example\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(answer.as_bytes()).await.unwrap();
                request
            }));
        }
        let mut requests = Vec::with_capacity(expected);
        for handle in handles {
            requests.push(handle.await.unwrap());
        }
        requests
    });
    Server { url, task }
}

/// Answers one request.
pub(crate) async fn serve_one(status: u16, content_type: &'static str, body: String) -> Server {
    serve(vec![(status, content_type, body)]).await
}

impl Server {
    /// The requests, once every reply was used.
    pub(crate) async fn requests(self) -> Vec<Request> {
        tokio::time::timeout(Duration::from_secs(20), self.task)
            .await
            .expect("every scripted reply must be used")
            .unwrap()
    }

    /// The request to a server from [`serve_one`].
    pub(crate) async fn request(self) -> Request {
        self.requests().await.remove(0)
    }
}

/// Runs the stream against one scripted reply per request. Fails when a reply
/// stays unused.
pub(crate) async fn run<R: Into<Reply>>(
    start: impl FnOnce(Url) -> CompletionStream,
    replies: Vec<R>,
) -> (Vec<anyhow::Result<StreamEvent>>, Vec<Request>) {
    let server = serve(replies).await;
    let stream = start(Url::parse(&server.url).unwrap());
    let events = tokio::time::timeout(Duration::from_secs(20), stream.collect())
        .await
        .expect("the stream must end");
    (events, server.requests().await)
}

/// Checks that the request after a broken stream does not reuse a connection
/// that was open before it. `complete` is the body of a whole stream.
pub(crate) async fn assert_new_connection_after_a_broken_stream(
    provider: impl FnOnce(Url) -> Box<dyn LlmProvider>,
    model: &str,
    complete: &'static str,
) {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let provider = provider(Url::parse(&url).unwrap());
    let both_open = Arc::new(Barrier::new(2));
    let (sender, mut reused) = mpsc::unbounded_channel();
    let server = tokio::spawn(async move {
        loop {
            let (socket, _) = listener.accept().await.unwrap();
            let both_open = both_open.clone();
            let sender = sender.clone();
            tokio::spawn(async move {
                let mut socket = BufReader::new(socket);
                for number in 0.. {
                    let mut length = 0;
                    let mut line = String::new();
                    while line != "\r\n" {
                        line.clear();
                        if socket.read_line(&mut line).await.unwrap() == 0 {
                            return;
                        }
                        let lower = line.to_ascii_lowercase();
                        if let Some(value) = lower.strip_prefix("content-length: ") {
                            length = value.trim().parse().unwrap();
                        }
                    }
                    let mut body = vec![0; length];
                    socket.read_exact(&mut body).await.unwrap();
                    let body = String::from_utf8(body).unwrap();
                    sender.send(number > 0).unwrap();
                    if body.contains("both") {
                        both_open.wait().await;
                    }
                    let broken = body.contains("broken");
                    let answer = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                        complete.len()
                    );
                    socket.write_all(answer.as_bytes()).await.unwrap();
                    if broken {
                        return;
                    }
                    socket.write_all(complete.as_bytes()).await.unwrap();
                }
            });
        }
    });
    let send = async |text: &str| {
        let request = CompletionRequest::new(model.parse().unwrap(), vec![Message::user(text)]);
        let events: Vec<_> = provider.complete(request).collect().await;
        events.last().unwrap().is_ok()
    };
    // Two requests at once leave two open connections.
    assert_eq!(tokio::join!(send("both"), send("both")), (true, true));
    assert!(!send("broken").await);
    assert!(send("again").await);
    server.abort();
    let mut last = None;
    while let Ok(value) = reused.try_recv() {
        last = Some(value);
    }
    assert_eq!(last, Some(false), "an old connection was reused");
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
