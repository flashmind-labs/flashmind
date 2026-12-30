//! `Content-Length` framed JSON-RPC 2.0 transport for the Copilot CLI and runtime server.

use std::collections::HashMap;
use std::io::Write as _;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use secrecy::ExposeSecret;
use serde::Serialize;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot};

use super::types::{
    ClientInfoWire, ConnectRequest, CopilotAuth, CopilotError, CopilotTransport, HandshakeResult,
    JSONRPC_METHOD_NOT_FOUND, JsonRpcEnvelope, JsonRpcErrorReply, JsonRpcRequest, JsonRpcWireError,
    MAX_PROTOCOL_VERSION, MIN_PROTOCOL_VERSION, SDK_AUTH_TOKEN_ENV, SessionEvent,
    SessionEventNotification,
};

const MAX_HEADER_LINE_BYTES: usize = 4 * 1024;
const MAX_HEADER_COUNT: usize = 32;
const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
const INITIAL_BODY_RESERVE_BYTES: usize = 64 * 1024;
const WRITER_QUEUE_CAPACITY: usize = 256;
const SESSION_EVENT_QUEUE_CAPACITY: usize = 1024;
const MAX_STDERR_LINE_BYTES: usize = 4 * 1024;

type ResponseSender = oneshot::Sender<Result<Value, CopilotError>>;

pub(crate) struct JsonRpcConnection {
    next_id: AtomicU64,
    writer_tx: mpsc::Sender<Vec<u8>>,
    pending_requests: Arc<Mutex<HashMap<u64, ResponseSender>>>,
    session_listeners: Arc<Mutex<HashMap<String, mpsc::Sender<SessionEvent>>>>,
    closed: Arc<AtomicBool>,
    protocol_version: AtomicU32,
    _child: Mutex<Option<Child>>,
}

impl JsonRpcConnection {
    pub(crate) async fn connect(
        transport: &CopilotTransport,
        auth: &CopilotAuth,
    ) -> Result<Arc<Self>, CopilotError> {
        match transport {
            CopilotTransport::SpawnedStdio {
                program,
                prefix_args,
            } => Self::connect_stdio(program, prefix_args, auth).await,
            CopilotTransport::Tcp { host, port } => Self::connect_tcp(host, *port, auth).await,
        }
    }

    async fn connect_stdio(
        program: &std::path::Path,
        prefix_args: &[std::ffi::OsString],
        auth: &CopilotAuth,
    ) -> Result<Arc<Self>, CopilotError> {
        if matches!(auth, CopilotAuth::ConnectionToken(_)) {
            return Err(CopilotError::InvalidAuth(
                "connection tokens apply only to external TCP Copilot runtime servers".to_owned(),
            ));
        }

        let mut command = Command::new(program);
        command
            .args(prefix_args)
            .args(["--server", "--stdio", "--no-auto-update"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        if let CopilotAuth::GitHubToken(token) = auth {
            command
                .args(["--auth-token-env", SDK_AUTH_TOKEN_ENV, "--no-auto-login"])
                .env(SDK_AUTH_TOKEN_ENV, token.expose_secret());
        }

        let mut child = command.spawn().map_err(|source| CopilotError::Spawn {
            program: program.to_path_buf(),
            source,
        })?;

        let stdin = child.stdin.take().ok_or_else(|| {
            CopilotError::Protocol("spawned Copilot CLI had no piped stdin".to_owned())
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            CopilotError::Protocol("spawned Copilot CLI had no piped stdout".to_owned())
        })?;
        if let Some(stderr) = child.stderr.take() {
            spawn_stderr_drain(stderr);
        }

        let connection = Self::from_io(stdout, stdin, Some(child));
        connection.handshake(None).await?;
        Ok(connection)
    }

    async fn connect_tcp(
        host: &str,
        port: u16,
        auth: &CopilotAuth,
    ) -> Result<Arc<Self>, CopilotError> {
        let stream =
            TcpStream::connect((host, port))
                .await
                .map_err(|source| CopilotError::TcpConnect {
                    host: host.to_owned(),
                    port,
                    source,
                })?;
        let _ = stream.set_nodelay(true);
        let (read_half, write_half) = stream.into_split();
        let connection = Self::from_io(read_half, write_half, None);
        let connection_token = match auth {
            CopilotAuth::ConnectionToken(token) => Some(token.expose_secret()),
            CopilotAuth::LoggedInUser | CopilotAuth::GitHubToken(_) => None,
        };
        connection.handshake(connection_token).await?;
        Ok(connection)
    }

    fn from_io<R, W>(reader: R, mut writer: W, child: Option<Child>) -> Arc<Self>
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let (writer_tx, mut writer_rx) = mpsc::channel::<Vec<u8>>(WRITER_QUEUE_CAPACITY);
        let pending_requests: Arc<Mutex<HashMap<u64, ResponseSender>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let session_listeners: Arc<Mutex<HashMap<String, mpsc::Sender<SessionEvent>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let closed = Arc::new(AtomicBool::new(false));

        let writer_closed = Arc::clone(&closed);
        let writer_pending = Arc::clone(&pending_requests);
        let writer_sessions = Arc::clone(&session_listeners);
        tokio::spawn(async move {
            while let Some(frame) = writer_rx.recv().await {
                if let Err(error) = writer.write_all(&frame).await {
                    close_connection(
                        &writer_closed,
                        &writer_pending,
                        &writer_sessions,
                        format!("write failed: {error}"),
                    );
                    return;
                }
                if let Err(error) = writer.flush().await {
                    close_connection(
                        &writer_closed,
                        &writer_pending,
                        &writer_sessions,
                        format!("flush failed: {error}"),
                    );
                    return;
                }
            }
        });

        let reader_closed = Arc::clone(&closed);
        let reader_pending = Arc::clone(&pending_requests);
        let reader_sessions = Arc::clone(&session_listeners);
        // A strong sender would keep the socket open while the reader waits for EOF.
        let reply_tx = writer_tx.downgrade();
        tokio::spawn(async move {
            let mut buffered = BufReader::new(reader);
            loop {
                match read_frame(&mut buffered).await {
                    Ok(Some(body)) => {
                        let Some(reply_tx) = reply_tx.upgrade() else {
                            return;
                        };
                        handle_incoming_frame(&body, &reader_pending, &reader_sessions, &reply_tx)
                            .await;
                    }
                    Ok(None) => {
                        close_connection(
                            &reader_closed,
                            &reader_pending,
                            &reader_sessions,
                            "EOF from Copilot runtime".to_owned(),
                        );
                        return;
                    }
                    Err(error) => {
                        close_connection(
                            &reader_closed,
                            &reader_pending,
                            &reader_sessions,
                            error.to_string(),
                        );
                        return;
                    }
                }
            }
        });

        Arc::new(Self {
            next_id: AtomicU64::new(1),
            writer_tx,
            pending_requests,
            session_listeners,
            closed,
            protocol_version: AtomicU32::new(MAX_PROTOCOL_VERSION),
            _child: Mutex::new(child),
        })
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    pub(crate) fn protocol_version(&self) -> u32 {
        self.protocol_version.load(Ordering::Acquire)
    }

    pub(crate) fn subscribe_session(&self, session_id: String) -> mpsc::Receiver<SessionEvent> {
        let (tx, rx) = mpsc::channel(SESSION_EVENT_QUEUE_CAPACITY);
        if !self.is_closed() {
            lock(&self.session_listeners).insert(session_id, tx);
        }
        rx
    }

    pub(crate) fn rebind_session(&self, old_id: &str, new_id: String) {
        if old_id == new_id {
            return;
        }
        let mut listeners = lock(&self.session_listeners);
        if let Some(tx) = listeners.remove(old_id) {
            listeners.insert(new_id, tx);
        }
    }

    pub(crate) fn unsubscribe_session(&self, session_id: &str) {
        lock(&self.session_listeners).remove(session_id);
    }

    pub(crate) async fn call(
        &self,
        method: &str,
        params: Option<Value>,
    ) -> Result<Value, CopilotError> {
        if self.is_closed() {
            return Err(CopilotError::ConnectionClosed(
                "connection is no longer active".to_owned(),
            ));
        }

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let frame = encode_frame(&JsonRpcRequest {
            jsonrpc: "2.0",
            id,
            method,
            params,
        })?;

        let (tx, rx) = oneshot::channel();
        lock(&self.pending_requests).insert(id, tx);
        if self.is_closed() {
            lock(&self.pending_requests).remove(&id);
            return Err(CopilotError::ConnectionClosed(
                "connection closed before dispatch".to_owned(),
            ));
        }

        if self.writer_tx.send(frame).await.is_err() {
            lock(&self.pending_requests).remove(&id);
            return Err(CopilotError::ConnectionClosed(
                "writer channel closed".to_owned(),
            ));
        }

        rx.await.unwrap_or_else(|_| {
            Err(CopilotError::ConnectionClosed(
                "response channel closed".to_owned(),
            ))
        })
    }

    async fn handshake(&self, connection_token: Option<&str>) -> Result<(), CopilotError> {
        let connect_params = serde_json::to_value(ConnectRequest {
            token: connection_token,
            client_info: ClientInfoWire {
                name: "flashmind",
                version: env!("CARGO_PKG_VERSION"),
            },
        })
        .map_err(|error| CopilotError::Protocol(error.to_string()))?;

        let response = match self.call("connect", Some(connect_params)).await {
            Ok(result) => result,
            Err(CopilotError::Rpc {
                code: JSONRPC_METHOD_NOT_FOUND,
                ..
            }) => {
                if connection_token.is_some() {
                    return Err(CopilotError::InvalidAuth(
                        "Copilot runtime does not support the `connect` handshake required for connection tokens"
                            .to_owned(),
                    ));
                }
                self.call("ping", Some(serde_json::json!({}))).await?
            }
            Err(error) => return Err(error),
        };

        let handshake: HandshakeResult = serde_json::from_value(response)
            .map_err(|error| CopilotError::Protocol(error.to_string()))?;

        if let Some(version) = handshake.protocol_version {
            if !(MIN_PROTOCOL_VERSION..=MAX_PROTOCOL_VERSION).contains(&version) {
                return Err(CopilotError::UnsupportedProtocolVersion {
                    server: version,
                    min: MIN_PROTOCOL_VERSION,
                    max: MAX_PROTOCOL_VERSION,
                });
            }
            self.protocol_version.store(version, Ordering::Release);
        }

        tracing::debug!(
            protocol_version = self.protocol_version(),
            "Copilot JSON-RPC handshake complete"
        );
        Ok(())
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn close_connection(
    closed: &AtomicBool,
    pending_requests: &Mutex<HashMap<u64, ResponseSender>>,
    session_listeners: &Mutex<HashMap<String, mpsc::Sender<SessionEvent>>>,
    reason: String,
) {
    closed.store(true, Ordering::Release);
    let pending = std::mem::take(&mut *lock(pending_requests));
    lock(session_listeners).clear();
    for (_, sender) in pending {
        let _ = sender.send(Err(CopilotError::ConnectionClosed(reason.clone())));
    }
}

fn encode_frame<T: Serialize>(message: &T) -> Result<Vec<u8>, CopilotError> {
    let body =
        serde_json::to_vec(message).map_err(|error| CopilotError::Protocol(error.to_string()))?;
    let mut frame = Vec::with_capacity(32 + body.len());
    write!(frame, "Content-Length: {}\r\n\r\n", body.len())
        .map_err(|error| CopilotError::Protocol(error.to_string()))?;
    frame.extend_from_slice(&body);
    Ok(frame)
}

async fn read_frame<R: AsyncRead + Unpin>(
    reader: &mut BufReader<R>,
) -> Result<Option<Vec<u8>>, CopilotError> {
    let mut content_length: Option<usize> = None;
    let mut line = Vec::with_capacity(128);

    for header_index in 0..MAX_HEADER_COUNT {
        line.clear();
        let read = read_bounded_line(reader, &mut line, MAX_HEADER_LINE_BYTES).await?;
        if read == 0 {
            if header_index == 0 {
                return Ok(None);
            }
            return Err(CopilotError::Protocol(
                "unexpected EOF inside JSON-RPC frame headers".to_owned(),
            ));
        }

        let trimmed = trim_crlf(&line);
        if trimmed.is_empty() {
            let length = content_length.ok_or_else(|| {
                CopilotError::Protocol("missing Content-Length header in JSON-RPC frame".to_owned())
            })?;
            return read_exact_bounded(reader, length).await.map(Some);
        }

        let header = std::str::from_utf8(trimmed)
            .map_err(|_| CopilotError::Protocol("non-UTF-8 header in JSON-RPC frame".to_owned()))?;
        if let Some((name, value)) = header.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
        {
            let parsed = value.trim().parse::<usize>().map_err(|_| {
                CopilotError::Protocol("invalid Content-Length value in JSON-RPC frame".to_owned())
            })?;
            if parsed > MAX_FRAME_BYTES {
                return Err(CopilotError::Protocol(format!(
                    "JSON-RPC frame length {parsed} exceeds {MAX_FRAME_BYTES} byte limit"
                )));
            }
            content_length = Some(parsed);
        }
    }

    Err(CopilotError::Protocol(format!(
        "JSON-RPC frame exceeded {MAX_HEADER_COUNT} header lines"
    )))
}

async fn read_bounded_line<R: AsyncRead + Unpin>(
    reader: &mut BufReader<R>,
    output: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<usize, CopilotError> {
    let mut total = 0usize;
    loop {
        let buffer = reader
            .fill_buf()
            .await
            .map_err(|error| CopilotError::ConnectionClosed(error.to_string()))?;
        if buffer.is_empty() {
            return Ok(total);
        }
        if let Some(newline_pos) = buffer.iter().position(|&byte| byte == b'\n') {
            let take = newline_pos + 1;
            if total + take > max_bytes {
                return Err(CopilotError::Protocol(format!(
                    "header line exceeded {max_bytes} byte limit"
                )));
            }
            output.extend_from_slice(&buffer[..take]);
            reader.consume(take);
            return Ok(total + take);
        }
        let available = buffer.len();
        if total + available > max_bytes {
            return Err(CopilotError::Protocol(format!(
                "header line exceeded {max_bytes} byte limit"
            )));
        }
        output.extend_from_slice(buffer);
        reader.consume(available);
        total += available;
    }
}

async fn read_exact_bounded<R: AsyncRead + Unpin>(
    reader: &mut BufReader<R>,
    length: usize,
) -> Result<Vec<u8>, CopilotError> {
    let mut body = Vec::with_capacity(length.min(INITIAL_BODY_RESERVE_BYTES));
    let mut remaining = length;
    let mut scratch = [0u8; 16 * 1024];
    while remaining > 0 {
        let chunk_len = remaining.min(scratch.len());
        let read = reader
            .read(&mut scratch[..chunk_len])
            .await
            .map_err(|error| CopilotError::ConnectionClosed(error.to_string()))?;
        if read == 0 {
            return Err(CopilotError::Protocol(
                "unexpected EOF inside JSON-RPC frame body".to_owned(),
            ));
        }
        body.extend_from_slice(&scratch[..read]);
        remaining -= read;
    }
    Ok(body)
}

fn trim_crlf(mut bytes: &[u8]) -> &[u8] {
    if let Some(stripped) = bytes.strip_suffix(b"\n") {
        bytes = stripped;
    }
    if let Some(stripped) = bytes.strip_suffix(b"\r") {
        bytes = stripped;
    }
    bytes
}

async fn handle_incoming_frame(
    body: &[u8],
    pending_requests: &Mutex<HashMap<u64, ResponseSender>>,
    session_listeners: &Mutex<HashMap<String, mpsc::Sender<SessionEvent>>>,
    reply_tx: &mpsc::Sender<Vec<u8>>,
) {
    let envelope: JsonRpcEnvelope = match serde_json::from_slice(body) {
        Ok(envelope) => envelope,
        Err(error) => {
            tracing::warn!(%error, "ignoring unreadable JSON-RPC frame from Copilot runtime");
            return;
        }
    };

    match (envelope.id, envelope.method) {
        (Some(id), Some(method)) => {
            // Host callbacks are disabled in session configuration; answer any
            // unexpected server-initiated request immediately so the peer never stalls.
            tracing::debug!(method = %method, "rejecting unexpected inbound Copilot RPC request");
            if let Ok(frame) = encode_frame(&JsonRpcErrorReply {
                jsonrpc: "2.0",
                id,
                error: JsonRpcWireError {
                    code: JSONRPC_METHOD_NOT_FOUND,
                    message: format!("unsupported host callback method: {method}"),
                },
            }) {
                let _ = reply_tx.send(frame).await;
            }
        }
        (Some(id), None) => {
            let Some(id) = id.as_u64() else {
                return;
            };
            let sender = lock(pending_requests).remove(&id);
            let Some(sender) = sender else {
                return;
            };
            let outcome = match envelope.error {
                Some(error) => Err(CopilotError::Rpc {
                    code: error.code,
                    message: error.message,
                }),
                None => Ok(envelope.result.unwrap_or(Value::Null)),
            };
            let _ = sender.send(outcome);
        }
        (None, Some(method)) => {
            if method != "session.event" {
                return;
            }
            let Some(params) = envelope.params else {
                return;
            };
            let Ok(notification) = serde_json::from_value::<SessionEventNotification>(params)
            else {
                return;
            };
            let listener = lock(session_listeners)
                .get(&notification.session_id)
                .cloned();
            if let Some(tx) = listener {
                let _ = tx.send(notification.event).await;
            }
        }
        (None, None) => {}
    }
}

fn spawn_stderr_drain<R: AsyncRead + Unpin + Send + 'static>(stderr: R) {
    tokio::spawn(async move {
        let mut reader = BufReader::new(stderr);
        let mut line = Vec::with_capacity(256);
        loop {
            line.clear();
            match read_bounded_line(&mut reader, &mut line, MAX_STDERR_LINE_BYTES).await {
                Ok(0) => break,
                Ok(_) => {
                    let text = String::from_utf8_lossy(trim_crlf(&line));
                    if !text.trim().is_empty() {
                        tracing::debug!(line_len = text.len(), "Copilot CLI stderr line received");
                    }
                }
                Err(_) => break,
            }
        }
    });
}
