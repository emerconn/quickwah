//! Pure-Rust async HTTP/1.1 server exposing the OpenAI-compatible Conversation Agent API.
//!
//! Endpoints:
//! - `POST /v1/chat/completions` (JSON and `stream: true` SSE)
//! - `GET /v1/models`
//! - `GET /healthz`
//!
//! Built directly on `tokio::net::TcpListener` + `httparse` with zero extra HTTP framework
//! dependencies, keeping static `musl` container images minimal. Never logs `Authorization`
//! headers or `HA_TOKEN`.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, mpsc, watch};
use tracing::{debug, warn};

use crate::AgentError;
use crate::agent::ConversationAgent;
use crate::openai::{
    ChatCompletionRequest, ModelObject, ModelsResponse, OpenAiErrorResponse, unix_timestamp_secs,
};

/// Maximum HTTP request header block size (64 KiB).
const MAX_HEADER_BYTES: usize = 64 * 1024;

/// Maximum HTTP request body size (4 MiB).
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Idle keep-alive read timeout per connection.
const CONNECTION_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Periodic keepalive comment interval for streaming SSE responses.
const SSE_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);

/// Parsed HTTP request passed to a [`CustomRouteHandler`] for non-OpenAI routes.
///
/// Intentionally omits `Authorization` headers so bearer tokens are never exposed to UI handlers.
#[derive(Debug, Clone)]
pub struct RawHttpRequest {
    /// HTTP method (e.g. `"GET"`, `"POST"`).
    pub method: String,
    /// Request path without query string (e.g. `"/"`, `"/api/ui/state"`).
    pub path: String,
    /// Optional raw query string after `?`.
    pub query: Option<String>,
    /// Raw request body bytes.
    pub body: Vec<u8>,
    /// Whether the client requested HTTP keep-alive.
    pub keep_alive: bool,
}

/// Response returned by a [`CustomRouteHandler`].
pub enum CustomHttpResponse {
    /// Complete buffered HTTP/1.1 response.
    Buffered {
        /// HTTP status code (e.g. `200`, `400`, `404`).
        status: u16,
        /// HTTP reason phrase (e.g. `"OK"`, `"Bad Request"`).
        reason: &'static str,
        /// `Content-Type` header value.
        content_type: &'static str,
        /// Optional `Cache-Control` header value.
        cache_control: Option<&'static str>,
        /// Complete response payload bytes.
        body: Vec<u8>,
    },
    /// Streaming `text/event-stream` Server-Sent Events response.
    ///
    /// The server writes the `200 OK` SSE headers and forwards every UTF-8 frame yielded by `rx`
    /// directly over the socket until `rx` closes, the client disconnects, or shutdown fires.
    Sse {
        /// Channel yielding formatted SSE event frames (e.g. `"event: turn\ndata: {...}\n\n"`).
        rx: mpsc::Receiver<String>,
    },
}

impl CustomHttpResponse {
    /// Constructs a buffered HTTP response without a custom `Cache-Control` header.
    #[must_use]
    pub const fn buffered(
        status: u16,
        reason: &'static str,
        content_type: &'static str,
        body: Vec<u8>,
    ) -> Self {
        Self::Buffered {
            status,
            reason,
            content_type,
            cache_control: None,
            body,
        }
    }

    /// Constructs a buffered HTTP response with an explicit `Cache-Control` header.
    #[must_use]
    pub const fn buffered_with_cache(
        status: u16,
        reason: &'static str,
        content_type: &'static str,
        cache_control: &'static str,
        body: Vec<u8>,
    ) -> Self {
        Self::Buffered {
            status,
            reason,
            content_type,
            cache_control: Some(cache_control),
            body,
        }
    }

    /// Constructs a buffered `application/json` HTTP response.
    #[must_use]
    pub const fn json(status: u16, reason: &'static str, body: Vec<u8>) -> Self {
        Self::Buffered {
            status,
            reason,
            content_type: "application/json",
            cache_control: Some("no-store"),
            body,
        }
    }

    /// Constructs a streaming `text/event-stream` SSE response.
    #[must_use]
    pub const fn sse(rx: mpsc::Receiver<String>) -> Self {
        Self::Sse { rx }
    }
}

/// Boxed future returned by [`CustomRouteHandler::handle`].
pub type BoxRouteFuture<'a> = Pin<Box<dyn Future<Output = Option<CustomHttpResponse>> + Send + 'a>>;

/// Extension hook for serving custom HTTP routes (such as the all-in-one Web UI) on the agent
/// HTTP listener for paths outside `/healthz`, `/v1/models`, and `/v1/chat/completions`.
pub trait CustomRouteHandler: Send + Sync + 'static {
    /// Handles `req` if recognized, returning `Some(response)` or `None` to fall back to `404`.
    fn handle(&self, req: RawHttpRequest) -> BoxRouteFuture<'_>;
}

/// Shared state for the HTTP server.
pub struct HttpServerState {
    /// Conversation agent handling `/v1/chat/completions`.
    pub agent: Arc<ConversationAgent>,
    /// Concurrency limiter for CPU-bound inference turns.
    pub semaphore: Arc<Semaphore>,
    /// Optional handler for non-OpenAI routes (`None` in standalone `quickwah-agent`).
    pub custom_handler: Option<Arc<dyn CustomRouteHandler>>,
}

impl HttpServerState {
    /// Creates a new [`HttpServerState`] with the given concurrency limit and no custom routes.
    #[must_use]
    pub fn new(agent: Arc<ConversationAgent>, max_concurrent: usize) -> Self {
        Self {
            agent,
            semaphore: Arc::new(Semaphore::new(max_concurrent.max(1))),
            custom_handler: None,
        }
    }

    /// Attaches a [`CustomRouteHandler`] invoked only for paths not matching `/healthz`,
    /// `/v1/models`, or `/v1/chat/completions`.
    #[must_use]
    pub fn with_custom_handler(mut self, handler: Arc<dyn CustomRouteHandler>) -> Self {
        self.custom_handler = Some(handler);
        self
    }
}

/// Runs the OpenAI-compatible HTTP server until `shutdown_rx` signals `true`.
pub async fn run_http_server(
    listener: TcpListener,
    state: Arc<HttpServerState>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> std::io::Result<()> {
    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    debug!("HTTP server shutting down");
                    break;
                }
            }
            accepted = listener.accept() => {
                let (stream, peer) = match accepted {
                    Ok(pair) => pair,
                    Err(err) => {
                        warn!(error = %err, "failed to accept TCP connection");
                        continue;
                    }
                };
                let conn_state = Arc::clone(&state);
                let conn_shutdown = shutdown_rx.clone();
                tokio::spawn(async move {
                    if let Err(err) = handle_connection(stream, conn_state, conn_shutdown).await {
                        debug!(peer = %peer, error = %err, "HTTP connection closed with error");
                    }
                });
            }
        }
    }
    Ok(())
}

struct ParsedHttpRequest {
    method: String,
    path: String,
    authorization: Option<String>,
    keep_alive: bool,
    body: Vec<u8>,
}

async fn handle_connection(
    mut stream: TcpStream,
    state: Arc<HttpServerState>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> std::io::Result<()> {
    let mut read_buf = Vec::with_capacity(8192);

    loop {
        let req_opt = tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    return Ok(());
                }
                continue;
            }
            res = tokio::time::timeout(CONNECTION_IDLE_TIMEOUT, read_http_request(&mut stream, &mut read_buf)) => {
                match res {
                    Ok(Ok(opt)) => opt,
                    Ok(Err(ReadError::Io(e))) => return Err(e),
                    Ok(Err(ReadError::BadRequest(msg))) => {
                        let body = serde_json::to_vec(&OpenAiErrorResponse::new(
                            "invalid_request_error",
                            msg,
                        )).unwrap_or_default();
                        write_response(&mut stream, 400, "Bad Request", "application/json", &body, false).await?;
                        return Ok(());
                    }
                    Ok(Err(ReadError::PayloadTooLarge)) => {
                        let body = serde_json::to_vec(&OpenAiErrorResponse::new(
                            "invalid_request_error",
                            "request body exceeds maximum allowed size",
                        )).unwrap_or_default();
                        write_response(&mut stream, 413, "Payload Too Large", "application/json", &body, false).await?;
                        return Ok(());
                    }
                    Err(_) => return Ok(()),
                }
            }
        };

        let Some(req) = req_opt else {
            return Ok(());
        };

        let keep_alive = dispatch_request(&mut stream, &state, req, &mut shutdown_rx).await?;

        if !keep_alive {
            return Ok(());
        }
    }
}

#[allow(clippy::too_many_lines)]
async fn dispatch_request<W: AsyncWrite + Unpin>(
    writer: &mut W,
    state: &Arc<HttpServerState>,
    req: ParsedHttpRequest,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::io::Result<bool> {
    // Split query string if present.
    let (path, query) = match req.path.split_once('?') {
        Some((p, q)) => (p.to_owned(), Some(q.to_owned())),
        None => (req.path.clone(), None),
    };
    debug!(method = %req.method, path = %path, "handling HTTP request");

    if path == "/healthz" {
        if req.method != "GET" {
            write_json_error(
                writer,
                405,
                "Method Not Allowed",
                "invalid_request_error",
                "expected GET",
                req.keep_alive,
            )
            .await?;
            return Ok(req.keep_alive);
        }
        let body = serde_json::to_vec(&json!({
            "status": "ok",
            "version": env!("CARGO_PKG_VERSION"),
        }))
        .unwrap_or_default();
        write_response(writer, 200, "OK", "application/json", &body, req.keep_alive).await?;
        return Ok(req.keep_alive);
    }

    // Optional bearer API key check (never log the key or header).
    if let Some(expected_key) = state.agent.config().api_key() {
        let authorized = req
            .authorization
            .as_deref()
            .and_then(|h| {
                h.strip_prefix("Bearer ")
                    .or_else(|| h.strip_prefix("bearer "))
            })
            .is_some_and(|presented| {
                constant_time_eq(presented.as_bytes(), expected_key.as_bytes())
            });
        if !authorized {
            write_json_error(
                writer,
                401,
                "Unauthorized",
                "authentication_error",
                "invalid or missing bearer token",
                req.keep_alive,
            )
            .await?;
            return Ok(req.keep_alive);
        }
    }

    match (req.method.as_str(), path.as_str()) {
        ("GET", "/v1/models") => {
            let models = ModelsResponse {
                object: "list".to_owned(),
                data: vec![ModelObject {
                    id: state.agent.backend().model_id().to_owned(),
                    object: "model".to_owned(),
                    created: unix_timestamp_secs(),
                    owned_by: "quickwah".to_owned(),
                }],
            };
            let body = serde_json::to_vec(&models).unwrap_or_default();
            write_response(writer, 200, "OK", "application/json", &body, req.keep_alive).await?;
            Ok(req.keep_alive)
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions_post(writer, state, &req.body, req.keep_alive).await?;
            Ok(req.keep_alive)
        }
        (_, "/v1/chat/completions" | "/v1/models") => {
            write_json_error(
                writer,
                405,
                "Method Not Allowed",
                "invalid_request_error",
                "method not allowed for endpoint",
                req.keep_alive,
            )
            .await?;
            Ok(req.keep_alive)
        }
        _ => {
            if let Some(handler) = &state.custom_handler {
                let raw_req = RawHttpRequest {
                    method: req.method,
                    path,
                    query,
                    body: req.body,
                    keep_alive: req.keep_alive,
                };
                if let Some(resp) = handler.handle(raw_req).await {
                    return match resp {
                        CustomHttpResponse::Buffered {
                            status,
                            reason,
                            content_type,
                            cache_control,
                            body,
                        } => {
                            write_response_with_cache(
                                writer,
                                status,
                                reason,
                                content_type,
                                cache_control,
                                &body,
                                req.keep_alive,
                            )
                            .await?;
                            Ok(req.keep_alive)
                        }
                        CustomHttpResponse::Sse { rx } => {
                            write_sse_stream(writer, rx, shutdown_rx).await?;
                            Ok(false)
                        }
                    };
                }
            }
            write_json_error(
                writer,
                404,
                "Not Found",
                "invalid_request_error",
                "unknown endpoint",
                req.keep_alive,
            )
            .await?;
            Ok(req.keep_alive)
        }
    }
}

async fn handle_chat_completions_post<W: AsyncWrite + Unpin>(
    writer: &mut W,
    state: &Arc<HttpServerState>,
    raw_body: &[u8],
    keep_alive: bool,
) -> std::io::Result<()> {
    let parsed_req: ChatCompletionRequest = match serde_json::from_slice(raw_body) {
        Ok(r) => r,
        Err(err) => {
            return write_json_error(
                writer,
                400,
                "Bad Request",
                "invalid_request_error",
                &format!("invalid JSON body: {err}"),
                keep_alive,
            )
            .await;
        }
    };

    let stream_sse = parsed_req.stream;
    let Ok(permit) = state.semaphore.clone().acquire_owned().await else {
        return write_json_error(
            writer,
            503,
            "Service Unavailable",
            "server_error",
            "server shutting down",
            false,
        )
        .await;
    };

    let agent = Arc::clone(&state.agent);
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        agent.handle_chat_completion(&parsed_req)
    })
    .await;

    match result {
        Ok(Ok(resp)) => {
            if stream_sse {
                let sse = resp.to_sse_body();
                write_response(
                    writer,
                    200,
                    "OK",
                    "text/event-stream; charset=utf-8",
                    sse.as_bytes(),
                    keep_alive,
                )
                .await
            } else {
                let body = serde_json::to_vec(&resp).unwrap_or_default();
                write_response(writer, 200, "OK", "application/json", &body, keep_alive).await
            }
        }
        Ok(Err(AgentError::InvalidRequest(msg))) => {
            write_json_error(
                writer,
                400,
                "Bad Request",
                "invalid_request_error",
                &msg,
                keep_alive,
            )
            .await
        }
        Ok(Err(err)) => {
            warn!(error = %err, "chat completion failed");
            write_json_error(
                writer,
                500,
                "Internal Server Error",
                "server_error",
                &err.to_string(),
                keep_alive,
            )
            .await
        }
        Err(join_err) => {
            warn!(error = %join_err, "inference worker task panicked");
            write_json_error(
                writer,
                500,
                "Internal Server Error",
                "server_error",
                "internal inference error",
                keep_alive,
            )
            .await
        }
    }
}

enum ReadError {
    Io(std::io::Error),
    BadRequest(String),
    PayloadTooLarge,
}

async fn read_http_request<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> Result<Option<ParsedHttpRequest>, ReadError> {
    let mut tmp = [0u8; 4096];

    let header_end = loop {
        if let Some(pos) = find_header_end(buf) {
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(ReadError::PayloadTooLarge);
        }
        let n = reader.read(&mut tmp).await.map_err(ReadError::Io)?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(ReadError::BadRequest(
                "unexpected EOF while reading headers".to_owned(),
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let mut headers = [httparse::EMPTY_HEADER; 64];
    let mut req = httparse::Request::new(&mut headers);
    let parsed_len = match req.parse(&buf[..header_end]) {
        Ok(httparse::Status::Complete(len)) => len,
        Ok(httparse::Status::Partial) => {
            return Err(ReadError::BadRequest("incomplete HTTP headers".to_owned()));
        }
        Err(e) => {
            return Err(ReadError::BadRequest(format!(
                "malformed HTTP request: {e}"
            )));
        }
    };

    let method = req
        .method
        .ok_or_else(|| ReadError::BadRequest("missing HTTP method".to_owned()))?
        .to_owned();
    let path = req
        .path
        .ok_or_else(|| ReadError::BadRequest("missing HTTP path".to_owned()))?
        .to_owned();
    let is_http_11 = req.version == Some(1);

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut authorization: Option<String> = None;
    let mut keep_alive = is_http_11;

    for h in req.headers {
        let name = h.name;
        let val = std::str::from_utf8(h.value).unwrap_or("").trim();
        if name.eq_ignore_ascii_case("content-length") {
            let len = val
                .parse::<usize>()
                .map_err(|_| ReadError::BadRequest("invalid Content-Length".to_owned()))?;
            if len > MAX_BODY_BYTES {
                return Err(ReadError::PayloadTooLarge);
            }
            content_length = Some(len);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            if val.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
        } else if name.eq_ignore_ascii_case("authorization") {
            authorization = Some(val.to_owned());
        } else if name.eq_ignore_ascii_case("connection") {
            if val.eq_ignore_ascii_case("close") {
                keep_alive = false;
            } else if val.eq_ignore_ascii_case("keep-alive") {
                keep_alive = true;
            }
        }
    }

    buf.drain(..parsed_len);

    let body = if is_chunked {
        read_chunked_body(reader, buf).await?
    } else if let Some(len) = content_length {
        while buf.len() < len {
            let n = reader.read(&mut tmp).await.map_err(ReadError::Io)?;
            if n == 0 {
                return Err(ReadError::BadRequest(
                    "unexpected EOF while reading body".to_owned(),
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        buf.drain(..len).collect()
    } else {
        Vec::new()
    };

    Ok(Some(ParsedHttpRequest {
        method,
        path,
        authorization,
        keep_alive,
        body,
    }))
}

async fn read_chunked_body<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> Result<Vec<u8>, ReadError> {
    let mut out = Vec::new();
    let mut tmp = [0u8; 4096];

    loop {
        let line_end = loop {
            if let Some(pos) = find_crlf(buf) {
                break pos;
            }
            let n = reader.read(&mut tmp).await.map_err(ReadError::Io)?;
            if n == 0 {
                return Err(ReadError::BadRequest(
                    "unexpected EOF in chunked body".to_owned(),
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
        };

        let size_line = std::str::from_utf8(&buf[..line_end])
            .map_err(|_| ReadError::BadRequest("invalid UTF-8 in chunk size".to_owned()))?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_size = usize::from_str_radix(size_line, 16)
            .map_err(|_| ReadError::BadRequest("invalid hex chunk size".to_owned()))?;
        buf.drain(..line_end + 2);

        if chunk_size == 0 {
            // Drain trailing CRLF after final zero-length chunk.
            while buf.len() < 2 {
                let n = reader.read(&mut tmp).await.map_err(ReadError::Io)?;
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            if buf.starts_with(b"\r\n") {
                buf.drain(..2);
            }
            return Ok(out);
        }

        if out.len().saturating_add(chunk_size) > MAX_BODY_BYTES {
            return Err(ReadError::PayloadTooLarge);
        }

        let needed = chunk_size + 2;
        while buf.len() < needed {
            let n = reader.read(&mut tmp).await.map_err(ReadError::Io)?;
            if n == 0 {
                return Err(ReadError::BadRequest(
                    "unexpected EOF in chunk data".to_owned(),
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        out.extend_from_slice(&buf[..chunk_size]);
        buf.drain(..needed);
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn find_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\r\n")
}

async fn write_json_error<W: AsyncWrite + Unpin>(
    writer: &mut W,
    status: u16,
    reason: &str,
    kind: &str,
    message: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    let body = serde_json::to_vec(&OpenAiErrorResponse::new(kind, message)).unwrap_or_default();
    write_response(
        writer,
        status,
        reason,
        "application/json",
        &body,
        keep_alive,
    )
    .await
}

async fn write_response<W: AsyncWrite + Unpin>(
    writer: &mut W,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
) -> std::io::Result<()> {
    write_response_with_cache(writer, status, reason, content_type, None, body, keep_alive).await
}

async fn write_response_with_cache<W: AsyncWrite + Unpin>(
    writer: &mut W,
    status: u16,
    reason: &str,
    content_type: &str,
    cache_control: Option<&str>,
    body: &[u8],
    keep_alive: bool,
) -> std::io::Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let header = if let Some(cc) = cache_control {
        format!(
            "HTTP/1.1 {status} {reason}\r\n\
             Content-Type: {content_type}\r\n\
             Cache-Control: {cc}\r\n\
             Content-Length: {}\r\n\
             Connection: {conn}\r\n\
             \r\n",
            body.len()
        )
    } else {
        format!(
            "HTTP/1.1 {status} {reason}\r\n\
             Content-Type: {content_type}\r\n\
             Content-Length: {}\r\n\
             Connection: {conn}\r\n\
             \r\n",
            body.len()
        )
    };
    writer.write_all(header.as_bytes()).await?;
    writer.write_all(body).await?;
    writer.flush().await
}

async fn write_sse_stream<W: AsyncWrite + Unpin>(
    writer: &mut W,
    mut rx: mpsc::Receiver<String>,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> std::io::Result<()> {
    let headers = "HTTP/1.1 200 OK\r\n\
                   Content-Type: text/event-stream; charset=utf-8\r\n\
                   Cache-Control: no-cache\r\n\
                   Connection: close\r\n\
                   X-Accel-Buffering: no\r\n\
                   \r\n";
    writer.write_all(headers.as_bytes()).await?;
    writer.flush().await?;

    let mut heartbeat = tokio::time::interval(SSE_HEARTBEAT_INTERVAL);
    heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Consume the immediate first tick so the first heartbeat waits the full interval.
    heartbeat.tick().await;

    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            maybe_frame = rx.recv() => {
                let Some(frame) = maybe_frame else {
                    break;
                };
                if writer.write_all(frame.as_bytes()).await.is_err() {
                    break;
                }
                if writer.flush().await.is_err() {
                    break;
                }
            }
            _ = heartbeat.tick() => {
                if writer.write_all(b": keepalive\n\n").await.is_err() {
                    break;
                }
                if writer.flush().await.is_err() {
                    break;
                }
            }
        }
    }
    Ok(())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
