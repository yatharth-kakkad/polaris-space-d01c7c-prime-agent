//! Codex WebSocket transport: connections and the per-request event loop.
//!
//! Each connection owns a worker task that holds the socket; requests talk to it over a command
//! channel and receive events over a fresh channel per request.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures::stream::SplitStream;
use futures::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::error::{CapacityError, ProtocolError};
use tokio_tungstenite::tungstenite::Error as WsError;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

use tokio_util::sync::CancellationToken;

use crate::providers::openai_codex_responses::errors::{
    CodexProtocolError, CodexStreamError, WebSocketTransportError, WEBSOCKET_CLOSE_CODE_ABNORMAL,
    WEBSOCKET_CLOSE_CODE_PROTOCOL, WEBSOCKET_CLOSE_CODE_STATUS, WEBSOCKET_CLOSE_CODE_TOO_BIG,
    WEBSOCKET_CONNECTION_ENDED_REASON,
};
use crate::providers::openai_codex_responses::session::{session_state, CachedConnection};

pub const OPENAI_BETA_RESPONSES_WEBSOCKETS: &str = "responses_websockets=2026-02-06";
pub(crate) const SESSION_WEBSOCKET_CACHE_TTL_MS: u64 = 5 * 60 * 1000;
const DEFAULT_WEBSOCKET_CONNECT_TIMEOUT_MS: u64 = 30_000;
const DEFAULT_WEBSOCKET_IDLE_TIMEOUT_MS: u64 = 300_000;
const WEBSOCKET_CLOSE_TIMEOUT: Duration = Duration::from_secs(1);

#[allow(unused_imports)] // re-exported for consumers of the transport module
pub use crate::providers::openai_codex_responses::session::{
    clear_continuation, close_websocket_sessions, is_websocket_sse_fallback_active,
    record_request_stats, record_websocket_failure, record_websocket_sse_fallback,
    schedule_session_websocket_expiry, take_continuation_for,
};

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;

fn effective_idle_timeout_ms(request_timeout_ms: Option<u64>) -> u64 {
    if let Some(ms) = request_timeout_ms {
        return ms;
    }
    if let Ok(raw) = std::env::var("PRIME_STREAM_IDLE_TIMEOUT_SECS") {
        if let Ok(secs) = raw.trim().parse::<u64>() {
            if secs > 0 {
                return secs.saturating_mul(1_000);
            }
        }
    }
    DEFAULT_WEBSOCKET_IDLE_TIMEOUT_MS
}

/// Connect and per-frame stream idle deadlines matching the shared HTTP policy.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WebSocketDeadlines {
    pub connect: Duration,
    pub idle: Duration,
}

impl WebSocketDeadlines {
    pub(crate) fn from_timeout_ms(request_timeout_ms: Option<u64>) -> Self {
        let idle_ms = effective_idle_timeout_ms(request_timeout_ms);
        let connect_ms = request_timeout_ms.map_or(DEFAULT_WEBSOCKET_CONNECT_TIMEOUT_MS, |ms| {
            ms.min(DEFAULT_WEBSOCKET_CONNECT_TIMEOUT_MS)
        });
        Self {
            connect: Duration::from_millis(connect_ms),
            idle: Duration::from_millis(idle_ms),
        }
    }
}

impl Default for WebSocketDeadlines {
    fn default() -> Self {
        Self::from_timeout_ms(None)
    }
}

/// Command sent to a connection's worker task.
pub(crate) enum WorkerCommand {
    /// Send one `response.create` request; events flow over `events`.
    Send {
        body: String,
        events: mpsc::Sender<WorkerEvent>,
        /// This request's own abort signal. A reused connection outlives the request that opened
        /// it, so the worker races each read against the current request's token, never the
        /// opener's (which fires when that first request's stream is dropped).
        signal: Option<CancellationToken>,
        idle_timeout: Duration,
    },
    Close,
}

/// Events a worker forwards to the active request.
pub enum WorkerEvent {
    Event(Value),
    /// Terminal marker after the completion event (Ok) or an error (Err).
    Terminal(Result<(), CodexStreamError>),
}

pub struct ContinuationState {
    pub last_request_body: Value,
    pub last_response_id: String,
    pub last_response_items: Vec<Value>,
    /// Id of the connection whose server-side response state this chain is anchored to.
    pub connection_id: u64,
}

/// Debug counters.
#[derive(Debug, Clone, Default)]
pub struct WebSocketDebugStats {
    pub requests: u64,
    pub connections_created: u64,
    pub connections_reused: u64,
    pub cached_context_requests: u64,
    pub store_true_requests: u64,
    pub full_context_requests: u64,
    pub delta_requests: u64,
    pub last_input_items: u64,
    pub last_delta_input_items: Option<u64>,
    pub last_previous_response_id: Option<String>,
    pub websocket_failures: u64,
    pub sse_fallbacks: u64,
    pub websocket_fallback_active: Option<bool>,
    pub last_websocket_error: Option<String>,
}

fn next_connection_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::SeqCst)
}

/// Port of the TS runtime's (bun) WebSocket connect-failure surface, probe-verified against the TS
/// binary: every connect-phase failure is a plain `Error` whose message is `WebSocket connection to
/// '<url>' failed: <cause>` with the runtime's own cause texts.
fn bun_connect_failure(url: &str, error: &WsError) -> WebSocketTransportError {
    let cause = match error {
        WsError::Io(io) => {
            // tokio-tungstenite surfaces the rustls handshake failure as a plain io error, so on
            // wss URLs any socket failure after the refused connect maps to the runtime's
            // TLS-handshake text.
            if url.starts_with("wss://")
                && !matches!(
                    io.kind(),
                    std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::TimedOut
                )
            {
                "TLS handshake failed".to_string()
            } else {
                "Failed to connect".to_string()
            }
        }
        WsError::Tls(_) => "TLS handshake failed".to_string(),
        WsError::Http(_) => "Expected 101 status code".to_string(),
        // The runtime checks the status code before the HTTP shape, so a response the transport
        // rejects for its version or method carries the same non-101 text.
        WsError::Protocol(ProtocolError::WrongHttpVersion | ProtocolError::WrongHttpMethod) => {
            "Expected 101 status code".to_string()
        }
        WsError::Protocol(ProtocolError::SecWebSocketAcceptKeyMismatch) => {
            "Mismatch websocket accept header".to_string()
        }
        other => other.to_string(),
    };
    WebSocketTransportError::runtime(format!("WebSocket connection to '{url}' failed: {cause}"))
}

/// Port of the TS runtime's (bun) WebSocket read-failure surface, probe-verified against the TS
/// binary: every socket or frame failure surfaces as a close event composing `WebSocket closed
/// {code} {reason}`. Unprobed violations compose the runtime's protocol-error envelope with the
/// transport's own detail text.
fn bun_read_failure(error: &WsError) -> WebSocketTransportError {
    match error {
        // The transport's EOF-without-close-frame error is the same socket death the runtime
        // reports as the 1006 close event.
        WsError::Protocol(ProtocolError::ResetWithoutClosingHandshake) => {
            WebSocketTransportError::close(
                WEBSOCKET_CLOSE_CODE_ABNORMAL,
                WEBSOCKET_CONNECTION_ENDED_REASON,
            )
        }
        WsError::Capacity(CapacityError::MessageTooLong { .. }) => {
            WebSocketTransportError::close(WEBSOCKET_CLOSE_CODE_TOO_BIG, "")
        }
        WsError::Io(_)
        | WsError::ConnectionClosed
        | WsError::AlreadyClosed
        | WsError::WriteBufferFull(_)
        | WsError::Capacity(_) => WebSocketTransportError::close(
            WEBSOCKET_CLOSE_CODE_ABNORMAL,
            WEBSOCKET_CONNECTION_ENDED_REASON,
        ),
        WsError::Protocol(ProtocolError::NonZeroReservedBits) => {
            WebSocketTransportError::close(1011, "Compression not implemented yet")
        }
        WsError::Protocol(
            ProtocolError::InvalidOpcode(_)
            | ProtocolError::UnknownDataFrameType(_)
            | ProtocolError::UnknownControlFrameType(_),
        ) => WebSocketTransportError::close(
            WEBSOCKET_CLOSE_CODE_PROTOCOL,
            "Protocol error - unsupported control frame",
        ),
        WsError::Protocol(other) => WebSocketTransportError::close(
            WEBSOCKET_CLOSE_CODE_PROTOCOL,
            &format!("Protocol error - {other}"),
        ),
        other => WebSocketTransportError::close(
            WEBSOCKET_CLOSE_CODE_PROTOCOL,
            &format!("Protocol error - {other}"),
        ),
    }
}

async fn spawn_connection_worker(
    url: &str,
    headers: &[(String, String)],
    signal: Option<CancellationToken>,
    connect_timeout: Duration,
) -> Result<(mpsc::Sender<WorkerCommand>, u64), CodexStreamError> {
    let mut request = url.into_client_request().map_err(|error| {
        CodexStreamError::Transport(WebSocketTransportError::runtime(format!(
            "WebSocket connection to '{url}' failed: {error}"
        )))
    })?;
    for (name, value) in headers {
        let name = http::HeaderName::from_bytes(name.as_bytes()).map_err(|_| {
            CodexStreamError::Transport(WebSocketTransportError::runtime(format!(
                "WebSocket connection to '{url}' failed: Invalid WebSocket header {name}"
            )))
        })?;
        let value = http::HeaderValue::from_str(value).map_err(|_| {
            CodexStreamError::Transport(WebSocketTransportError::runtime(format!(
                "WebSocket connection to '{url}' failed: Invalid WebSocket header value"
            )))
        })?;
        request.headers_mut().insert(name, value);
    }

    if signal
        .as_ref()
        .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
    {
        return Err(CodexStreamError::Aborted);
    }

    let connect = tokio::time::timeout(
        connect_timeout,
        tokio_tungstenite::connect_async_tls_with_config(
            request,
            None,
            false,
            Some(crate::utils_inner::tls::websocket_connector()),
        ),
    );
    let timed = match signal.as_ref() {
        Some(signal) => {
            tokio::select! {
                () = signal.cancelled() => return Err(CodexStreamError::Aborted),
                result = connect => result,
            }
        }
        None => connect.await,
    };
    let Ok(connected) = timed else {
        return Err(CodexStreamError::Transport(
            WebSocketTransportError::runtime(format!(
                "WebSocket connection to '{url}' failed: timed out after {}ms",
                connect_timeout.as_millis()
            )),
        ));
    };
    let (stream, _response) =
        connected.map_err(|error| CodexStreamError::Transport(bun_connect_failure(url, &error)))?;

    let connection_id = next_connection_id();
    let (command_tx, command_rx) = mpsc::channel::<WorkerCommand>(4);
    tokio::spawn(connection_worker(stream, command_rx));
    Ok((command_tx, connection_id))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestEnd {
    Completed,
    FailedFrame,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameAction {
    Continue,
    Completed,
    Failed,
}

fn classify_json_event(event: &Value) -> FrameAction {
    match event.get("type").and_then(Value::as_str) {
        Some("error" | "response.failed") => FrameAction::Failed,
        Some("response.completed" | "response.done" | "response.incomplete") => {
            let status = event
                .get("response")
                .and_then(|response| response.get("status"))
                .and_then(Value::as_str);
            if matches!(status, Some("failed" | "cancelled")) {
                FrameAction::Failed
            } else {
                FrameAction::Completed
            }
        }
        _ => FrameAction::Continue,
    }
}

async fn forward_json_frame(
    text: String,
    events: &mpsc::Sender<WorkerEvent>,
) -> Result<FrameAction, CodexStreamError> {
    match serde_json::from_str::<Value>(&text) {
        Ok(event) => {
            let action = classify_json_event(&event);
            if events.send(WorkerEvent::Event(event)).await.is_err() {
                return Err(CodexStreamError::Transport(
                    WebSocketTransportError::runtime("WebSocket request cancelled"),
                ));
            }
            Ok(action)
        }
        // Port of `parseWebSocket`'s JSON failure: a non-transport protocol error,
        // thrown without SSE fallback.
        Err(error) => Err(CodexStreamError::Protocol(CodexProtocolError {
            message: format!("Invalid Codex WebSocket JSON: {error}"),
            payload: Some(Value::String(text)),
        })),
    }
}

/// The worker parks between requests so a session can reuse one connection.
async fn connection_worker(stream: WsStream, mut commands: mpsc::Receiver<WorkerCommand>) {
    let (mut sink, mut stream) = stream.split();
    loop {
        let Some(command) = commands.recv().await else {
            return;
        };
        match command {
            WorkerCommand::Close => {
                let _ = tokio::time::timeout(WEBSOCKET_CLOSE_TIMEOUT, sink.close()).await;
                return;
            }
            WorkerCommand::Send {
                body,
                events,
                signal,
                idle_timeout,
            } => {
                let send_future =
                    tokio::time::timeout(idle_timeout, sink.send(Message::Text(body.into())));
                let send_result = match signal.as_ref() {
                    Some(signal) => {
                        tokio::select! {
                            () = signal.cancelled() => {
                                let _ = events
                                    .send(WorkerEvent::Terminal(Err(CodexStreamError::Aborted)))
                                    .await;
                                let _ = tokio::time::timeout(WEBSOCKET_CLOSE_TIMEOUT, sink.close())
                                    .await;
                                return;
                            }
                            () = events.closed() => {
                                let _ = tokio::time::timeout(WEBSOCKET_CLOSE_TIMEOUT, sink.close())
                                    .await;
                                return;
                            }
                            result = send_future => result,
                        }
                    }
                    None => {
                        tokio::select! {
                            () = events.closed() => {
                                let _ = tokio::time::timeout(WEBSOCKET_CLOSE_TIMEOUT, sink.close())
                                    .await;
                                return;
                            }
                            result = send_future => result,
                        }
                    }
                };
                match send_result {
                    Err(_elapsed) => {
                        let _ = events
                            .send(WorkerEvent::Terminal(Err(CodexStreamError::Transport(
                                WebSocketTransportError::runtime(format!(
                                    "WebSocket send timed out after {}ms",
                                    idle_timeout.as_millis()
                                )),
                            ))))
                            .await;
                        let _ = tokio::time::timeout(WEBSOCKET_CLOSE_TIMEOUT, sink.close()).await;
                        return;
                    }
                    Ok(Err(_)) => {
                        // A dead socket surfaces through its close event (the TS runtime's send on
                        // a closed socket is a silent no-op; the close event carries the failure).
                        let _ = events
                            .send(WorkerEvent::Terminal(Err(CodexStreamError::Transport(
                                WebSocketTransportError::close(
                                    WEBSOCKET_CLOSE_CODE_ABNORMAL,
                                    WEBSOCKET_CONNECTION_ENDED_REASON,
                                ),
                            ))))
                            .await;
                        let _ = tokio::time::timeout(WEBSOCKET_CLOSE_TIMEOUT, sink.close()).await;
                        return;
                    }
                    Ok(Ok(())) => {}
                }
                match read_request_events(&mut stream, &events, signal.as_ref(), idle_timeout).await
                {
                    Ok(RequestEnd::Completed) => {
                        let _ = events.send(WorkerEvent::Terminal(Ok(()))).await;
                    }
                    Ok(RequestEnd::FailedFrame) => {
                        let _ = events.send(WorkerEvent::Terminal(Ok(()))).await;
                        let _ = tokio::time::timeout(WEBSOCKET_CLOSE_TIMEOUT, sink.close()).await;
                        return;
                    }
                    Err(error) => {
                        let _ = events.send(WorkerEvent::Terminal(Err(error))).await;
                        let _ = tokio::time::timeout(WEBSOCKET_CLOSE_TIMEOUT, sink.close()).await;
                        return;
                    }
                }
            }
        }
    }
}

/// Read one request's events until completion, close, or error.
async fn read_request_events(
    stream: &mut SplitStream<WsStream>,
    events: &mpsc::Sender<WorkerEvent>,
    signal: Option<&CancellationToken>,
    idle_timeout: Duration,
) -> Result<RequestEnd, CodexStreamError> {
    loop {
        if signal.is_some_and(tokio_util::sync::CancellationToken::is_cancelled) {
            return Err(CodexStreamError::Aborted);
        }
        let timed_next = tokio::time::timeout(idle_timeout, stream.next());
        let timed = match signal {
            Some(signal) => {
                tokio::select! {
                    () = signal.cancelled() => return Err(CodexStreamError::Aborted),
                    () = events.closed() => {
                        return Err(CodexStreamError::Transport(
                            WebSocketTransportError::runtime("WebSocket request cancelled"),
                        ));
                    }
                    result = timed_next => result,
                }
            }
            None => {
                tokio::select! {
                    () = events.closed() => {
                        return Err(CodexStreamError::Transport(
                            WebSocketTransportError::runtime("WebSocket request cancelled"),
                        ));
                    }
                    result = timed_next => result,
                }
            }
        };
        let Ok(message) = timed else {
            return Err(CodexStreamError::Transport(
                WebSocketTransportError::runtime(format!(
                    "WebSocket stream stalled for {}ms without receiving data",
                    idle_timeout.as_millis()
                )),
            ));
        };
        match message {
            // Peer EOF without a close frame: the runtime fires a close event with code 1006
            // ("Connection ended" in the TS runtime).
            None => {
                return Err(CodexStreamError::Transport(WebSocketTransportError::close(
                    WEBSOCKET_CLOSE_CODE_ABNORMAL,
                    WEBSOCKET_CONNECTION_ENDED_REASON,
                )));
            }
            Some(Ok(Message::Text(text))) => {
                match forward_json_frame(text.as_str().to_string(), events).await? {
                    FrameAction::Continue => {}
                    FrameAction::Completed => return Ok(RequestEnd::Completed),
                    FrameAction::Failed => return Ok(RequestEnd::FailedFrame),
                }
            }
            Some(Ok(Message::Binary(bytes))) => {
                // Codex events are JSON text; binary frames decode as UTF-8.
                let text = String::from_utf8_lossy(&bytes).into_owned();
                match forward_json_frame(text, events).await? {
                    FrameAction::Continue => {}
                    FrameAction::Completed => return Ok(RequestEnd::Completed),
                    FrameAction::Failed => return Ok(RequestEnd::FailedFrame),
                }
            }
            Some(Ok(Message::Close(close))) => {
                // A close frame without a status code surfaces as the runtime's 1005 close event
                // (probe-verified).
                let error = match close {
                    Some(frame) => {
                        WebSocketTransportError::close(u16::from(frame.code), frame.reason.as_str())
                    }
                    None => WebSocketTransportError::close(WEBSOCKET_CLOSE_CODE_STATUS, ""),
                };
                return Err(CodexStreamError::Transport(error));
            }
            Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_))) => {}
            Some(Err(error)) => {
                return Err(CodexStreamError::Transport(bun_read_failure(&error)));
            }
        }
    }
}

/// A session-acquired connection handle.
pub struct AcquiredConnection {
    worker: mpsc::Sender<WorkerCommand>,
    pub session_id: Option<String>,
    pub reused: bool,
    /// A cache entry backs this connection (continuation is possible).
    pub cached: bool,
    pub connection_id: u64,
}

impl AcquiredConnection {
    /// Send the `response.create` request and return the event channel.
    pub(crate) async fn send_request(
        &self,
        body: &Value,
        signal: Option<CancellationToken>,
        deadlines: WebSocketDeadlines,
    ) -> Result<mpsc::Receiver<WorkerEvent>, CodexStreamError> {
        if signal
            .as_ref()
            .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
        {
            return Err(CodexStreamError::Aborted);
        }
        let mut request = body.clone();
        request["type"] = Value::String("response.create".to_string());
        let (event_tx, event_rx) = mpsc::channel(64);
        self.worker
            .send(WorkerCommand::Send {
                body: request.to_string(),
                events: event_tx,
                signal,
                idle_timeout: deadlines.idle,
            })
            .await
            .map_err(|_| {
                // The worker (socket) is gone; in the TS the socket's close event would surface
                // with the 1006 close text.
                CodexStreamError::Transport(WebSocketTransportError::close(
                    WEBSOCKET_CLOSE_CODE_ABNORMAL,
                    WEBSOCKET_CONNECTION_ENDED_REASON,
                ))
            })?;
        Ok(event_rx)
    }

    /// Ask the worker to close the socket.
    pub async fn close(&self) {
        let _ = self.worker.send(WorkerCommand::Close).await;
    }
}

/// Reuse the session's idle connection when possible, otherwise open a fresh connection (cached per
/// session).
pub(crate) async fn acquire_websocket(
    url: &str,
    headers: &[(String, String)],
    session_id: Option<&str>,
    signal: Option<CancellationToken>,
    deadlines: WebSocketDeadlines,
) -> Result<AcquiredConnection, CodexStreamError> {
    let Some(session_id) = session_id else {
        // No session: uncached one-shot connection, closed after the request.
        let (worker, connection_id) =
            spawn_connection_worker(url, headers, signal, deadlines.connect).await?;
        return Ok(AcquiredConnection {
            worker,
            session_id: None,
            reused: false,
            cached: false,
            connection_id,
        });
    };

    let cached_worker = {
        let mut state = session_state().lock().ok();
        match state
            .as_mut()
            .and_then(|state| state.connections.get_mut(session_id))
        {
            Some(entry) if !entry.busy => {
                entry.busy = true;
                entry.expiry_generation += 1;
                Some((entry.worker.clone(), entry.connection_id))
            }
            _ => None,
        }
    };
    if let Some((worker, connection_id)) = cached_worker {
        return Ok(AcquiredConnection {
            worker,
            session_id: Some(session_id.to_string()),
            reused: true,
            cached: true,
            connection_id,
        });
    }

    // Fresh connection: cache it for the session unless an entry is busy.
    let entry_busy = session_state().lock().is_ok_and(|state| {
        state
            .connections
            .get(session_id)
            .is_some_and(|entry| entry.busy)
    });
    let (worker, connection_id) =
        spawn_connection_worker(url, headers, signal, deadlines.connect).await?;

    let cached = if entry_busy {
        false
    } else {
        let Ok(mut state) = session_state().lock() else {
            return Ok(AcquiredConnection {
                worker,
                session_id: Some(session_id.to_string()),
                reused: false,
                cached: false,
                connection_id,
            });
        };
        state.connections.insert(
            session_id.to_string(),
            CachedConnection {
                worker: worker.clone(),
                busy: true,
                continuation: None,
                expiry_generation: 0,
                connection_id,
            },
        );
        true
    };

    Ok(AcquiredConnection {
        worker,
        session_id: Some(session_id.to_string()),
        reused: false,
        cached,
        connection_id,
    })
}

pub async fn release_connection(
    connection: AcquiredConnection,
    keep: bool,
    continuation: Option<ContinuationState>,
) {
    let session_id = connection.session_id.clone();
    let Some(session_id) = session_id else {
        // Uncached connections always close after the request.
        connection.close().await;
        return;
    };
    if !keep {
        if let Ok(mut state) = session_state().lock() {
            if state
                .connections
                .get(&session_id)
                .is_some_and(|entry| entry.connection_id == connection.connection_id)
            {
                state.connections.remove(&session_id);
            }
        }
        connection.close().await;
        return;
    }
    let matched = match session_state().lock() {
        Ok(mut state) => match state.connections.get_mut(&session_id) {
            Some(entry) if entry.connection_id == connection.connection_id => {
                entry.busy = false;
                entry.continuation = continuation;
                true
            }
            _ => false,
        },
        Err(_) => false,
    };
    if matched {
        schedule_session_websocket_expiry(&session_id);
    } else {
        connection.close().await;
    }
}

/// Compute the continuation delta (input items beyond the cached baseline) for an
/// otherwise-identical request body.
pub fn get_cached_websocket_input_delta(
    body: &Value,
    continuation: &ContinuationState,
) -> Option<Vec<Value>> {
    let strip = |value: &Value| -> Value {
        let mut stripped = value.clone();
        if let Some(map) = stripped.as_object_mut() {
            map.remove("input");
            map.remove("previous_response_id");
        }
        stripped
    };
    if strip(body) != strip(&continuation.last_request_body) {
        return None;
    }
    let current_input = body.get("input").and_then(Value::as_array).cloned()?;
    let last_input = continuation
        .last_request_body
        .get("input")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut baseline = last_input;
    baseline.extend(continuation.last_response_items.iter().cloned());
    if current_input.len() < baseline.len() {
        return None;
    }
    let prefix = &current_input[..baseline.len()];
    if prefix != baseline.as_slice() {
        return None;
    }
    Some(current_input[baseline.len()..].to_vec())
}

pub fn build_cached_websocket_request_body(
    continuation: Option<&ContinuationState>,
    body: &Value,
    connection_id: u64,
) -> Value {
    let Some(continuation) = continuation else {
        return body.clone();
    };
    // Continuations are anchored to the connection that produced the response; a different socket
    // cannot resolve their previous_response_id.
    if continuation.connection_id != connection_id {
        return body.clone();
    }
    let delta = get_cached_websocket_input_delta(body, continuation);
    match delta {
        Some(delta) if !continuation.last_response_id.is_empty() => {
            let mut request = body.clone();
            request["previous_response_id"] = json!(continuation.last_response_id);
            request["input"] = Value::Array(delta);
            request
        }
        _ => body.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn continuation(last_body: Value, items: Vec<Value>) -> ContinuationState {
        ContinuationState {
            last_request_body: last_body,
            last_response_id: "resp_1".to_string(),
            last_response_items: items,
            connection_id: 42,
        }
    }

    #[test]
    fn computes_input_delta_for_matching_bodies() {
        let base = json!({ "model": "gpt", "input": [ { "type": "a" } ] });
        let items = vec![json!({ "type": "assistant_item" })];
        let cont = continuation(base.clone(), items);
        let next = json!({
            "model": "gpt",
            "input": [ { "type": "a" }, { "type": "assistant_item" }, { "type": "new" } ],
        });
        let request = build_cached_websocket_request_body(Some(&cont), &next, 42);
        assert_eq!(request["previous_response_id"], "resp_1");
        assert_eq!(request["input"], json!([{ "type": "new" }]));

        // A changed non-input field or a diverged input prefix sends the full body.
        let other_model =
            json!({ "model": "other", "input": [ { "type": "a" }, { "type": "b" } ] });
        let cont = continuation(base.clone(), vec![]);
        let request = build_cached_websocket_request_body(Some(&cont), &other_model, 42);
        assert!(request.get("previous_response_id").is_none());
        assert_eq!(request["input"].as_array().unwrap().len(), 2);
        let diverged = json!({ "model": "gpt", "input": [ { "type": "a" }, { "type": "y" } ] });
        let cont = continuation(base, vec![json!({ "type": "x" })]);
        let request = build_cached_websocket_request_body(Some(&cont), &diverged, 42);
        assert!(request.get("previous_response_id").is_none());
    }

    #[test]
    fn rejects_continuation_from_other_connection() {
        let base = json!({ "model": "gpt", "input": [] });
        let cont = continuation(base.clone(), vec![]);
        let request = build_cached_websocket_request_body(Some(&cont), &base, 7);
        assert!(request.get("previous_response_id").is_none());
    }
}

/// Raw-socket WebSocket mocks for the transport tests: one connection, one scripted wire sequence
/// per scenario, pinning the TS-binary-verified texts and the diagnostic error surface in-crate.
#[cfg(test)]
mod ws_wire_tests {
    use super::*;
    use crate::providers::openai_codex_responses::errors::{
        WebSocketTransportError, WEBSOCKET_CLOSE_CODE_ABNORMAL,
    };
    use base64::Engine as _;
    use sha1::Digest as _;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    const OP_TEXT: u8 = 0x1;
    const OP_CLOSE: u8 = 0x8;

    /// The scripted wire sequence the mock serves after the handshake request is read.
    enum MockAction {
        /// Answer the upgrade request with a plain HTTP error.
        RejectHttp(u16),
        /// Complete the 101 handshake with a wrong Sec-WebSocket-Accept.
        BadAcceptKey,
        /// Send a close frame with code + reason, then FIN.
        CloseCode { code: u16, reason: &'static str },
        /// Send a close frame with no status code, then FIN.
        CloseNoCode,
        /// Close the TCP connection without a close frame.
        Fin,
        /// Send a reserved data-opcode frame (0x3).
        ReservedDataOpcode,
        /// Send a reserved control-opcode frame (0xB).
        ReservedControlOpcode,
        /// Send a text frame with RSV1 set.
        RsvBits,
        /// Send a non-JSON text frame.
        InvalidJson,
    }

    async fn read_http_head(socket: &mut TcpStream) -> String {
        let mut buf: Vec<u8> = Vec::new();
        loop {
            let mut chunk = [0u8; 512];
            let read = socket.read(&mut chunk).await.expect("mock read");
            assert!(read > 0, "client closed before the request head");
            buf.extend_from_slice(&chunk[..read]);
            if buf.windows(4).any(|window| window == b"\r\n\r\n") {
                return String::from_utf8_lossy(&buf).to_string();
            }
        }
    }

    fn header_value(head: &str, name: &str) -> Option<String> {
        head.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.trim()
                .eq_ignore_ascii_case(name)
                .then(|| value.trim().to_string())
        })
    }

    fn ws_frame(opcode: u8, payload: &[u8]) -> Vec<u8> {
        let mut frame = vec![0x80 | opcode];
        assert!(payload.len() < 126, "mock frames are small");
        // The assert bounds the mock frame (< 126); the wire's small-frame length field is u8.
        #[allow(clippy::cast_possible_truncation)]
        frame.push(payload.len() as u8);
        frame.extend_from_slice(payload);
        frame
    }

    async fn spawn_ws_mock(action: MockAction) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("mock bind");
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("mock accept");
            let head = read_http_head(&mut socket).await;
            let key = header_value(&head, "sec-websocket-key").expect("upgrade key");
            if let MockAction::RejectHttp(status) = action {
                let reason = http::StatusCode::from_u16(status)
                    .ok()
                    .and_then(|status| status.canonical_reason())
                    .unwrap_or("Error");
                socket
                    .write_all(
                        format!("HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\n\r\n")
                            .as_bytes(),
                    )
                    .await
                    .expect("mock write");
                socket.shutdown().await.ok();
                return;
            }
            let accept = if matches!(action, MockAction::BadAcceptKey) {
                "aW52YWxpZA==".to_string()
            } else {
                base64::engine::general_purpose::STANDARD
                    .encode(sha1::Sha1::digest(format!("{key}{WS_GUID}").as_bytes()))
            };
            socket
                .write_all(
                    format!(
                        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
                    )
                    .as_bytes(),
                )
                .await
                .expect("mock write");
            // The client sends its response.create; give it time to arrive.
            tokio::time::sleep(Duration::from_millis(50)).await;
            match action {
                MockAction::CloseCode { code, reason } => {
                    let mut payload = code.to_be_bytes().to_vec();
                    payload.extend_from_slice(reason.as_bytes());
                    socket
                        .write_all(&ws_frame(OP_CLOSE, &payload))
                        .await
                        .unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::CloseNoCode => {
                    socket.write_all(&ws_frame(OP_CLOSE, &[])).await.unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::Fin => {
                    socket.shutdown().await.ok();
                }
                MockAction::ReservedDataOpcode => {
                    socket.write_all(&[0x83, 0x00]).await.unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::ReservedControlOpcode => {
                    socket.write_all(&[0x8B, 0x00]).await.unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::RsvBits => {
                    socket.write_all(&[0xC1, 0x00]).await.unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::InvalidJson => {
                    socket
                        .write_all(&ws_frame(OP_TEXT, b"not json"))
                        .await
                        .unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::RejectHttp(_) | MockAction::BadAcceptKey => {}
            }
            // Hold the socket so the failure reaches the client cleanly.
            tokio::time::sleep(Duration::from_millis(200)).await;
        });
        format!("ws://127.0.0.1:{port}/codex/responses")
    }

    /// Drive one acquire+send+read cycle and return the terminal transport error (the read loop
    /// surfaces it after the scripted wire sequence).
    async fn request_terminal_error(action: MockAction) -> CodexStreamError {
        let url = spawn_ws_mock(action).await;
        let deadlines = WebSocketDeadlines::default();
        let connection = acquire_websocket(&url, &[], None, None, deadlines)
            .await
            .expect("handshake succeeds");
        let mut events = connection
            .send_request(&serde_json::json!({ "model": "gpt" }), None, deadlines)
            .await
            .expect("request sent");
        loop {
            match events.recv().await.expect("worker stays alive") {
                WorkerEvent::Event(_) => {}
                WorkerEvent::Terminal(result) => return result.expect_err("scripted failure"),
            }
        }
    }

    /// Drive one acquire against a mock that fails before the handshake completes and return the
    /// connect-phase error.
    async fn acquire_connect_error(action: MockAction) -> WebSocketTransportError {
        let url = spawn_ws_mock(action).await;
        match acquire_websocket(&url, &[], None, None, WebSocketDeadlines::default()).await {
            Ok(_) => panic!("expected the connect phase to fail"),
            Err(CodexStreamError::Transport(error)) => error,
            Err(other) => panic!("expected a transport error, got {other}"),
        }
    }

    /// A closing or malformed server frame (reserved opcode, RSV bit) ends the request as a
    /// transport error carrying the close code the diagnostics record.
    #[tokio::test]
    async fn a_closing_or_malformed_frame_ends_the_request_with_its_close_code() {
        for (action, code) in [
            (
                MockAction::CloseCode {
                    code: WEBSOCKET_CLOSE_CODE_TOO_BIG,
                    reason: "",
                },
                1009,
            ),
            (
                MockAction::CloseCode {
                    code: 1011,
                    reason: "mock server reason",
                },
                1011,
            ),
            (MockAction::CloseNoCode, 1005),
            (MockAction::Fin, WEBSOCKET_CLOSE_CODE_ABNORMAL),
            (MockAction::ReservedDataOpcode, 1002),
            (MockAction::ReservedControlOpcode, 1002),
            (MockAction::RsvBits, 1011),
        ] {
            let error = request_terminal_error(action).await;
            let CodexStreamError::Transport(transport) = &error else {
                panic!("expected a transport error, got {error}");
            };
            assert_eq!(transport.close_code(), Some(code), "{transport}");
        }
    }

    /// A non-101 upgrade answer or a wrong `Sec-WebSocket-Accept` never opens the connection.
    #[tokio::test]
    async fn a_failed_handshake_never_connects() {
        for action in [
            MockAction::RejectHttp(401),
            MockAction::RejectHttp(500),
            MockAction::BadAcceptKey,
        ] {
            let error = acquire_connect_error(action).await;
            assert_eq!(error.close_code(), None, "{error}");
        }
    }

    /// An invalid JSON frame is a non-transport protocol error: thrown without the SSE fallback.
    #[tokio::test]
    async fn invalid_json_is_non_transport_error() {
        let error = request_terminal_error(MockAction::InvalidJson).await;
        assert!(error.is_non_transport_error(), "expected a protocol error");
        assert!(
            error
                .to_string()
                .starts_with("Invalid Codex WebSocket JSON: "),
            "unexpected text {error}"
        );
    }

    #[tokio::test]
    async fn binary_completion_releases_worker_for_reuse_and_api_error_retires_socket() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().unwrap().port();
        let (closed_tx, closed_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.expect("accept");
            let mut ws = tokio_tungstenite::accept_async(socket)
                .await
                .expect("ws upgrade");

            // Request 1 completes via a binary JSON terminal frame.
            let first = ws.next().await.expect("req 1").expect("frame 1");
            let first_json: Value =
                serde_json::from_str(first.to_text().expect("text")).expect("json");
            assert_eq!(first_json["model"], "turn-1");
            let done_bytes = serde_json::to_vec(&json!({
                "type": "response.completed",
                "response": { "id": "resp_bin", "status": "completed" }
            }))
            .unwrap();
            ws.send(Message::Binary(done_bytes.into()))
                .await
                .expect("send binary terminal");

            // Request 2 reuses the same socket, then receives an API error without a server close.
            let second = ws.next().await.expect("req 2").expect("frame 2");
            let second_json: Value =
                serde_json::from_str(second.to_text().expect("text")).expect("json");
            assert_eq!(second_json["model"], "turn-2");
            ws.send(Message::Text(
                json!({
                    "type": "error",
                    "code": "server_error",
                    "message": "boom"
                })
                .to_string()
                .into(),
            ))
            .await
            .expect("send error frame");

            // The worker must retire and close the failed socket rather than staying in read loop.
            while let Some(Ok(frame)) = ws.next().await {
                if matches!(frame, Message::Close(_)) {
                    break;
                }
            }
            let _ = closed_tx.send(());
        });

        let url = format!("ws://127.0.0.1:{port}/codex/responses");
        let session = format!("ws-binary-reuse-{}", std::process::id());
        let deadlines = WebSocketDeadlines::from_timeout_ms(Some(2_000));

        let conn1 = acquire_websocket(&url, &[], Some(&session), None, deadlines)
            .await
            .expect("acquire 1");
        let first_id = conn1.connection_id;
        let mut rx1 = conn1
            .send_request(&json!({ "model": "turn-1" }), None, deadlines)
            .await
            .expect("send 1");
        let mut saw_completed = false;
        while let Some(ev) = rx1.recv().await {
            match ev {
                WorkerEvent::Event(v) => {
                    if v["type"] == "response.completed" {
                        saw_completed = true;
                    }
                }
                WorkerEvent::Terminal(res) => {
                    res.expect("binary completion succeeds");
                    break;
                }
            }
        }
        assert!(saw_completed);
        release_connection(conn1, /*keep*/ true, None).await;

        let conn2 = acquire_websocket(&url, &[], Some(&session), None, deadlines)
            .await
            .expect("acquire 2");
        assert!(conn2.reused, "worker returned to command loop for reuse");
        assert_eq!(conn2.connection_id, first_id);
        let mut rx2 = conn2
            .send_request(&json!({ "model": "turn-2" }), None, deadlines)
            .await
            .expect("send 2");
        let first_ev = rx2.recv().await.expect("error frame");
        let WorkerEvent::Event(err_val) = first_ev else {
            panic!("expected error event");
        };
        assert_eq!(err_val["type"], "error");
        drop(rx2);
        release_connection(conn2, /*keep*/ false, None).await;

        tokio::time::timeout(Duration::from_secs(2), closed_rx)
            .await
            .expect("worker closed socket promptly after API error")
            .expect("server observed close");
        server.await.expect("server task");
        close_websocket_sessions(Some(&session));
    }

    #[tokio::test]
    async fn connect_and_stream_idle_deadlines_bound_stalled_sockets() {
        let deadlines = WebSocketDeadlines::from_timeout_ms(Some(40));

        // 1. Stalled WebSocket upgrade handshake hits the connect deadline.
        let stalled_accept = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let stalled_port = stalled_accept.local_addr().unwrap().port();
        let hold_accept = tokio::spawn(async move {
            let (_socket, _) = stalled_accept.accept().await.expect("accept");
            tokio::time::sleep(Duration::from_millis(250)).await;
        });
        let stalled_url = format!("ws://127.0.0.1:{stalled_port}/codex/responses");
        let connect_err = acquire_websocket(&stalled_url, &[], None, None, deadlines)
            .await
            .err()
            .expect("stalled handshake must time out");
        assert!(
            matches!(connect_err, CodexStreamError::Transport(_)),
            "expected transport error for fallback, got {connect_err}"
        );
        hold_accept.abort();

        // 2. Upgraded WebSocket that stalls without sending frames hits the idle deadline.
        let stalled_stream = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let stream_port = stalled_stream.local_addr().unwrap().port();
        let hold_stream = tokio::spawn(async move {
            let (socket, _) = stalled_stream.accept().await.expect("accept");
            let mut ws = tokio_tungstenite::accept_async(socket)
                .await
                .expect("upgrade");
            let _ = ws.next().await;
            tokio::time::sleep(Duration::from_millis(250)).await;
        });
        let stream_url = format!("ws://127.0.0.1:{stream_port}/codex/responses");
        let conn = acquire_websocket(
            &stream_url,
            &[],
            None,
            None,
            WebSocketDeadlines::from_timeout_ms(Some(1_000)),
        )
        .await
        .expect("handshake succeeds");
        let mut events = conn
            .send_request(&json!({ "model": "gpt" }), None, deadlines)
            .await
            .expect("send succeeds");
        let terminal = events.recv().await.expect("idle timeout terminal");
        let WorkerEvent::Terminal(Err(CodexStreamError::Transport(transport_err))) = terminal
        else {
            panic!("expected transport timeout error");
        };
        assert!(
            transport_err.message().contains("stalled"),
            "unexpected message: {transport_err}"
        );
        hold_stream.abort();
    }
}
