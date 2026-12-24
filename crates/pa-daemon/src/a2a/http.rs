//! Every route but the agent card needs a client's bearer token. `Origin` is
//! refused (no browser client, no CORS), and `Host` is validated on every
//! bind before routing or reflecting into the agent card.

use std::collections::{BTreeMap, HashMap};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;

use futures::StreamExt as _;
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt as _, Full, Limited, StreamBody};
use hyper::body::{Bytes, Frame, Incoming};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{json, Value};
use tokio::sync::broadcast;

use super::jsonrpc::{self, A2aError};
use super::server::{Reply, Server};
use super::types::{StreamResponse, Task};

pub(crate) const INPUT_MODE: &str = "text/plain";
pub(crate) const OUTPUT_MODE: &str = "text/markdown";
const CARD_PATH: &str = "/.well-known/agent-card.json";
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

type Body = BoxBody<Bytes, std::io::Error>;

/// Serve forever; a failed accept backs off and retries.
pub(crate) async fn serve(
    listener: tokio::net::TcpListener,
    server: Arc<Server>,
    clients: Clients,
    product_version: String,
    public_url: Option<String>,
) -> anyhow::Result<()> {
    let listen_addr = listener.local_addr()?;
    let loopback = listen_addr.ip().is_loopback();
    let public_authority = public_url.as_deref().map(|url| {
        let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
        rest.split(['/', '?', '#'])
            .next()
            .unwrap_or_default()
            .to_string()
    });
    let gate = Arc::new(Gate {
        clients,
        loopback,
        product_version,
        public_url,
        public_authority,
    });
    loop {
        let tcp = match listener.accept().await {
            Ok((tcp, _)) => tcp,
            Err(error) => {
                // Out of descriptors and the like: back off instead of
                // spinning, the server recovers when sockets free up.
                eprintln!("a2a: accept failed: {error}");
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                continue;
            }
        };
        let local_addr = tcp.local_addr().unwrap_or(listen_addr);
        let server = Arc::clone(&server);
        let gate = Arc::clone(&gate);
        tokio::spawn(async move {
            let service = hyper::service::service_fn(move |request| {
                handle(request, Arc::clone(&server), Arc::clone(&gate), local_addr)
            });
            // The timer enables hyper's header-read timeout, so a peer that
            // never finishes its request head cannot hold the connection.
            if let Err(error) = hyper::server::conn::http1::Builder::new()
                .timer(hyper_util::rt::TokioTimer::new())
                .serve_connection(hyper_util::rt::TokioIo::new(tcp), service)
                .await
            {
                eprintln!("a2a: connection error: {error}");
            }
        });
    }
}

/// The accepted bearer tokens by SHA-256 digest, each naming its client:
/// a lookup by digest leaks nothing about a token through timing.
pub(crate) struct Clients(HashMap<[u8; 32], String>);

impl Clients {
    /// Refuses an empty set, an empty token, and a token two clients share
    /// (it could not name one client).
    pub(crate) fn new(tokens: &BTreeMap<String, String>) -> anyhow::Result<Self> {
        anyhow::ensure!(!tokens.is_empty(), "no A2A clients are configured");
        let mut clients = HashMap::new();
        for (client, token) in tokens {
            anyhow::ensure!(
                !token.trim().is_empty(),
                "the A2A client {client:?} has an empty token"
            );
            if let Some(other) = clients.insert(digest(token.trim()), client.clone()) {
                anyhow::bail!("the A2A clients {other:?} and {client:?} share a token");
            }
        }
        Ok(Self(clients))
    }

    /// The client an `Authorization` header authenticates.
    fn authenticate(&self, authorization: &str) -> Option<&str> {
        let (scheme, token) = authorization.split_once(' ')?;
        if !scheme.eq_ignore_ascii_case("bearer") {
            return None;
        }
        self.0.get(&digest(token.trim())).map(String::as_str)
    }
}

struct Gate {
    clients: Clients,
    loopback: bool,
    product_version: String,
    /// The public URL of a TLS front (`--a2a-public-url`), and its
    /// authority: the one non-loopback `Host` a loopback bind accepts.
    public_url: Option<String>,
    public_authority: Option<String>,
}

async fn handle(
    request: Request<Incoming>,
    server: Arc<Server>,
    gate: Arc<Gate>,
    local_addr: SocketAddr,
) -> Result<Response<Body>, hyper::Error> {
    let headers = request.headers();
    let header = |name: hyper::header::HeaderName| {
        headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_string()
    };
    let host_count = headers.get_all(hyper::header::HOST).iter().count();
    let host = header(hyper::header::HOST);
    if headers.contains_key(hyper::header::ORIGIN)
        || !host_allowed(&gate, local_addr, host_count, &host)
    {
        return Ok(plain(StatusCode::FORBIDDEN, "forbidden"));
    }
    if request.method() == Method::GET && request.uri().path() == CARD_PATH {
        let url = gate
            .public_url
            .clone()
            .unwrap_or_else(|| format!("http://{host}/"));
        return Ok(card_response(
            &url,
            &gate.product_version,
            &header(hyper::header::IF_NONE_MATCH),
        ));
    }
    let Some(client) = gate
        .clients
        .authenticate(&header(hyper::header::AUTHORIZATION))
    else {
        let mut response = plain(StatusCode::UNAUTHORIZED, "unauthorized");
        response.headers_mut().insert(
            "www-authenticate",
            hyper::header::HeaderValue::from_static("Bearer"),
        );
        return Ok(response);
    };
    if request.method() != Method::POST || request.uri().path() != "/" {
        return Ok(plain(StatusCode::NOT_FOUND, "not found"));
    }
    let content_type = header(hyper::header::CONTENT_TYPE);
    let version = Some(header(hyper::header::HeaderName::from_static(
        "a2a-version",
    )))
    .filter(|version| !version.is_empty())
    .or_else(|| {
        request.uri().query().and_then(|query| {
            query
                .split('&')
                .find_map(|pair| pair.strip_prefix("A2A-Version="))
                .map(str::to_string)
        })
    })
    .unwrap_or_default();
    let Ok(body) = Limited::new(request.into_body(), MAX_BODY_BYTES)
        .collect()
        .await
    else {
        return Ok(plain(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request body too large",
        ));
    };
    let Ok(body) = serde_json::from_slice::<Value>(&body.to_bytes()) else {
        return Ok(json_response(&jsonrpc::error_response(
            &Value::Null,
            jsonrpc::PARSE_ERROR,
            "Invalid JSON payload",
            None,
        )));
    };
    let request = match jsonrpc::parse_request(&body) {
        Ok(request) => request,
        Err(reply) => return Ok(json_response(&reply)),
    };
    let media_type = content_type.split(';').next().unwrap_or_default().trim();
    if !media_type.eq_ignore_ascii_case("application/json") {
        return Ok(json_response(&jsonrpc::a2a_error(
            &request.id,
            A2aError::ContentTypeNotSupported,
            Some(json!({ "supported": "application/json" })),
        )));
    }
    // A missing version means 0.3, which is not served.
    let mut parts = version.split('.');
    if (parts.next(), parts.next()) != (Some("1"), Some("0")) {
        return Ok(json_response(&jsonrpc::a2a_error(
            &request.id,
            A2aError::VersionNotSupported,
            Some(json!({ "supported": "1.0" })),
        )));
    }
    Ok(match server.dispatch(request, client).await {
        Reply::Json(reply) => json_response(&reply),
        Reply::Stream(id, first, frames) => Response::builder()
            .header("content-type", "text/event-stream")
            .header("cache-control", "no-cache")
            .body(sse_body(id, &first, frames))
            .expect("static response"),
    })
}

/// The SSE body: the first frame, then the live frames until the terminal
/// status. A subscriber that fell too far behind gets one error frame
/// instead of a clean end, so a cut stream never reads as finished.
fn sse_body(id: Value, first: &Task, frames: broadcast::Receiver<StreamResponse>) -> Body {
    let first = sse_line(&jsonrpc::response(&id, &json!({ "task": first })));
    let live = futures::stream::unfold(Some(frames), move |frames| {
        let id = id.clone();
        async move {
            let mut frames = frames?;
            let (envelope, next) = match frames.recv().await {
                Ok(frame) => {
                    let terminal = matches!(&frame, StreamResponse::StatusUpdate(update) if update.status.state.is_terminal());
                    (
                        jsonrpc::response(&id, &to_json(&frame)),
                        (!terminal).then_some(frames),
                    )
                }
                Err(broadcast::error::RecvError::Lagged(_)) => (
                    jsonrpc::error_response(
                        &id,
                        jsonrpc::INTERNAL_ERROR,
                        "the stream fell behind and was closed; read the task with GetTask",
                        None,
                    ),
                    None,
                ),
                Err(broadcast::error::RecvError::Closed) => return None,
            };
            Some((Ok(Frame::data(sse_line(&envelope))), next))
        }
    });
    http_body_util::BodyExt::boxed(StreamBody::new(
        futures::stream::once(std::future::ready(Ok(Frame::data(first)))).chain(live),
    ))
}

fn sse_line(envelope: &Value) -> Bytes {
    format!("data: {envelope}\n\n").into()
}

fn to_json(frame: &StreamResponse) -> Value {
    serde_json::to_value(frame).expect("wire types serialize")
}

fn canonical_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(_) => ip,
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(IpAddr::V6(v6), IpAddr::V4),
    }
}

fn is_valid_dns_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 253
        && name.split('.').all(|label| {
            !label.is_empty()
                && label.len() <= 63
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        })
}

/// Parse a strict HTTP `Host` authority (`host` or `host:port`) rejecting
/// userinfo, path/query/fragment delimiters, whitespace, and malformed ports.
fn parse_host_authority(host: &str) -> Option<(&str, Option<u16>)> {
    if host.is_empty()
        || host.bytes().any(|byte| {
            byte.is_ascii_control()
                || byte.is_ascii_whitespace()
                || matches!(byte, b'/' | b'\\' | b'?' | b'#' | b'@' | b'%')
        })
    {
        return None;
    }
    let (name, port_str, bracketed) = if let Some(rest) = host.strip_prefix('[') {
        let (name, tail) = rest.split_once(']')?;
        let port_str = if tail.is_empty() {
            None
        } else {
            Some(tail.strip_prefix(':')?)
        };
        (name, port_str, true)
    } else {
        let (name, port_str) = match host.rsplit_once(':') {
            Some((name, port)) => (name, Some(port)),
            None => (host, None),
        };
        if name.contains(':') {
            return None;
        }
        (name, port_str, false)
    };
    let port = match port_str {
        None => None,
        Some(raw) => {
            if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            let parsed = raw.parse::<u16>().ok()?;
            if parsed == 0 {
                return None;
            }
            Some(parsed)
        }
    };
    if bracketed {
        name.parse::<Ipv6Addr>().ok()?;
    } else if name.parse::<Ipv4Addr>().is_err() && !is_valid_dns_name(name) {
        return None;
    }
    Some((name, port))
}

fn host_allowed(gate: &Gate, local_addr: SocketAddr, host_count: usize, host: &str) -> bool {
    if host_count != 1 {
        return false;
    }
    let Some((authority_host, authority_port)) = parse_host_authority(host) else {
        return false;
    };
    if let Some(public_authority) = gate
        .public_authority
        .as_deref()
        .filter(|authority| !authority.is_empty())
    {
        return public_authority.eq_ignore_ascii_case(host)
            || (gate.loopback && is_loopback_host(host));
    }
    if gate.loopback {
        return is_loopback_host(host);
    }
    let Ok(host_ip) = authority_host.parse::<IpAddr>() else {
        return false;
    };
    canonical_ip(host_ip) == canonical_ip(local_addr.ip())
        && authority_port.unwrap_or(80) == local_addr.port()
}

/// Whether a `Host` header names this machine: a loopback name or address,
/// optionally with a numeric port.
fn is_loopback_host(host: &str) -> bool {
    let Some((name, _port)) = parse_host_authority(host) else {
        return false;
    };
    name.eq_ignore_ascii_case("localhost")
        || name.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn digest(value: &str) -> [u8; 32] {
    use sha2::{Digest as _, Sha256};
    Sha256::digest(value.as_bytes()).into()
}

fn agent_card(url: &str, product_version: &str) -> Value {
    json!({
        "name": "Prime Agent",
        "description": "A general-purpose coding and research agent driven over A2A.",
        "supportedInterfaces": [{
            "url": url,
            "protocolBinding": "JSONRPC",
            "protocolVersion": "1.0",
        }],
        "version": product_version,
        "capabilities": {
            "streaming": true,
            "pushNotifications": false,
            "extendedAgentCard": false,
        },
        "securitySchemes": {
            "bearer": { "httpAuthSecurityScheme": { "scheme": "Bearer" } },
        },
        "securityRequirements": [{ "schemes": { "bearer": { "list": [] } } }],
        "defaultInputModes": [INPUT_MODE],
        "defaultOutputModes": [OUTPUT_MODE],
        "skills": [{
            "id": "prime-agent",
            "name": "Prime Agent",
            "description": "Conversation, tool use, and multi-step coding and research tasks.",
            "tags": ["agent", "coding"],
        }],
    })
}

fn card_response(url: &str, product_version: &str, if_none_match: &str) -> Response<Body> {
    let body = agent_card(url, product_version).to_string();
    let hash = u64::from_be_bytes(digest(&body)[..8].try_into().expect("eight bytes"));
    let etag = format!("\"{hash:016x}\"");
    let response = Response::builder()
        .header("etag", &etag)
        .header("vary", "host");
    if if_none_match == etag {
        return response
            .status(StatusCode::NOT_MODIFIED)
            .body(full(""))
            .expect("static response");
    }
    response
        .header("content-type", "application/json")
        .header("cache-control", "max-age=300")
        .body(full(body))
        .expect("static response")
}

fn full(body: impl Into<Bytes>) -> Body {
    Full::new(body.into())
        .map_err(|never| match never {})
        .boxed()
}

fn plain(status: StatusCode, text: &'static str) -> Response<Body> {
    Response::builder()
        .status(status)
        .header("content-type", "text/plain")
        .body(full(text))
        .expect("static response")
}

fn json_response(envelope: &Value) -> Response<Body> {
    Response::builder()
        .header("content-type", "application/json")
        .body(full(envelope.to_string()))
        .expect("static response")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_token_authenticates_its_own_client() {
        let tokens = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
            pairs
                .iter()
                .map(|(client, token)| ((*client).to_string(), (*token).to_string()))
                .collect()
        };
        let clients = Clients::new(&tokens(&[("alice", "a-token"), ("bob", "b-token")])).unwrap();
        assert_eq!(clients.authenticate("Bearer a-token"), Some("alice"));
        assert_eq!(clients.authenticate("Bearer b-token"), Some("bob"));
        for header in ["Bearer c-token", "Basic a-token", "Bearer ", ""] {
            assert_eq!(clients.authenticate(header), None, "{header}");
        }
        for refused in [
            tokens(&[]),
            tokens(&[("alice", " ")]),
            tokens(&[("alice", "same"), ("bob", "same")]),
        ] {
            assert!(Clients::new(&refused).is_err(), "{refused:?}");
        }
    }

    #[test]
    fn the_host_gate_accepts_only_loopback_names() {
        for host in [
            "localhost:7800",
            "LocalHost",
            "127.0.0.1:7800",
            "127.9.9.9",
            "[::1]:7800",
            "[::1]",
        ] {
            assert!(is_loopback_host(host), "{host}");
        }
        for host in [
            "",
            "evil.example:7800",
            "192.168.1.4:7800",
            "0.0.0.0:7800",
            "[::2]:1",
            "[::1]@evil.example",
            "localhost:80@evil.example",
            "[::1]x",
        ] {
            assert!(!is_loopback_host(host), "{host}");
        }
    }

    #[test]
    fn non_loopback_host_gate_rejects_unvalidated_authorities() {
        let clients =
            Clients::new(&BTreeMap::from([("c".to_string(), "tok".to_string())])).unwrap();
        let gate = Gate {
            clients,
            loopback: false,
            product_version: "1.0.0".to_string(),
            public_url: None,
            public_authority: None,
        };
        let bound_v4: SocketAddr = "192.168.1.4:7800".parse().unwrap();
        assert!(host_allowed(&gate, bound_v4, 1, "192.168.1.4:7800"));
        for rejected in [
            "",
            "evil.example:7800",
            "192.168.1.4",
            "192.168.1.4:9999",
            "192.168.1.9:7800",
            "192.168.1.4:7800/evil",
            "192.168.1.4:7800?x=1",
            "192.168.1.4:7800#frag",
            "user@192.168.1.4:7800",
            "192.168.1.4:7800 evil",
        ] {
            assert!(
                !host_allowed(&gate, bound_v4, 1, rejected),
                "must reject {rejected:?}"
            );
        }
        // Duplicate or missing Host header counts are rejected even with matching text.
        assert!(!host_allowed(&gate, bound_v4, 0, "192.168.1.4:7800"));
        assert!(!host_allowed(&gate, bound_v4, 2, "192.168.1.4:7800"));

        let bound_v6: SocketAddr = "[fd00::1]:7800".parse().unwrap();
        assert!(host_allowed(&gate, bound_v6, 1, "[fd00::1]:7800"));
        assert!(!host_allowed(&gate, bound_v6, 1, "[fd00::2]:7800"));

        // With `--a2a-public-url` on a non-loopback bind, only the configured public authority passes.
        let public_clients =
            Clients::new(&BTreeMap::from([("c".to_string(), "tok".to_string())])).unwrap();
        let public_gate = Gate {
            clients: public_clients,
            loopback: false,
            product_version: "1.0.0".to_string(),
            public_url: Some("https://agent.example.com:8443/a2a".to_string()),
            public_authority: Some("agent.example.com:8443".to_string()),
        };
        assert!(host_allowed(
            &public_gate,
            bound_v4,
            1,
            "AGENT.EXAMPLE.COM:8443"
        ));
        assert!(!host_allowed(
            &public_gate,
            bound_v4,
            1,
            "192.168.1.4:7800"
        ));
        assert!(!host_allowed(
            &public_gate,
            bound_v4,
            1,
            "evil.example:8443"
        ));
    }
}
