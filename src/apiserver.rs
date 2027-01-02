//! An OpenAI-compatible server that lets other programs use the Nightperch Engine. Off unless turned on.
//!
//! It is a gatekeeper in front of the engine, not a second engine. The engine stays on loopback behind its
//! own token; this server asks callers for a key of its own and passes on only the OpenAI routes, so the
//! engine's management API (downloads, deletion, settings) is never reachable through it. The engine loads
//! whichever model a request names, so nothing else is needed here.
use crate::engine;
use futures::TryStreamExt;
use http_body_util::{combinators::UnsyncBoxBody, BodyExt, Full, Limited, StreamBody};
use hyper::body::{Bytes, Frame, Incoming};
use hyper::header::{AUTHORIZATION, CONTENT_TYPE};
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use ring::rand::SecureRandom;
use serde::{Deserialize, Serialize};
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{oneshot, Semaphore};

pub const DEFAULT_PORT: u16 = 11500;
/// A request may name this instead of a model, and gets whichever is chosen in Nightperch.
const OUR_CHOICE: &str = "nightperch";
static CHOICE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// The app says which engine model is chosen.
pub fn set_choice(model: &str) {
    let mut choice = CHOICE.lock().unwrap_or_else(|p| p.into_inner());
    if *choice != model {
        *choice = model.to_string();
    }
}

/// The body with the chosen model written in where the request left the choice to us.
/// `Err` when it did and nothing is chosen.
fn name_model(body: Bytes, choice: &str) -> Result<Bytes, ()> {
    // cheap to rule out: the name has to appear somewhere
    if !body.windows(OUR_CHOICE.len()).any(|w| w == OUR_CHOICE.as_bytes()) {
        return Ok(body);
    }
    let Ok(mut request) = serde_json::from_slice::<serde_json::Value>(&body) else { return Ok(body) };
    if request["model"] != OUR_CHOICE {
        return Ok(body);
    }
    if choice.is_empty() {
        return Err(());
    }
    request["model"] = choice.into();
    Ok(serde_json::to_vec(&request).map(Bytes::from).unwrap_or(body))
}
/// Images arrive inside the request, so it can be large.
const MAX_BODY: usize = 32 * 1024 * 1024;
const MAX_CONNECTIONS: usize = 32;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub enabled: bool,
    /// Listen on every network interface, not only for programs on this PC.
    pub network: bool,
    pub port: u16,
    #[serde(with = "crate::secret::field")]
    pub key: String,
}

impl Default for Config {
    fn default() -> Self {
        Config { enabled: false, network: false, port: DEFAULT_PORT, key: String::new() }
    }
}

/// A key long and random enough to stand up to guessing.
pub fn new_key() -> String {
    let mut bytes = [0u8; 24];
    ring::rand::SystemRandom::new().fill(&mut bytes).expect("the system's random number generator");
    format!("np-{}", bytes.iter().map(|b| format!("{b:02x}")).collect::<String>())
}

/// A running server; dropping it stops it and closes its connections.
pub struct Server {
    stop: Option<oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub addr: SocketAddr,
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        // waits for the port to be free, so that a restart on it succeeds
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Listen as `config` says. The server has a thread of its own, apart from the window's work.
pub fn start(config: &Config) -> Result<Server, String> {
    if config.key.len() < 16 {
        return Err("The server needs an API key.".into());
    }
    let ip = if config.network { Ipv4Addr::UNSPECIFIED } else { Ipv4Addr::LOCALHOST };
    let listener = TcpListener::bind((ip, config.port))
        .and_then(|l| l.set_nonblocking(true).map(|()| l))
        .map_err(|e| format!("Port {} can't be used: {e}", config.port))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?;
    let (stop, stopped) = oneshot::channel();
    let key: Arc<str> = config.key.as_str().into();
    let thread = std::thread::spawn(move || {
        runtime.block_on(async {
            tokio::select! {
                () = accept(listener, key) => {}
                _ = stopped => {}
            }
        });
    });
    Ok(Server { stop: Some(stop), thread: Some(thread), addr })
}

async fn accept(listener: TcpListener, key: Arc<str>) {
    let Ok(listener) = tokio::net::TcpListener::from_std(listener) else { return };
    let slots = Arc::new(Semaphore::new(MAX_CONNECTIONS));
    let client = reqwest::Client::new();
    loop {
        let Ok(slot) = slots.clone().acquire_owned().await else { return };
        let Ok((stream, _)) = listener.accept().await else {
            tokio::time::sleep(Duration::from_millis(100)).await;
            continue;
        };
        let (key, client) = (key.clone(), client.clone());
        tokio::spawn(async move {
            let service = hyper::service::service_fn(move |request| handle(request, key.clone(), client.clone()));
            let _ = hyper::server::conn::http1::Builder::new()
                .timer(TokioTimer::new())
                .header_read_timeout(Duration::from_secs(15))
                .serve_connection(TokioIo::new(stream), service)
                .await;
            drop(slot);
        });
    }
}

type Body = UnsyncBoxBody<Bytes, std::io::Error>;

fn full(status: StatusCode, content_type: &str, body: impl Into<Bytes>) -> Response<Body> {
    let body = Full::new(body.into()).map_err(|never| match never {}).boxed_unsync();
    let mut response = Response::new(body);
    *response.status_mut() = status;
    if let Ok(value) = content_type.parse() {
        response.headers_mut().insert(CONTENT_TYPE, value);
    }
    response
}

/// Errors in the shape OpenAI clients expect.
fn error(status: StatusCode, message: &str) -> Response<Body> {
    let body = serde_json::json!({"error": {"message": message, "type": "invalid_request_error"}});
    full(status, "application/json", body.to_string())
}

/// Compares in the same time wherever the two differ.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |diff, (x, y)| diff | (x ^ y)) == 0
}

fn allowed(method: &Method, path: &str) -> bool {
    matches!(
        (method, path),
        (&Method::GET, "/v1/models") | (&Method::POST, "/v1/chat/completions") | (&Method::POST, "/v1/responses")
    )
}

async fn handle(
    request: Request<Incoming>,
    key: Arc<str>,
    client: reqwest::Client,
) -> Result<Response<Body>, std::convert::Infallible> {
    let given = request.headers().get(AUTHORIZATION).and_then(|v| v.as_bytes().strip_prefix(b"Bearer "));
    if !given.is_some_and(|g| same(g, key.as_bytes())) {
        return Ok(error(StatusCode::UNAUTHORIZED, "Missing or wrong API key."));
    }
    let (method, path) = (request.method().clone(), request.uri().path().to_string());
    if !allowed(&method, &path) {
        return Ok(error(StatusCode::NOT_FOUND, "Only /v1/models, /v1/chat/completions and /v1/responses are served."));
    }
    let body = tokio::time::timeout(Duration::from_secs(60), Limited::new(request.into_body(), MAX_BODY).collect());
    let Ok(Ok(body)) = body.await else {
        return Ok(error(StatusCode::PAYLOAD_TOO_LARGE, "The request is too large or arrived too slowly."));
    };
    let Some(engine) = engine::current() else {
        return Ok(error(StatusCode::SERVICE_UNAVAILABLE, "The Nightperch Engine is still starting."));
    };
    let choice = CHOICE.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let Ok(body) = name_model(body.to_bytes(), &choice) else {
        return Ok(error(StatusCode::SERVICE_UNAVAILABLE, "No Nightperch Engine model is chosen on the PC."));
    };
    let mut forward = client
        .request(method, format!("http://127.0.0.1:{}{path}", engine.port))
        .bearer_auth(&engine.token)
        .body(body);
    if path != "/v1/models" {
        forward = forward.header(CONTENT_TYPE, "application/json");
    }
    let Ok(answer) = forward.send().await else {
        return Ok(error(StatusCode::BAD_GATEWAY, "The Nightperch Engine did not answer."));
    };
    let status = answer.status();
    let content_type = answer.headers().get(CONTENT_TYPE).cloned();
    // passed on as it arrives, so that streamed replies stay streamed
    let stream = answer.bytes_stream().map_ok(Frame::data).map_err(std::io::Error::other);
    let mut response = Response::new(StreamBody::new(stream).boxed_unsync());
    *response.status_mut() = status;
    if let Some(value) = content_type {
        response.headers_mut().insert(CONTENT_TYPE, value);
    }
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn our_choice_stands_in_for_a_model() {
        let ask = |m: &str| Bytes::from(format!(r#"{{"model":"{m}","messages":[]}}"#));
        let named = name_model(ask("nightperch"), "org/model").unwrap();
        assert!(String::from_utf8_lossy(&named).contains(r#""model":"org/model""#));
        assert_eq!(name_model(ask("other"), "org/model").unwrap(), ask("other"));
        assert!(name_model(ask("nightperch"), "").is_err());
    }

    fn status(addr: SocketAddr, request: &str) -> String {
        use std::io::{Read, Write};
        let mut stream = std::net::TcpStream::connect(addr).unwrap();
        write!(stream, "{request}\r\nhost: localhost\r\nconnection: close\r\n\r\n").unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        answer.lines().next().unwrap_or_default().to_string()
    }

    #[test]
    fn needs_the_key_and_serves_only_the_openai_routes() {
        let key = new_key();
        // port 0: any free one
        let server = start(&Config { enabled: true, network: false, port: 0, key: key.clone() }).unwrap();
        let auth = format!("authorization: Bearer {key}");
        assert!(server.addr.ip().is_loopback());
        assert!(status(server.addr, "GET /v1/models HTTP/1.1").contains("401"));
        assert!(status(server.addr, "GET /v1/models HTTP/1.1\r\nauthorization: Bearer nope").contains("401"));
        for path in ["/api/v1/instances", "/api/v1/local-models", "/v1/models/../../api/v1/instances", "/"] {
            assert!(status(server.addr, &format!("GET {path} HTTP/1.1\r\n{auth}")).contains("404"), "{path}");
        }
        // let through, to an engine that is not running
        assert!(status(server.addr, &format!("GET /v1/models HTTP/1.1\r\n{auth}")).contains("503"));
    }

    #[test]
    fn refuses_to_start_without_a_key() {
        assert!(start(&Config { enabled: true, port: 0, ..Config::default() }).is_err());
    }
}
