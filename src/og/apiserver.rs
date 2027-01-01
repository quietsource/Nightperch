//! Loopback-only local REST API + MCP (Model Context Protocol, JSON-RPC 2.0) server.
//! Off by default; bound strictly to 127.0.0.1 behind a random encrypted Bearer key.
//! Lets external apps (including Nightperch) generate images, audio, video, and 3D locally.
use crate::og::app::{bridge, JobKind, QueueJob};
use crate::og::data;
use crate::og::store::{InstalledModel, Store};
use http_body_util::{combinators::UnsyncBoxBody, BodyExt, Full, Limited};
use hyper::body::{Bytes, Incoming};
use hyper::header::{AUTHORIZATION, CONTENT_TYPE};
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use ring::rand::SecureRandom;
use serde_json::{json, Value};
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{oneshot, Semaphore};

const MAX_BODY: usize = 16 * 1024 * 1024;

pub fn new_key() -> String {
    let mut bytes = [0u8; 24];
    ring::rand::SystemRandom::new().fill(&mut bytes).expect("OS CSPRNG");
    format!("og-{}", bytes.iter().map(|b| format!("{b:02x}")).collect::<String>())
}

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
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub fn start(port: u16, key: &str) -> Result<Server, String> {
    if key.len() < 16 {
        return Err("API server requires a key of at least 16 characters.".into());
    }
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))
        .and_then(|l| l.set_nonblocking(true).map(|()| l))
        .map_err(|e| format!("Port {port} can't be used: {e}"))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().map_err(|e| e.to_string())?;
    let (stop, stopped) = oneshot::channel();
    let key: Arc<str> = key.into();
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

const MAX_CONNECTIONS: usize = 32;

async fn accept(listener: TcpListener, key: Arc<str>) {
    let Ok(listener) = tokio::net::TcpListener::from_std(listener) else { return };
    let slots = Arc::new(Semaphore::new(MAX_CONNECTIONS));
    loop {
        let Ok(slot) = slots.clone().acquire_owned().await else { return };
        let Ok((stream, _)) = listener.accept().await else {
            tokio::time::sleep(Duration::from_millis(100)).await;
            continue;
        };
        let key = key.clone();
        tokio::spawn(async move {
            let service = hyper::service::service_fn(move |req| handle(req, key.clone()));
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

fn json_resp(status: StatusCode, val: Value) -> Response<Body> {
    let b = Full::new(Bytes::from(val.to_string())).map_err(|n| match n {}).boxed_unsync();
    let mut r = Response::new(b);
    *r.status_mut() = status;
    r.headers_mut().insert(CONTENT_TYPE, "application/json".parse().unwrap());
    r
}

fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

fn pick_model(kind: &str, requested: Option<&str>) -> Result<InstalledModel, String> {
    let store = Store::open()?;
    let models = store.list_models(Some(kind));
    if let Some(req) = requested.filter(|s| !s.trim().is_empty()) {
        if let Some(m) = models.iter().find(|m| m.id == req || m.name.eq_ignore_ascii_case(req) || m.repo_id.eq_ignore_ascii_case(req)) {
            return Ok(m.clone());
        }
        return Err(format!("Model '{req}' not found for {kind}."));
    }
    // otherwise the one chosen in that studio
    let chosen = store.load_settings();
    let chosen = match kind {
        "image" => chosen.last_image_model,
        "speech" => chosen.last_speech_model,
        "music" => chosen.last_music_model,
        "sfx" => chosen.last_sfx_model,
        "video" => chosen.last_video_model,
        _ => chosen.last_3d_model,
    };
    if let Some(m) = models.iter().find(|m| m.id == chosen) {
        return Ok(m.clone());
    }
    models.into_iter().next().ok_or_else(|| format!("No {kind} model is installed. Add one under Studio, Models."))
}

pub async fn run_generation(kind: &str, args: &Value) -> Result<Value, String> {
    let prompt = args["prompt"].as_str().unwrap_or("").trim().to_string();
    let neg = args["negative_prompt"].as_str().unwrap_or("").to_string();
    let source_image = args["source_image"].as_str().unwrap_or("").to_string();
    if prompt.is_empty() && source_image.is_empty() {
        return Err("Missing 'prompt' (or 'source_image').".into());
    }

    let subtype = args["subtype"].as_str().unwrap_or("sfx").to_string();
    let model_kind = if kind == "audio" { subtype.as_str() } else { kind };
    let model = pick_model(model_kind, args["model"].as_str())?;
    let id = data::new_id();
    let seed = args["seed"]
        .as_i64()
        .unwrap_or_else(|| (uuid::Uuid::new_v4().as_u128() % 2_147_483_647) as i64);
    let width = args["width"].as_u64().unwrap_or(if kind == "video" { 832 } else { 1024 }) as u32;
    let height = args["height"].as_u64().unwrap_or(if kind == "video" { 480 } else { 1024 }) as u32;
    let steps = args["steps"].as_u64().unwrap_or(if kind == "image" { 8 } else { 20 }) as u32;
    let cfg = args["cfg"].as_f64().unwrap_or(if kind == "image" { 1.0 } else { 5.0 }) as f32;
    let frames = args["frames"].as_u64().unwrap_or(25) as u32;
    let fps = args["fps"].as_u64().unwrap_or(16) as u32;
    let duration_secs = args["duration_secs"].as_f64().unwrap_or(8.0) as f32;
    let ext = match kind {
        "image" => "png",
        "audio" => "wav",
        "video" => "mp4",
        "3d" => args["format"].as_str().unwrap_or("obj"),
        _ => "bin",
    };
    let job = QueueJob {
        id: id.clone(),
        kind: match kind {
            "image" => JobKind::Image,
            "video" => JobKind::Video,
            "3d" => JobKind::Model3d,
            _ => JobKind::Audio,
        },
        subtype,
        prompt,
        negative_prompt: neg,
        source_image,
        model: model.clone(),
        width,
        height,
        frames,
        fps,
        duration_secs,
        output_ext: ext.into(),
        steps,
        cfg,
        seed,
        status: "Queued".into(),
        progress: 0.0,
        tracker: None,
        done: false,
        failed: None,
        offload_to_cpu: false,
        fetching: false,
        fetched: false,
    };
    // the studio queue runs one at a time, saves to the gallery, and cancels if the caller hangs up
    let file_path = bridge::submit(job).await?.to_string_lossy().to_string();
    Ok(json!({
        "id": id,
        "kind": kind,
        "model": model.name,
        "seed": seed,
        "file_path": file_path,
        "width": width,
        "height": height
    }))
}

fn mcp_tools_list() -> Value {
    json!({
        "tools": [
            {
                "name": "list_models",
                "description": "List locally installed models in Open Generation across image, audio, video, and 3D.",
                "inputSchema": { "type": "object", "properties": { "kind": { "type": "string", "description": "Optional filter: image, speech, music, sfx, video, 3d" } } }
            },
            {
                "name": "generate_image",
                "description": "Generate an image locally using Open Generation.",
                "inputSchema": {
                    "type": "object",
                    "required": ["prompt"],
                    "properties": {
                        "prompt": { "type": "string" },
                        "negative_prompt": { "type": "string" },
                        "model": { "type": "string" },
                        "width": { "type": "integer", "default": 1024 },
                        "height": { "type": "integer", "default": 1024 },
                        "steps": { "type": "integer", "default": 8 },
                        "cfg": { "type": "number", "default": 1.0 },
                        "seed": { "type": "integer" }
                    }
                }
            },
            {
                "name": "generate_audio",
                "description": "Generate speech, music, or sound effects locally using Open Generation.",
                "inputSchema": {
                    "type": "object",
                    "required": ["prompt"],
                    "properties": {
                        "prompt": { "type": "string" },
                        "subtype": { "type": "string", "enum": ["speech", "music", "sfx"], "default": "sfx" },
                        "model": { "type": "string" },
                        "duration_secs": { "type": "number", "default": 8.0 },
                        "seed": { "type": "integer" }
                    }
                }
            },
            {
                "name": "generate_video",
                "description": "Generate a video locally from a prompt and/or source image using Open Generation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": { "type": "string" },
                        "source_image": { "type": "string" },
                        "model": { "type": "string" },
                        "width": { "type": "integer", "default": 832 },
                        "height": { "type": "integer", "default": 480 },
                        "frames": { "type": "integer", "default": 25 },
                        "fps": { "type": "integer", "default": 16 },
                        "seed": { "type": "integer" }
                    }
                }
            },
            {
                "name": "generate_3d",
                "description": "Generate a 3D mesh (.obj, .glb, .stl) locally from a prompt or source image using Open Generation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": { "type": "string" },
                        "source_image": { "type": "string" },
                        "model": { "type": "string" },
                        "format": { "type": "string", "enum": ["obj", "glb", "stl"], "default": "obj" },
                        "seed": { "type": "integer" }
                    }
                }
            }
        ]
    })
}

async fn handle_mcp(body: Value) -> Response<Body> {
    let id = body.get("id").cloned().unwrap_or(Value::Null);
    let method = body["method"].as_str().unwrap_or("");
    let params = body.get("params").cloned().unwrap_or_else(|| json!({}));

    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": "2024-11-05",
            "capabilities": { "tools": {} },
            "serverInfo": { "name": "open-generation", "version": env!("CARGO_PKG_VERSION") }
        })),
        "notifications/initialized" => Ok(json!({})),
        "tools/list" => Ok(mcp_tools_list()),
        "tools/call" => {
            let name = params["name"].as_str().unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match name {
                "list_models" => {
                    let kind = args["kind"].as_str();
                    let list: Vec<Value> = Store::open()
                        .map(|s| s.list_models(kind))
                        .unwrap_or_default()
                        .into_iter()
                        .map(|m| json!({"id": m.id, "name": m.name, "kind": m.kind, "engine": m.engine, "repo": m.repo_id}))
                        .collect();
                    Ok(json!({ "content": [{ "type": "text", "text": json!(list).to_string() }] }))
                }
                "generate_image" | "generate_audio" | "generate_video" | "generate_3d" => {
                    let kind = name.strip_prefix("generate_").unwrap_or("image");
                    match run_generation(kind, &args).await {
                        Ok(out) => Ok(json!({ "content": [{ "type": "text", "text": out.to_string() }] })),
                        Err(e) => Ok(json!({ "isError": true, "content": [{ "type": "text", "text": e }] })),
                    }
                }
                _ => Err(format!("Unknown MCP tool: {name}")),
            }
        }
        _ => Err(format!("Unknown MCP method: {method}")),
    };

    match result {
        Ok(res) => json_resp(StatusCode::OK, json!({ "jsonrpc": "2.0", "id": id, "result": res })),
        Err(msg) => json_resp(
            StatusCode::OK,
            json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": msg } }),
        ),
    }
}

async fn handle(
    req: Request<Incoming>,
    key: Arc<str>,
) -> Result<Response<Body>, std::convert::Infallible> {
    let given = req.headers().get(AUTHORIZATION).and_then(|v| v.as_bytes().strip_prefix(b"Bearer "));
    if !given.is_some_and(|g| same(g, key.as_bytes())) {
        return Ok(json_resp(StatusCode::UNAUTHORIZED, json!({"error": "Missing or invalid API key"})));
    }
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    if method == Method::GET {
        return Ok(match path.as_str() {
            "/v1/health" => json_resp(
                StatusCode::OK,
                json!({"status": "ok", "version": env!("CARGO_PKG_VERSION"), "mcp": "/mcp"}),
            ),
            "/v1/models" => {
                let models = Store::open().map(|s| s.list_models(None)).unwrap_or_default();
                let list: Vec<_> = models
                    .into_iter()
                    .map(|m| json!({"id": m.id, "name": m.name, "kind": m.kind, "engine": m.engine, "repo": m.repo_id}))
                    .collect();
                json_resp(StatusCode::OK, json!({"data": list}))
            }
            "/v1/gallery" => {
                let items = Store::open().map(|s| s.list_gallery(None)).unwrap_or_default();
                json_resp(StatusCode::OK, json!({"data": items}))
            }
            _ => json_resp(StatusCode::NOT_FOUND, json!({"error": "Route not found"})),
        });
    }

    if method == Method::POST {
        let collected = tokio::time::timeout(Duration::from_secs(30), Limited::new(req.into_body(), MAX_BODY).collect()).await;
        let Ok(Ok(body_bytes)) = collected else {
            return Ok(json_resp(StatusCode::PAYLOAD_TOO_LARGE, json!({"error": "Request body too large or timed out"})));
        };
        let Ok(payload) = serde_json::from_slice::<Value>(&body_bytes.to_bytes()) else {
            return Ok(json_resp(StatusCode::BAD_REQUEST, json!({"error": "Invalid JSON body"})));
        };

        return Ok(match path.as_str() {
            "/mcp" => handle_mcp(payload).await,
            "/v1/images/generations" => match run_generation("image", &payload).await {
                Ok(v) => json_resp(StatusCode::OK, v),
                Err(e) => json_resp(StatusCode::BAD_REQUEST, json!({"error": e})),
            },
            "/v1/audio/generations" => match run_generation("audio", &payload).await {
                Ok(v) => json_resp(StatusCode::OK, v),
                Err(e) => json_resp(StatusCode::BAD_REQUEST, json!({"error": e})),
            },
            "/v1/video/generations" => match run_generation("video", &payload).await {
                Ok(v) => json_resp(StatusCode::OK, v),
                Err(e) => json_resp(StatusCode::BAD_REQUEST, json!({"error": e})),
            },
            "/v1/3d/generations" => match run_generation("3d", &payload).await {
                Ok(v) => json_resp(StatusCode::OK, v),
                Err(e) => json_resp(StatusCode::BAD_REQUEST, json!({"error": e})),
            },
            _ => json_resp(StatusCode::NOT_FOUND, json!({"error": "Route not found"})),
        });
    }

    Ok(json_resp(StatusCode::METHOD_NOT_ALLOWED, json!({"error": "Method not allowed"})))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(addr: SocketAddr, req: &str) -> String {
        use std::io::{Read, Write};
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn loopback_only_and_requires_key() {
        let key = new_key();
        let srv = start(0, &key).unwrap();
        assert!(srv.addr.ip().is_loopback());
        let r1 = roundtrip(srv.addr, "GET /v1/health HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n");
        assert!(r1.contains("401"));
        let r2 = roundtrip(srv.addr, &format!("GET /v1/health HTTP/1.1\r\nhost: localhost\r\nauthorization: Bearer {key}\r\nconnection: close\r\n\r\n"));
        assert!(r2.contains("200") && r2.contains("/mcp"));
        let mcp_body = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#;
        let r3 = roundtrip(
            srv.addr,
            &format!(
                "POST /mcp HTTP/1.1\r\nhost: localhost\r\nauthorization: Bearer {key}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{mcp_body}",
                mcp_body.len()
            ),
        );
        assert!(r3.contains("200") && r3.contains("generate_image") && r3.contains("generate_video") && r3.contains("generate_3d") && r3.contains("generate_audio"));
    }
}
