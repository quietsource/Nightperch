//! Semantic memory index: a small embedding model (bge-small, ~37 MB) served by its own managed
//! llama-server. Every message is embedded in the background; retrieval fuses these vectors with
//! BM25 and the lexical hashes so paraphrased questions still find the right old turn.
use crate::{data, runtime, store::Store};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::{Condvar, Mutex, Once};
use std::time::{Duration, Instant};

const REPO: &str = "CompendiumLabs/bge-small-en-v1.5-gguf";
const FILE: &str = "bge-small-en-v1.5-q8_0.gguf";
const REVISION: &str = "d32f8c040ea3b516330eeb75b72bcc2d3a780ab7";
const SHA256: &str = "ec38e8da142596baa913124ae50550de284b6916bf59577ef2f0cb9660c2f514";
const QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";

static STORE: Mutex<Option<Store>> = Mutex::new(None);
static PORT: AtomicU16 = AtomicU16::new(0);
static CHILD: Mutex<Option<Child>> = Mutex::new(None);
static STATUS: Mutex<String> = Mutex::new(String::new());
static WAKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());
static START: Once = Once::new();
/// When the server was last needed, and whether someone is about to need it.
static LAST_USE: Mutex<Option<Instant>> = Mutex::new(None);
static WANTED: AtomicBool = AtomicBool::new(false);
/// How long the server stays up with nothing to do before its memory is given back.
const LINGER: Duration = Duration::from_secs(180);
/// Closed to the tray: no model server of ours stays up.
static RESTING: AtomicBool = AtomicBool::new(false);
pub fn rest(on: bool) {
    if on == RESTING.swap(on, Ordering::SeqCst) {
        return;
    }
    if on {
        stop();
    } else {
        wake();
    }
}

pub fn model_path() -> PathBuf {
    data::embed_dir().join(FILE)
}
pub fn status() -> String {
    STATUS.lock().unwrap().clone()
}
pub fn ready() -> bool {
    PORT.load(Ordering::Relaxed) != 0
}
fn set_status(s: &str) {
    *STATUS.lock().unwrap() = s.to_string();
}

/// Called once the database is open: starts the background indexer (idempotent).
pub fn attach(store: &Store) {
    *STORE.lock().unwrap() = Some(store.clone());
    START.call_once(|| {
        std::thread::Builder::new().name("nightperch-neural".into()).spawn(worker).ok();
    });
    wake();
}
pub fn wake() {
    *WAKE.0.lock().unwrap() = true;
    WAKE.1.notify_all();
}

/// A search is coming (someone is typing): have the server up by the time it is asked.
pub fn warm() {
    *LAST_USE.lock().unwrap() = Some(Instant::now());
    if !ready() && !WANTED.swap(true, Ordering::SeqCst) {
        wake();
    }
}

pub fn stop() {
    PORT.store(0, Ordering::Relaxed);
    if let Some(mut c) = CHILD.lock().unwrap().take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

/// Embed a retrieval query (None if the index isn't up yet — callers fall back to lexical).
pub fn embed_query(q: &str) -> Option<Vec<f32>> {
    warm();
    let port = PORT.load(Ordering::Relaxed);
    if port == 0 {
        return None;
    }
    embed_within(port, &format!("{QUERY_PREFIX}{}", trunc(q)), QUERY_MS).ok()
}

fn trunc(s: &str) -> String {
    s.chars().take(1500).collect()
}

fn worker() {
    let rt = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
        Ok(r) => r,
        Err(_) => return,
    };
    let mut backoff = 0u64;
    // something is waiting on a server that would not start
    let mut retry = false;
    loop {
        {
            let (m, cv) = &WAKE;
            let g = m.lock().unwrap();
            // new messages wake it at once; the timer only covers a server that is not up yet
            let idle = if ready() {
                30
            } else if retry {
                4 + backoff
            } else {
                600
            };
            let (mut g, _) = cv.wait_timeout_while(g, Duration::from_secs(idle), |w| !*w).unwrap();
            *g = false;
        }
        let Some(store) = STORE.lock().unwrap().clone() else { continue };
        if RESTING.load(Ordering::SeqCst) {
            continue;
        }
        let pending = !store.missing_nemb(1).is_empty() || !store.missing_passages(1).is_empty();
        let used = LAST_USE.lock().unwrap().is_some_and(|t| t.elapsed() < LINGER);
        let wanted = WANTED.load(Ordering::SeqCst);
        retry = false;
        if !pending && !wanted && !used {
            if ready() {
                stop();
            }
            continue;
        }
        if !ready() {
            if !pending && !wanted {
                continue;
            }
            match rt.block_on(ensure_server()) {
                Ok(()) => {
                    backoff = 0;
                    *LAST_USE.lock().unwrap() = Some(Instant::now());
                }
                Err(e) => {
                    set_status(&e);
                    retry = true;
                    backoff = (backoff + 4).min(20);
                    continue;
                }
            }
            // put away while it was starting
            if RESTING.load(Ordering::SeqCst) {
                stop();
                continue;
            }
        }
        WANTED.store(false, Ordering::SeqCst);
        let port = PORT.load(Ordering::Relaxed);
        loop {
            let rows = store.missing_nemb(48);
            if rows.is_empty() {
                break;
            }
            for (id, text) in rows {
                // a message with too many tokens for the model is retried shorter, then skipped,
                // rather than failing for ever and restarting the server
                let got = embed_http(port, &trunc(&text)).or_else(|e| {
                    if e.starts_with("HTTP error") {
                        embed_http(port, &text.chars().take(400).collect::<String>())
                    } else {
                        Err(e)
                    }
                });
                match got {
                    Ok(v) => store.set_nemb(id, &v),
                    Err(e) if e.starts_with("HTTP error") => store.set_nemb(id, &[]),
                    Err(e) => {
                        set_status(&format!("embedding failed: {e}"));
                        PORT.store(0, Ordering::Relaxed);
                        break;
                    }
                }
            }
            if !ready() {
                break;
            }
        }
        // document passages share the same index
        loop {
            if !ready() {
                break;
            }
            let rows = store.missing_passages(32);
            if rows.is_empty() {
                break;
            }
            for (id, text) in rows {
                match embed_http(port, &trunc(&text)).or_else(|e| {
                    if e.starts_with("HTTP error") {
                        embed_http(port, &text.chars().take(400).collect::<String>())
                    } else {
                        Err(e)
                    }
                }) {
                    Ok(v) => store.set_passage_nemb(id, &v),
                    Err(e) if e.starts_with("HTTP error") => store.set_passage_nemb(id, &[]),
                    Err(e) => {
                        set_status(&format!("embedding failed: {e}"));
                        PORT.store(0, Ordering::Relaxed);
                        break;
                    }
                }
            }
        }
        let (d, t) = store.nemb_counts();
        if ready() {
            set_status(&format!("semantic index ready · {d}/{t} messages"));
        }
    }
}

async fn ensure_server() -> Result<(), String> {
    let Some(info) = runtime::installed() else { return Err("waiting for the model runtime".into()) };
    let model = model_path();
    if !model.exists() {
        set_status("downloading the semantic-memory model…");
        let url = format!("https://huggingface.co/{REPO}/resolve/{REVISION}/{FILE}");
        let bytes = reqwest::Client::new()
            .get(url)
            .header("User-Agent", "Nightperch/0.1")
            .send()
            .await
            .map_err(|e| format!("download failed: {e}"))?
            .error_for_status()
            .map_err(|e| format!("download failed: {e}"))?
            .bytes()
            .await
            .map_err(|e| format!("download failed: {e}"))?;
        let part = model.with_extension("part");
        std::fs::write(&part, &bytes).map_err(|e| e.to_string())?;
        crate::fetch::require_sha256(&part, SHA256).await?;
        std::fs::rename(&part, &model).map_err(|e| e.to_string())?;
    }
    set_status("starting semantic index…");
    // small buffers and no GPU backend: this is a 37 MB model on the CPU. Older builds may not know
    // the last flags, so they are dropped if the server will not start with them.
    let lean: &[&str] = &["-np", "1", "--cache-ram", "0", "--device", "none"];
    match launch(&info, &model, "512", lean).await {
        Ok(()) => Ok(()),
        Err(_) => launch(&info, &model, "2048", &[]).await,
    }
}

async fn launch(info: &runtime::RtInfo, model: &std::path::Path, ctx: &str, extra: &[&str]) -> Result<(), String> {
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        l.local_addr().unwrap().port()
    };
    let log = std::fs::File::create(data::home().join("embed.log")).map_err(|e| e.to_string())?;
    let log2 = log.try_clone().map_err(|e| e.to_string())?;
    let mut cmd = Command::new(&info.exe);
    cmd.args([
        "-m",
        &model.to_string_lossy(),
        "--embeddings",
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "-c",
        ctx,
        "-b",
        ctx,
        "-ub",
        ctx,
        "-ngl",
        "0",
        "-t",
        "4",
    ])
    .args(extra)
    .env("LLAMA_API_KEY", runtime::api_key())
    .stdout(log)
    .stderr(log2);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    if let Some(d) = std::path::Path::new(&info.exe).parent() {
        cmd.current_dir(d);
    }
    let child = cmd.spawn().map_err(|e| format!("could not start the embedding server: {e}"))?;
    *CHILD.lock().unwrap() = Some(child);
    for _ in 0..150 {
        tokio::time::sleep(Duration::from_millis(300)).await;
        if let Some(c) = CHILD.lock().unwrap().as_mut() {
            if c.try_wait().ok().flatten().is_some() {
                return Err("embedding server exited while loading".into());
            }
        }
        if http(port, "GET", "/health", None, 1500).is_ok() {
            PORT.store(port, Ordering::Relaxed);
            return Ok(());
        }
    }
    stop();
    Err("embedding server took too long to start".into())
}

/// A query is asked on the way to sending a message, so it does not get long.
const QUERY_MS: u64 = 1500;

fn embed_http(port: u16, text: &str) -> Result<Vec<f32>, String> {
    embed_within(port, text, 8000)
}

fn embed_within(port: u16, text: &str, ms: u64) -> Result<Vec<f32>, String> {
    let body = serde_json::json!({"input": text, "model": "embed"}).to_string();
    let resp = http(port, "POST", "/v1/embeddings", Some(&body), ms)?;
    let v: serde_json::Value = serde_json::from_str(&resp).map_err(|e| format!("bad embedding reply: {e}"))?;
    let mut e: Vec<f32> = v["data"][0]["embedding"]
        .as_array()
        .ok_or("no embedding in reply")?
        .iter()
        .filter_map(|x| x.as_f64().map(|f| f as f32))
        .collect();
    if e.is_empty() {
        return Err("empty embedding".into());
    }
    let n = e.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
    for x in e.iter_mut() {
        *x /= n;
    }
    Ok(e)
}

/// Minimal blocking HTTP/1.1 client for the loopback embedding server.
fn http(port: u16, method: &str, path: &str, body: Option<&str>, timeout_ms: u64) -> Result<String, String> {
    let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_millis(timeout_ms)).map_err(|e| e.to_string())?;
    let t = Some(Duration::from_millis(timeout_ms));
    let _ = s.set_read_timeout(t);
    let _ = s.set_write_timeout(t);
    let b = body.unwrap_or("");
    let req = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {key}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len(), key = runtime::api_key());
    s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&raw).to_string();
    let (head, rest) = text.split_once("\r\n\r\n").ok_or("malformed HTTP reply")?;
    if !head.lines().next().unwrap_or("").contains(" 200") {
        return Err(format!("HTTP error: {}", head.lines().next().unwrap_or("")));
    }
    if head.to_lowercase().contains("transfer-encoding: chunked") {
        let mut out = String::new();
        let mut r = rest;
        while let Some((len, tail)) = r.split_once("\r\n") {
            let n = usize::from_str_radix(len.trim(), 16).unwrap_or(0);
            if n == 0 || tail.len() < n {
                break;
            }
            out.push_str(&tail[..n]);
            r = tail[n..].trim_start_matches("\r\n");
        }
        Ok(out)
    } else {
        Ok(rest.to_string())
    }
}
