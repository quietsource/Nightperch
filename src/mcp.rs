//! Minimal Model Context Protocol client: stdio and streamable-HTTP transports.
use crate::store::McpServer;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::oneshot;

#[derive(Clone, Debug)]
pub struct McpTool {
    pub server: String,
    pub name: String,
    pub description: String,
    pub schema: Value,
}

enum Transport {
    Stdio {
        stdin: Stdin,
        pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
        said: Said,
        dead: Arc<AtomicBool>,
        _child: tokio::process::Child,
    },
    Http {
        url: String,
        session: Mutex<Option<String>>,
        client: reqwest::Client,
    },
}
type Stdin = Arc<tokio::sync::Mutex<tokio::process::ChildStdin>>;
/// The last few lines a server wrote to stderr: usually the only explanation when it will not start.
type Said = Arc<Mutex<std::collections::VecDeque<String>>>;
fn complaint(said: &Said) -> String {
    let said = said.lock().unwrap();
    // the telling line is rarely the very last one, so keep the last few
    let tail: Vec<&str> = said.iter().rev().filter(|l| !l.trim().is_empty()).take(3).map(|l| l.trim()).collect();
    tail.into_iter().rev().collect::<Vec<_>>().join(" · ")
}

/// PATH as a terminal opened today would see it. A program started from Explorer or an installer
/// can carry an older one that is missing tools installed since, such as uvx.
fn search_path() -> String {
    let mut dirs: Vec<String> = std::env::var("PATH").unwrap_or_default().split(';').map(str::to_string).collect();
    for (var, tail) in [
        ("USERPROFILE", r"\.local\bin"),
        ("USERPROFILE", r"\.cargo\bin"),
        ("APPDATA", r"\npm"),
        ("ProgramFiles", r"\nodejs"),
        ("LOCALAPPDATA", r"\Microsoft\WindowsApps"),
    ] {
        let Ok(base) = std::env::var(var) else { continue };
        let dir = format!("{base}{tail}");
        if std::path::Path::new(&dir).is_dir() && !dirs.iter().any(|d| d.eq_ignore_ascii_case(&dir)) {
            dirs.push(dir);
        }
    }
    dirs.join(";")
}

pub struct Client {
    next: AtomicU64,
    t: Transport,
    spec: McpServer,
}

static CLIENTS: Mutex<Vec<(String, String, Arc<Client>)>> = Mutex::new(Vec::new()); // (id, name, client)
static TOOLS: Mutex<Vec<McpTool>> = Mutex::new(Vec::new());
static ERRORS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

pub fn tools() -> Vec<McpTool> {
    TOOLS.lock().unwrap().clone()
}
pub fn connected(id: &str) -> bool {
    CLIENTS.lock().unwrap().iter().any(|c| c.0 == id)
}
pub fn tool_count(name: &str) -> usize {
    TOOLS.lock().unwrap().iter().filter(|t| t.server == name).count()
}
pub fn last_error(id: &str) -> Option<String> {
    ERRORS.lock().unwrap().iter().find(|e| e.0 == id).map(|e| e.1.clone())
}

pub fn disconnect(id: &str) {
    let mut c = CLIENTS.lock().unwrap();
    if let Some(p) = c.iter().position(|x| x.0 == id) {
        let (_, name, _) = c.remove(p);
        TOOLS.lock().unwrap().retain(|t| t.server != name);
    }
}

fn split_args(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut q) = (vec![], String::new(), None::<char>);
    for c in s.chars() {
        match (q, c) {
            (Some(x), c) if c == x => q = None,
            (Some(_), c) => cur.push(c),
            (None, '"') | (None, '\'') => q = Some(c),
            (None, c) if c.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            (None, c) => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

impl Client {
    async fn request(&self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        let msg = json!({"jsonrpc":"2.0","id":id,"method":method,"params":params});
        let reply = match &self.t {
            Transport::Stdio { stdin, pending, said, dead, .. } => {
                let (tx, rx) = oneshot::channel();
                pending.lock().unwrap().insert(id, tx);
                let gone = || {
                    let why = complaint(said);
                    if why.is_empty() {
                        "the server stopped without saying why".to_string()
                    } else {
                        format!("the server stopped: {why}")
                    }
                };
                let mut line = msg.to_string();
                line.push('\n');
                if dead.load(Ordering::SeqCst) {
                    pending.lock().unwrap().remove(&id);
                    return Err(gone());
                }
                stdin.lock().await.write_all(line.as_bytes()).await.map_err(|_| gone())?;
                tokio::time::timeout(std::time::Duration::from_secs(120), rx)
                    .await
                    .map_err(|_| {
                        pending.lock().unwrap().remove(&id);
                        let why = complaint(said);
                        format!(
                            "no answer from the server after 120 seconds{}{why}",
                            if why.is_empty() { "" } else { ": " }
                        )
                    })?
                    .map_err(|_| gone())?
            }
            Transport::Http { url, session, client } => {
                let mut req = client.post(url).header("Accept", "application/json, text/event-stream").json(&msg);
                if let Some(s) = session.lock().unwrap().clone() {
                    req = req.header("Mcp-Session-Id", s);
                }
                let r = req.send().await.map_err(|e| e.to_string())?;
                if !r.status().is_success() {
                    return Err(format!("the server answered HTTP {}", r.status()));
                }
                if let Some(s) = r.headers().get("mcp-session-id").and_then(|v| v.to_str().ok()) {
                    *session.lock().unwrap() = Some(s.to_string());
                }
                let ct = r.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
                let body = r.text().await.map_err(|e| e.to_string())?;
                if ct.contains("text/event-stream") {
                    body.lines()
                        .filter_map(|l| l.strip_prefix("data:"))
                        .filter_map(|d| serde_json::from_str::<Value>(d.trim()).ok())
                        .find(|v| v["id"] == json!(id))
                        .ok_or("no response in event stream")?
                } else {
                    serde_json::from_str(&body).map_err(|e| format!("bad MCP response: {e}"))?
                }
            }
        };
        if let Some(e) = reply.get("error") {
            return Err(e["message"].as_str().unwrap_or("MCP error").to_string());
        }
        Ok(reply["result"].clone())
    }
    async fn notify(&self, method: &str) {
        let msg = json!({"jsonrpc":"2.0","method":method});
        match &self.t {
            Transport::Stdio { stdin, .. } => {
                let mut l = msg.to_string();
                l.push('\n');
                let _ = stdin.lock().await.write_all(l.as_bytes()).await;
            }
            Transport::Http { url, session, client } => {
                let mut r = client.post(url).header("Accept", "application/json, text/event-stream").json(&msg);
                if let Some(s) = session.lock().unwrap().clone() {
                    r = r.header("Mcp-Session-Id", s);
                }
                let _ = r.send().await;
            }
        }
    }
}

pub async fn connect(s: McpServer) -> Result<usize, String> {
    disconnect(&s.id);
    let res = connect_inner(&s).await;
    let mut errs = ERRORS.lock().unwrap();
    errs.retain(|e| e.0 != s.id);
    if let Err(e) = &res {
        errs.push((s.id.clone(), e.clone()));
    }
    res
}

async fn connect_inner(s: &McpServer) -> Result<usize, String> {
    let t = if s.transport == "http" {
        Transport::Http {
            url: s.url.clone(),
            session: Mutex::new(None),
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(120))
                .build()
                .map_err(|e| e.to_string())?,
        }
    } else {
        let args = split_args(&s.args);
        let is_exe = s.command.to_lowercase().ends_with(".exe");
        let mut cmd = if is_exe {
            let mut c = tokio::process::Command::new(&s.command);
            c.args(&args);
            c
        } else {
            let mut c = tokio::process::Command::new("cmd");
            c.arg("/C").arg(&s.command).args(&args);
            c
        };
        cmd.env("PATH", search_path());
        for l in s.env.split([';', '\n']) {
            if let Some((k, v)) = l.split_once('=') {
                cmd.env(k.trim(), v.trim());
            }
        }
        cmd.stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .creation_flags(0x08000000);
        let mut child = cmd.spawn().map_err(|e| format!("cannot start '{}': {e}", s.command))?;
        let stdin: Stdin = Arc::new(tokio::sync::Mutex::new(child.stdin.take().unwrap()));
        let dead = Arc::new(AtomicBool::new(false));
        let stdout = child.stdout.take().unwrap();
        let pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>> = Default::default();
        let said: Said = Default::default();
        let (stderr, keep) = (child.stderr.take().unwrap(), said.clone());
        let listening = tokio::spawn(async move {
            // read bytes, not lines of UTF-8: Windows tools complain in the local code page
            let mut r = BufReader::new(stderr);
            let mut line = vec![];
            while let Ok(n) = r.read_until(b'\n', &mut line).await {
                if n == 0 {
                    break;
                }
                let mut k = keep.lock().unwrap();
                k.push_back(String::from_utf8_lossy(&line).trim_end().chars().take(200).collect());
                if k.len() > 12 {
                    k.pop_front();
                }
                line.clear();
            }
        });
        let (p2, gone, answer) = (pending.clone(), dead.clone(), stdin.clone());
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(l)) = lines.next_line().await {
                if let Ok(v) = serde_json::from_str::<Value>(&l) {
                    if v.get("method").is_none() {
                        if let Some(tx) = v["id"].as_u64().and_then(|id| p2.lock().unwrap().remove(&id)) {
                            let _ = tx.send(v);
                        }
                    } else if !v["id"].is_null() {
                        // the server is asking us something: leaving it unanswered can stall it
                        let mut r = if v["method"] == "ping" {
                            json!({"jsonrpc":"2.0","id":v["id"],"result":{}})
                        } else {
                            json!({"jsonrpc":"2.0","id":v["id"],"error":{"code":-32601,"message":"not supported"}})
                        }
                        .to_string();
                        r.push('\n');
                        let _ = answer.lock().await.write_all(r.as_bytes()).await;
                    }
                }
            }
            // the server is gone: let its last words arrive, then fail whoever is still waiting
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), listening).await;
            gone.store(true, Ordering::SeqCst);
            p2.lock().unwrap().clear();
        });
        Transport::Stdio { stdin, pending, said, dead, _child: child }
    };
    let client = Arc::new(Client { next: AtomicU64::new(1), t, spec: s.clone() });
    client.request("initialize", json!({"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"nightperch","version":"0.1"}})).await?;
    client.notify("notifications/initialized").await;
    let mut found: Vec<McpTool> = vec![];
    let mut cursor = Value::Null;
    for _ in 0..20 {
        let list =
            client.request("tools/list", if cursor.is_null() { json!({}) } else { json!({"cursor": cursor}) }).await?;
        found.extend(
            list["tools"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|t| McpTool {
                    server: s.name.clone(),
                    name: t["name"].as_str().unwrap_or("").into(),
                    description: t["description"].as_str().unwrap_or("").into(),
                    schema: t["inputSchema"].clone(),
                })
                .filter(|t| !t.name.is_empty()),
        );
        cursor = list["nextCursor"].clone();
        if cursor.is_null() {
            break;
        }
    }
    let n = found.len();
    TOOLS.lock().unwrap().extend(found);
    CLIENTS.lock().unwrap().push((s.id.clone(), s.name.clone(), client));
    Ok(n)
}

pub async fn call(server: &str, tool: &str, args: Value) -> Result<String, String> {
    let find = || {
        CLIENTS
            .lock()
            .unwrap()
            .iter()
            .find(|c| c.1 == server)
            .map(|c| c.2.clone())
            .ok_or(format!("MCP server '{server}' is not connected"))
    };
    let mut c = find()?;
    // a server that died since it connected gets one fresh start
    if matches!(&c.t, Transport::Stdio { dead, .. } if dead.load(Ordering::SeqCst)) {
        connect(c.spec.clone()).await?;
        c = find()?;
    }
    let r = c.request("tools/call", json!({"name": tool, "arguments": args})).await?;
    let text: Vec<String> = r["content"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|p| match p["type"].as_str() {
            Some("text") => p["text"].as_str().unwrap_or("").to_string(),
            Some(t) => format!("[{t} content omitted]"),
            None => String::new(),
        })
        .collect();
    let mut out = text.join("\n");
    if out.is_empty() && !r["structuredContent"].is_null() {
        out = r["structuredContent"].to_string();
    }
    if r["isError"].as_bool().unwrap_or(false) {
        Err(out)
    } else {
        Ok(out)
    }
}
