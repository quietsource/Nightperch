//! Language servers: the programs editors use to understand code (rust-analyzer, pyright, gopls,
//! clangd...). Nightperch runs the ones already installed and asks them two things: what is wrong
//! with a file that was just edited, and where a name is defined and used. Nothing is downloaded.
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::sync::oneshot;

struct Kind {
    language: &'static str,
    extensions: &'static [&'static str],
    /// the first one installed is used
    programs: &'static [(&'static str, &'static [&'static str])],
}

const KINDS: &[Kind] = &[
    Kind { language: "Rust", extensions: &["rs"], programs: &[("rust-analyzer", &[])] },
    Kind {
        language: "TypeScript and JavaScript",
        extensions: &["ts", "tsx", "js", "jsx", "mjs", "cjs", "mts", "cts"],
        programs: &[("typescript-language-server", &["--stdio"])],
    },
    Kind {
        language: "Python",
        extensions: &["py", "pyi"],
        programs: &[("basedpyright-langserver", &["--stdio"]), ("pyright-langserver", &["--stdio"]), ("pylsp", &[])],
    },
    Kind { language: "Go", extensions: &["go"], programs: &[("gopls", &[])] },
    Kind { language: "C and C++", extensions: &["c", "h", "cc", "cpp", "cxx", "hpp", "hh"], programs: &[("clangd", &[])] },
    Kind { language: "C#", extensions: &["cs"], programs: &[("csharp-ls", &[])] },
];

fn language_id(ext: &str) -> &'static str {
    match ext {
        "rs" => "rust",
        "ts" | "mts" | "cts" => "typescript",
        "tsx" => "typescriptreact",
        "js" | "mjs" | "cjs" => "javascript",
        "jsx" => "javascriptreact",
        "py" | "pyi" => "python",
        "go" => "go",
        "c" | "h" => "c",
        "cs" => "csharp",
        _ => "cpp",
    }
}

/// A program on PATH. Relative entries are skipped, so a project cannot supply its own.
fn on_path(name: &str) -> Option<PathBuf> {
    let endings: &[&str] = if cfg!(windows) { &[".exe", ".cmd", ".bat"] } else { &[""] };
    std::env::split_paths(&std::env::var_os("PATH")?)
        .filter(|dir| dir.is_absolute())
        .flat_map(|dir| endings.iter().map(move |e| dir.join(format!("{name}{e}"))))
        .find(|p| p.is_file())
}

fn quiet(program: &Path) -> tokio::process::Command {
    let mut c = tokio::process::Command::new(program);
    c.kill_on_drop(true);
    #[cfg(windows)]
    c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    c
}

/// rustup leaves a `rust-analyzer` behind that only prints an error until the component is added.
fn works(name: &str, program: &Path) -> bool {
    static ANALYZER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    name != "rust-analyzer"
        || *ANALYZER.get_or_init(|| {
            let mut c = std::process::Command::new(program);
            c.arg("--version").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
            #[cfg(windows)]
            std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000);
            c.status().is_ok_and(|s| s.success())
        })
}

fn server_for(path: &Path) -> Option<(&'static str, PathBuf, &'static [&'static str])> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    let kind = KINDS.iter().find(|k| k.extensions.contains(&ext.as_str()))?;
    kind.programs.iter().find_map(|(name, args)| {
        let program = on_path(name).filter(|p| works(name, p))?;
        Some((*name, program, *args))
    })
}

/// The languages this PC has a server for, with the server's name.
pub fn installed() -> Vec<(&'static str, &'static str)> {
    // searching PATH touches hundreds of files and the window asks while drawing, so once a minute
    type Found = Option<(Instant, Vec<(&'static str, &'static str)>)>;
    static FOUND: Mutex<Found> = Mutex::new(None);
    let mut found = FOUND.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((_, list)) = found.as_ref().filter(|(at, _)| at.elapsed() < Duration::from_secs(60)) {
        return list.clone();
    }
    let list = search();
    *found = Some((Instant::now(), list.clone()));
    list
}

fn search() -> Vec<(&'static str, &'static str)> {
    KINDS
        .iter()
        .filter_map(|k| {
            let found = k.programs.iter().find(|(n, _)| on_path(n).is_some_and(|p| works(n, &p)));
            found.map(|(name, _)| (k.language, *name))
        })
        .collect()
}

// ------------------------------------------------------------------ the protocol

async fn read_message(from: &mut (impl AsyncBufRead + Unpin)) -> Option<Value> {
    let mut length = 0;
    loop {
        let mut line = String::new();
        if from.read_line(&mut line).await.ok()? == 0 {
            return None;
        }
        let line = line.trim();
        if line.is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse::<usize>().ok()?;
            }
        }
    }
    if length == 0 || length > 64 * 1024 * 1024 {
        return None;
    }
    let mut body = vec![0; length];
    from.read_exact(&mut body).await.ok()?;
    serde_json::from_slice(&body).ok()
}

fn uri(path: &Path) -> String {
    let text = path.to_string_lossy().replace('\\', "/");
    let text = text.strip_prefix("//?/").unwrap_or(&text);
    let mut out = String::from(if text.starts_with('/') { "file://" } else { "file:///" });
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b"/:-_.~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// The file a `file:` address names.
fn file_of(uri: &str) -> String {
    let rest = uri.strip_prefix("file://").unwrap_or(uri);
    let mut bytes = Vec::new();
    let mut i = 0;
    while i < rest.len() {
        let escaped = (rest.as_bytes()[i] == b'%')
            .then(|| rest.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok()))
            .flatten();
        bytes.push(escaped.unwrap_or(rest.as_bytes()[i]));
        i += if escaped.is_some() { 3 } else { 1 };
    }
    let text = String::from_utf8_lossy(&bytes).into_owned();
    // "/G:/x" is the drive path "G:/x"
    match text.as_bytes() {
        [b'/', _, b':', ..] => text[1..].to_string(),
        _ => text,
    }
}

/// Servers spell the same file differently (drive letter case, escapes); compare these.
fn key(uri: &str) -> String {
    let file = file_of(uri);
    if cfg!(windows) {
        file.to_lowercase()
    } else {
        file
    }
}

type Waiting = HashMap<i64, oneshot::Sender<Result<Value, String>>>;

#[derive(Default)]
struct Heard {
    /// what is wrong with each file, as last published
    problems: HashMap<String, Vec<Value>>,
    /// when anything was last published or progressed
    last: Option<Instant>,
}

struct Shared {
    stdin: tokio::sync::Mutex<ChildStdin>,
    waiting: Mutex<Waiting>,
    heard: Mutex<Heard>,
    /// jobs the server says it is in the middle of (indexing, a check)
    busy: AtomicUsize,
    gone: AtomicBool,
}

impl Shared {
    async fn send(&self, message: Value) -> Result<(), String> {
        let body = message.to_string();
        let mut to = self.stdin.lock().await;
        let framed = format!("Content-Length: {}\r\n\r\n{body}", body.len());
        to.write_all(framed.as_bytes()).await.map_err(|e| e.to_string())?;
        to.flush().await.map_err(|e| e.to_string())
    }
}

async fn listen(shared: Arc<Shared>, out: ChildStdout) {
    let mut out = BufReader::new(out);
    while let Some(m) = read_message(&mut out).await {
        match (m["method"].as_str(), m.get("id")) {
            // the server asking us: answer with nothing, which every one of these accepts
            (Some(method), Some(id)) => {
                let result = match method {
                    "workspace/configuration" => {
                        json!(vec![Value::Null; m["params"]["items"].as_array().map_or(0, Vec::len)])
                    }
                    _ => Value::Null,
                };
                let _ = shared.send(json!({"jsonrpc": "2.0", "id": id, "result": result})).await;
            }
            (Some("textDocument/publishDiagnostics"), None) => {
                let mut heard = shared.heard.lock().unwrap();
                let list = m["params"]["diagnostics"].as_array().cloned().unwrap_or_default();
                heard.problems.insert(key(m["params"]["uri"].as_str().unwrap_or("")), list);
                heard.last = Some(Instant::now());
            }
            (Some("$/progress"), None) => {
                match m["params"]["value"]["kind"].as_str() {
                    Some("begin") => {
                        shared.busy.fetch_add(1, Ordering::Relaxed);
                    }
                    Some("end") => {
                        // only this task counts, so reading then subtracting is safe
                        if shared.busy.load(Ordering::Relaxed) > 0 {
                            shared.busy.fetch_sub(1, Ordering::Relaxed);
                        }
                    }
                    _ => {}
                }
                shared.heard.lock().unwrap().last = Some(Instant::now());
            }
            (None, Some(id)) => {
                if let Some(to) = id.as_i64().and_then(|id| shared.waiting.lock().unwrap().remove(&id)) {
                    let answer = match m["error"]["message"].as_str() {
                        Some(why) => Err(why.to_string()),
                        None => Ok(m["result"].clone()),
                    };
                    let _ = to.send(answer);
                }
            }
            _ => {}
        }
    }
    shared.gone.store(true, Ordering::Relaxed);
    shared.waiting.lock().unwrap().clear();
}

struct Server {
    name: &'static str,
    shared: Arc<Shared>,
    next: AtomicI64,
    /// files it has been shown, with their version
    open: tokio::sync::Mutex<HashMap<String, (i64, String)>>,
    _child: Child,
}

impl Server {
    async fn start(name: &'static str, program: &Path, args: &[&str], root: &Path) -> Result<Self, String> {
        let mut child = quiet(program)
            .args(args)
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("{name} did not start: {e}"))?;
        let shared = Arc::new(Shared {
            stdin: tokio::sync::Mutex::new(child.stdin.take().ok_or("no input pipe")?),
            waiting: Default::default(),
            heard: Default::default(),
            busy: Default::default(),
            gone: Default::default(),
        });
        tokio::spawn(listen(shared.clone(), child.stdout.take().ok_or("no output pipe")?));
        let server =
            Self { name, shared, next: AtomicI64::new(1), open: Default::default(), _child: child };
        let folder = uri(root);
        server
            .request(
                "initialize",
                json!({
                    "processId": std::process::id(),
                    "rootUri": folder,
                    "workspaceFolders": [{"uri": folder, "name": "project"}],
                    "capabilities": {
                        "window": {"workDoneProgress": true},
                        "workspace": {"configuration": true, "workspaceFolders": true},
                        "textDocument": {
                            "publishDiagnostics": {},
                            "synchronization": {"didSave": true},
                            "documentSymbol": {"hierarchicalDocumentSymbolSupport": true},
                            "hover": {"contentFormat": ["plaintext", "markdown"]},
                        },
                    },
                }),
                60,
            )
            .await?;
        server.notify("initialized", json!({})).await?;
        Ok(server)
    }

    async fn notify(&self, method: &str, params: Value) -> Result<(), String> {
        self.shared.send(json!({"jsonrpc": "2.0", "method": method, "params": params})).await
    }

    async fn request(&self, method: &str, params: Value, secs: u64) -> Result<Value, String> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let (to, from) = oneshot::channel();
        self.shared.waiting.lock().unwrap().insert(id, to);
        self.shared.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})).await?;
        let answer = tokio::time::timeout(Duration::from_secs(secs), from).await;
        self.shared.waiting.lock().unwrap().remove(&id);
        match answer {
            Ok(Ok(a)) => a,
            Ok(Err(_)) => Err(format!("{} stopped", self.name)),
            Err(_) => Err(format!("{} did not answer within {secs}s", self.name)),
        }
    }

    /// Show the server the file as it is on disk now.
    async fn show(&self, path: &Path) -> Result<(String, String), String> {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let address = uri(path);
        let mut open = self.open.lock().await;
        match open.get(&address) {
            Some((_, had)) if *had == text => return Ok((address, text)),
            Some((version, _)) => {
                let version = version + 1;
                self.shared.heard.lock().unwrap().problems.remove(&key(&address));
                let doc = json!({"uri": address, "version": version});
                self.notify("textDocument/didChange", json!({"textDocument": doc, "contentChanges": [{"text": text}]}))
                    .await?;
                open.insert(address.clone(), (version, text.clone()));
            }
            None => {
                let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                let doc = json!({"uri": address, "languageId": language_id(&ext), "version": 1, "text": text});
                self.notify("textDocument/didOpen", json!({"textDocument": doc})).await?;
                open.insert(address.clone(), (1, text.clone()));
            }
        }
        // some only check what has been saved
        self.notify("textDocument/didSave", json!({"textDocument": {"uri": address}})).await?;
        Ok((address, text))
    }

    /// Wait for the server to finish what it is doing and go quiet. `None` if it never said
    /// anything about this file.
    async fn problems(&self, address: &str, most: Duration) -> Option<Vec<Value>> {
        let from = Instant::now();
        let file = key(address);
        loop {
            tokio::time::sleep(Duration::from_millis(200)).await;
            let heard = self.shared.heard.lock().unwrap();
            let settled = from.elapsed() > Duration::from_secs(2)
                && self.shared.busy.load(Ordering::Relaxed) == 0
                && heard.last.is_none_or(|at| at.elapsed() > Duration::from_millis(1500))
                && heard.problems.contains_key(&file);
            if settled || from.elapsed() > most || self.shared.gone.load(Ordering::Relaxed) {
                return heard.problems.get(&file).cloned();
            }
        }
    }
}

type Running = HashMap<(PathBuf, &'static str), Arc<Server>>;
static SERVERS: LazyLock<tokio::sync::Mutex<Running>> = LazyLock::new(Default::default);

/// The server for this file in this project, started if it may be and is not running.
async fn server(root: &Path, path: &Path, may_start: bool) -> Result<Option<Arc<Server>>, String> {
    let Some((name, program, args)) = server_for(path) else { return Ok(None) };
    let mut all = SERVERS.lock().await;
    let slot = (root.to_path_buf(), name);
    if let Some(s) = all.get(&slot) {
        if !s.shared.gone.load(Ordering::Relaxed) {
            return Ok(Some(s.clone()));
        }
        all.remove(&slot);
    }
    if !may_start {
        return Ok(None);
    }
    let started = Arc::new(Server::start(name, &program, args, root).await?);
    all.insert(slot, started.clone());
    Ok(Some(started))
}

// ------------------------------------------------------------------ what is asked of them

fn shown(root: &Path, address: &str) -> String {
    let file = file_of(address);
    let base = root.to_string_lossy().replace('\\', "/");
    let base = base.strip_prefix("//?/").unwrap_or(&base).trim_end_matches('/');
    match file.get(..base.len()) {
        Some(head) if head.eq_ignore_ascii_case(base) => file[base.len()..].trim_start_matches('/').to_string(),
        _ => file,
    }
}

fn line_of(d: &Value) -> u64 {
    d["range"]["start"]["line"].as_u64().unwrap_or(0) + 1
}

fn describe(list: &[Value], warnings: bool) -> Option<String> {
    let most = if warnings { 2 } else { 1 };
    let mut found: Vec<&Value> = list.iter().filter(|d| d["severity"].as_u64().unwrap_or(1) <= most).collect();
    found.sort_by_key(|d| (d["severity"].as_u64(), line_of(d)));
    if found.is_empty() {
        return None;
    }
    let mut out: Vec<String> = found
        .iter()
        .take(20)
        .map(|d| {
            let kind = if d["severity"].as_u64() == Some(2) { "warning" } else { "error" };
            let message: String = d["message"].as_str().unwrap_or("").chars().take(400).collect();
            format!("line {}: {kind}: {message}", line_of(d))
        })
        .collect();
    if found.len() > out.len() {
        out.push(format!("and {} more", found.len() - out.len()));
    }
    Some(out.join("\n"))
}

/// Errors in a file that was just edited, with the server's name. `None` when there are none, or no
/// server for it. A server that is still reading the project is not waited for long.
pub async fn after_edit(root: &Path, path: &Path, may_start: bool) -> Option<(&'static str, String)> {
    let server = server(root, path, may_start).await.ok()??;
    let (address, _) = server.show(path).await.ok()?;
    let list = server.problems(&address, Duration::from_secs(20)).await?;
    describe(&list, false).map(|text| (server.name, text))
}

/// Where `symbol` is on a line, counted the way the protocol counts (UTF-16 units).
fn position(text: &str, line: Option<u64>, symbol: &str) -> Result<Value, String> {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let find = |l: &str| {
        l.match_indices(symbol).map(|(at, _)| at).find(|&at| {
            !l[..at].chars().next_back().is_some_and(word) && !l[at + symbol.len()..].chars().next().is_some_and(word)
        })
    };
    let wanted = line.map(|l| l.saturating_sub(1) as usize);
    let found = text
        .lines()
        .enumerate()
        .filter_map(|(n, l)| Some((n, l, find(l)?)))
        // the line asked for, or the nearest one that has the name
        .min_by_key(|(n, ..)| wanted.map_or(*n, |w| n.abs_diff(w)));
    let (n, l, at) = found.ok_or_else(|| format!("'{symbol}' is not in that file"))?;
    Ok(json!({"line": n, "character": l[..at].encode_utf16().count()}))
}

fn places(root: &Path, answer: &Value) -> String {
    let list = match answer {
        Value::Array(a) => a.clone(),
        Value::Null => vec![],
        one => vec![one.clone()],
    };
    let mut files: HashMap<String, Vec<String>> = HashMap::new();
    let out: Vec<String> = list
        .iter()
        .take(60)
        .filter_map(|p| {
            let address = p["uri"].as_str().or_else(|| p["targetUri"].as_str())?;
            let range = if p["range"].is_object() { &p["range"] } else { &p["targetSelectionRange"] };
            let n = range["start"]["line"].as_u64()? as usize;
            let lines = files.entry(address.to_string()).or_insert_with(|| {
                std::fs::read_to_string(file_of(address)).unwrap_or_default().lines().map(str::to_string).collect()
            });
            let code: String = lines.get(n).map_or("", |l| l.trim()).chars().take(160).collect();
            Some(format!("{}:{}: {code}", shown(root, address), n + 1))
        })
        .collect();
    match out.len() {
        0 => "none found".into(),
        n if list.len() > n => format!("{}\n({} more)", out.join("\n"), list.len() - n),
        _ => out.join("\n"),
    }
}

fn outline(symbols: &[Value], depth: usize, out: &mut Vec<String>) {
    const KINDS: [&str; 27] = [
        "", "file", "module", "namespace", "package", "class", "method", "property", "field", "constructor", "enum",
        "interface", "function", "variable", "constant", "string", "number", "boolean", "array", "object", "key",
        "null", "variant", "struct", "event", "operator", "type parameter",
    ];
    for s in symbols {
        if out.len() >= 200 {
            return;
        }
        let kind = s["kind"].as_u64().and_then(|k| KINDS.get(k as usize)).unwrap_or(&"");
        let line = if s["range"].is_object() { line_of(s) } else { line_of(&s["location"]) };
        out.push(format!("{}{kind} {} (line {line})", "  ".repeat(depth), s["name"].as_str().unwrap_or("?")));
        // what is inside a function is its own business
        if !matches!(*kind, "function" | "method") {
            outline(s["children"].as_array().map_or(&[], Vec::as_slice), depth + 1, out);
        }
    }
}

/// Answer the code_intel tool.
pub async fn ask(root: &Path, path: &Path, action: &str, symbol: &str, line: Option<u64>) -> Result<String, String> {
    let server = server(root, path, true).await?.ok_or_else(|| {
        let have: Vec<_> = installed().iter().map(|(l, _)| *l).collect();
        format!("no language server for this kind of file is installed (there is one for: {}); use search_files instead", have.join(", "))
    })?;
    let (address, text) = server.show(path).await?;
    let doc = json!({"uri": address});
    if action == "diagnostics" {
        let list = server.problems(&address, Duration::from_secs(60)).await;
        let list = list.ok_or_else(|| format!("{} has not reported on this file yet; try again shortly", server.name))?;
        return Ok(describe(&list, true).unwrap_or_else(|| "no errors or warnings".into()));
    }
    // a server still reading the project answers with nothing, which reads as "does not exist"
    let from = Instant::now();
    tokio::time::sleep(Duration::from_secs(1)).await;
    while server.shared.busy.load(Ordering::Relaxed) > 0 && from.elapsed() < Duration::from_secs(90) {
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
    if action == "symbols" {
        let answer = server.request("textDocument/documentSymbol", json!({"textDocument": doc}), 30).await?;
        let mut out = vec![];
        outline(answer.as_array().map_or(&[], Vec::as_slice), 0, &mut out);
        return Ok(if out.is_empty() { "no symbols".into() } else { out.join("\n") });
    }
    if symbol.is_empty() {
        return Err("'symbol' is required: the name to look up, as written in the file".into());
    }
    let at = position(&text, line, symbol)?;
    let mut params = json!({"textDocument": doc, "position": at});
    let method = match action {
        "definition" => "textDocument/definition",
        "references" => {
            params["context"] = json!({"includeDeclaration": true});
            "textDocument/references"
        }
        "hover" => "textDocument/hover",
        _ => return Err("'action' is one of: definition, references, hover, symbols, diagnostics".into()),
    };
    let answer = server.request(method, params, 30).await?;
    if action != "hover" {
        return Ok(places(root, &answer));
    }
    let contents = &answer["contents"];
    let said = contents["value"].as_str().or_else(|| contents.as_str()).map(str::to_string).unwrap_or_else(|| {
        let parts = contents.as_array().into_iter().flatten();
        parts.filter_map(|p| p["value"].as_str().or_else(|| p.as_str())).collect::<Vec<_>>().join("\n")
    });
    Ok(if said.trim().is_empty() { "nothing known".into() } else { said.chars().take(4000).collect() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn reads_framed_messages() {
        let body = br#"{"id":1}"#;
        let mut stream = format!("Content-Type: x\r\nContent-Length: {}\r\n\r\n", body.len()).into_bytes();
        stream.extend_from_slice(body);
        let mut from = BufReader::new(stream.as_slice());
        assert_eq!(read_message(&mut from).await.unwrap()["id"], 1);
        assert!(read_message(&mut from).await.is_none());
    }

    #[test]
    fn files_and_places() {
        let address = uri(Path::new(r"\\?\G:\My Code\a#.rs"));
        assert_eq!(address, "file:///G:/My%20Code/a%23.rs");
        assert_eq!(file_of(&address), "G:/My Code/a#.rs");
        assert_eq!(file_of("file:///g%3A/x.rs"), "g:/x.rs");
        assert_eq!(shown(Path::new(r"G:\My Code"), &address), "a#.rs");
        let text = "let xs = 1;\nlet é = x + 1;";
        assert_eq!(position(text, Some(1), "x").unwrap(), json!({"line": 1, "character": 8}));
        assert!(position(text, None, "y").is_err());
        let list = [json!({"severity": 2, "message": "unused"}), json!({"message": "broken"})];
        assert_eq!(describe(&list, false).unwrap(), "line 1: error: broken");
    }
}
