//! Agent tools. Every tool belongs to a class, and classes are gated per workspace.
use crate::{
    data, mcp, memory,
    store::{Approval, Perms, Skill, Store},
};
use regex::Regex;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

/// How many characters one `read_file` may return; follows the loaded model's context window.
static READ_BUDGET: AtomicUsize = AtomicUsize::new(24_000);
/// `window` is the context length in tokens.
pub fn set_read_budget(window: usize) {
    READ_BUDGET.store((window * 6 / 5).clamp(6_000, 30_000), Ordering::Relaxed);
}

/// The first of these argument names the model used (models disagree on what to call things).
pub fn arg<'a>(args: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().map(|k| &args[*k]).find(|v| !v.is_null())
}
pub const PATH_KEYS: &[&str] = &["path", "file_path", "filename", "file"];
pub const CONTENT_KEYS: &[&str] = &["content", "contents", "text"];
pub const OLD_KEYS: &[&str] = &["old", "old_string", "old_text"];
pub const NEW_KEYS: &[&str] = &["new", "new_string", "new_text"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Memory,
    Read,
    Write,
    Shell,
    Web,
    Browser,
    Computer,
    Mcp,
}

#[derive(Clone, Debug)]
pub struct ToolDef {
    pub name: String,
    pub desc: String,
    pub args: String,
    pub class: Class,
    pub mutating: bool,
}

pub use crate::calls::{parse_calls, parse_json, strip_calls, ToolCall};

pub struct Ctx {
    pub root: Option<PathBuf>,
    pub ws_id: Option<String>,
    pub conv_id: String,
    pub store: Store,
    /// the request being worked on, so its file changes can be taken back
    pub turn: i64,
}

fn d(name: &str, desc: &str, args: &str, class: Class, mutating: bool) -> ToolDef {
    ToolDef { name: name.into(), desc: desc.into(), args: args.into(), class, mutating }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Todo {
    pub task: String,
    pub status: String,
}

/// Accepts the shapes small models produce: a list, a JSON string of one, or bare strings.
pub fn parse_todos(args: &Value) -> Vec<Todo> {
    let mut v = if args["todos"].is_null() { args.clone() } else { args["todos"].clone() };
    if let Some(s) = v.as_str() {
        v = serde_json::from_str(s).unwrap_or(Value::Null);
    }
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|t| {
                    let task = t
                        .as_str()
                        .or_else(|| t["task"].as_str())
                        .or_else(|| t["content"].as_str())
                        .or_else(|| t["text"].as_str())?
                        .trim()
                        .to_string();
                    let status = match t["status"].as_str().unwrap_or("pending") {
                        "done" | "completed" | "complete" => "done",
                        "in_progress" | "active" | "doing" => "in_progress",
                        _ => "pending",
                    };
                    (!task.is_empty()).then(|| Todo { task, status: status.into() })
                })
                .take(30)
                .collect()
        })
        .unwrap_or_default()
}

pub fn catalog(perms: &Perms, has_ws: bool) -> Vec<ToolDef> {
    use Class::*;
    let mut v = vec![
        d("remember", "Save a durable fact about the user or project to long-term memory.", r#"{"fact":"...","scope":"global|workspace|conversation"}"#, Memory, false),
        d("recall", "Search everything remembered (all past messages, facts) for a topic.", r#"{"query":"..."}"#, Memory, false),
        d("todo_write", "Keep your task list for a job with several steps; the user sees it. Send the whole list every time.", r#"{"todos":[{"task":"...","status":"pending|in_progress|done"}]}"#, Memory, false),
        d("skill_list", "List saved skills.", "{}", Memory, false),
        d("skill_use", "Load a saved skill's full instructions by name, then follow them.", r#"{"name":"..."}"#, Memory, false),
        d("skill_create", "Save a reusable skill (create or update by name). Use after something worked and the user wants it reusable.", r#"{"name":"kebab-case-name","description":"one line: when to use it","instructions":"markdown steps with exact commands/tools, placeholders, checks and pitfalls","scope":"global|workspace"}"#, Memory, true),
        d("diagram", "Check that a Mermaid diagram draws (returns the error if not) and optionally save it in the workspace as .svg, .png or .mmd.", r#"{"source":"flowchart LR\n A-->B","save_as":"docs/flow.svg (optional)"}"#, Memory, false),
        d("schedule_task", "Make a request run later or repeatedly by itself, when the user asks for that. 'when' is one of: daily 08:00, weekdays 9am, every 2h, in 45m, at 17:30.", r#"{"when":"daily 08:00","prompt":"what to do, complete on its own"}"#, Memory, true),
    ];
    if has_ws && perms.read {
        v.push(d("list_dir", "List files in a workspace directory.", r#"{"path":"."}"#, Read, false));
        v.push(d(
            "read_file",
            "Read a text file in the workspace. Long files come in parts: pass start_line to continue.",
            r#"{"path":"src/main.rs","start_line":1}"#,
            Read,
            false,
        ));
        v.push(d(
            "search_files",
            "Regex search across workspace files.",
            r#"{"pattern":"TODO","path":"."}"#,
            Read,
            false,
        ));
    }
    if has_ws && perms.write {
        v.push(d(
            "write_file",
            "Create or overwrite a workspace file.",
            r#"{"path":"notes.md","content":"..."}"#,
            Write,
            true,
        ));
        v.push(d("edit_file", "Replace exact text in a workspace file. 'old' must be copied from the file and match one place (or set replace_all).", r#"{"path":"a.txt","old":"...","new":"...","replace_all":false}"#, Write, true));
    }
    if has_ws {
        v.extend(crate::git::defs(perms));
    }
    if has_ws && perms.shell {
        v.push(d(
            "run_command",
            "Run a PowerShell command with the workspace as working directory (60s limit).",
            r#"{"command":"git status"}"#,
            Shell,
            true,
        ));
    }
    if crate::studio::available() {
        v.extend(crate::studio::TOOLS.iter().map(|t| d(t.0, t.3, t.4, Memory, false)));
    }
    if perms.web {
        v.push(d(
            "web_search",
            "Search the web. Returns titles, addresses and short extracts; read a page with web_fetch.",
            r#"{"query":"...","time_range":"day|week|month|year (optional)"}"#,
            Web,
            false,
        ));
    }
    // reading a page belongs to searching as much as to driving a browser
    if perms.web || perms.browser {
        v.push(d("web_fetch", "Fetch a URL and return its readable text.", r#"{"url":"https://..."}"#, Web, false));
    }
    // with PC control on, the user's own browser is driven like any other app: two sets of tools for
    // the same job only confuse a model
    if perms.browser && !perms.computer {
        v.push(d(
            "browser_open",
            "Open a URL in the browser Nightperch controls (its own profile, not the user's sign-ins).",
            r#"{"url":"https://...","new_tab":false}"#,
            Browser,
            true,
        ));
        v.push(d("browser_look", "See the page: numbered controls, its text, and a picture.", "{}", Browser, false));
        v.push(d(
            "browser_click",
            "Click a control by its number from browser_look (or by visible text).",
            r#"{"element":3}"#,
            Browser,
            true,
        ));
        v.push(d(
            "browser_type",
            "Replace the text of a field (or pick a dropdown option); submit presses Enter.",
            r#"{"element":5,"text":"...","submit":true}"#,
            Browser,
            true,
        ));
        v.push(d(
            "browser_key",
            "Press a key: enter, tab, escape, up, down, pagedown...",
            r#"{"key":"escape"}"#,
            Browser,
            true,
        ));
        v.push(d(
            "browser_scroll",
            "Scroll the page by screens.",
            r#"{"direction":"down|up","amount":1}"#,
            Browser,
            false,
        ));
        v.push(d("browser_back", "Go back one page.", "{}", Browser, false));
        v.push(d("browser_tab", "Switch to another open tab by number.", r#"{"number":2}"#, Browser, false));
        v.push(d("browser_eval", "Evaluate JavaScript in the page.", r#"{"js":"document.title"}"#, Browser, true));
    }
    if perms.computer {
        v.push(d(
            "open_app",
            "Open any app, file, folder or website on the PC and bring it to the front.",
            r#"{"name":"steam"}  or  {"name":"youtube.com"}"#,
            Computer,
            true,
        ));
        v.push(d(
            "close_app",
            "Close an app or window, as its close button would.",
            r#"{"name":"firefox"}"#,
            Computer,
            true,
        ));
        v.push(d(
            "window",
            "Switch to, minimize, maximize or place a window.",
            r#"{"name":"firefox","action":"focus|minimize|maximize|restore|left|right"}"#,
            Computer,
            false,
        ));
        v.push(d("list_windows", "List what is open.", "{}", Computer, false));
        v.push(d("look", "Read the front window: its numbered controls (and a screenshot).", "{}", Computer, false));
        v.push(d(
            "click",
            "Click a control by its name or its number from look.",
            r#"{"target":"Reload"}  or  {"element":4,"double":false,"button":"left|right"}"#,
            Computer,
            true,
        ));
        v.push(d(
            "type_text",
            "Type text, into a named or numbered control if given; enter presses Enter after.",
            r#"{"text":"cats","into":"Search","enter":true}"#,
            Computer,
            true,
        ));
        v.push(d(
            "press_keys",
            "Press keys or shortcuts; separate several with commas.",
            r#"{"keys":"ctrl+t"}"#,
            Computer,
            true,
        ));
        v.push(d(
            "scroll",
            "Scroll the front window.",
            r#"{"direction":"down|up|left|right","amount":4}"#,
            Computer,
            false,
        ));
        v.push(d("drag", "Drag from one control to another.", r#"{"from":3,"to":9}"#, Computer, true));
        v.push(d("system", "Volume, music and desktop controls.", r#"{"action":"volume_up|volume_down|mute|play_pause|next_track|previous_track|show_desktop|lock","amount":10}"#, Computer, true));
        v.push(d(
            "point",
            "Show the user where something is by drawing on their screen, without touching it.",
            r#"{"target":"Settings","note":"click here"}"#,
            Computer,
            false,
        ));
        v.push(d("wait", "Wait for something to load, then look.", r#"{"seconds":3}"#, Computer, false));
    }
    if perms.mcp {
        for t in mcp::tools() {
            v.push(d(
                &format!("mcp__{}__{}", sanitize(&t.server), t.name),
                &t.description.chars().take(220).collect::<String>(),
                &compact_schema(&t.schema),
                Mcp,
                true,
            ));
        }
    }
    v
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect()
}
/// Argument names and types, with the required ones marked, so the model does not have to guess.
fn compact_schema(s: &Value) -> String {
    let required: Vec<&str> =
        s["required"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    let m: serde_json::Map<String, Value> = s["properties"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(k, v)| {
            let mut t = match v["enum"].as_array() {
                Some(e) => e.iter().filter_map(Value::as_str).take(8).collect::<Vec<_>>().join("|"),
                None => v["type"].as_str().unwrap_or("any").to_string(),
            };
            if required.contains(&k.as_str()) {
                t.push_str(" (required)");
            }
            (k.clone(), json!(t))
        })
        .collect();
    Value::Object(m).to_string()
}

/// Small models reach for names that sound right. Take them to the tool they meant.
pub fn canonical(c: &mut ToolCall) {
    let (to, extra): (&str, Option<(&str, &str)>) = match c.name.as_str() {
        "browser_close" | "close_window" | "close" | "close_application" | "quit_app" | "kill_app" | "exit_app" => {
            ("close_app", None)
        }
        "launch_app" | "start_app" | "launch" | "open" | "open_application" | "open_url" | "open_website"
        | "browser_open" => ("open_app", None),
        "focus_window" | "focus" | "switch_to" | "switch_window" | "activate_window" => {
            ("window", Some(("action", "focus")))
        }
        "minimize_window" | "minimize" => ("window", Some(("action", "minimize"))),
        "maximize_window" | "maximize" => ("window", Some(("action", "maximize"))),
        "type" | "type_in" | "write_text" | "browser_type" => ("type_text", None),
        "press" | "key" | "press_key" | "hotkey" | "browser_key" => ("press_keys", None),
        "screenshot" | "see_screen" | "look_at_screen" | "browser_look" => ("look", None),
        "click_element" | "browser_click" => ("click", None),
        "browser_scroll" => ("scroll", None),
        "volume" | "set_volume" | "media" => ("system", None),
        _ => return,
    };
    c.name = to.into();
    if let Some((k, v)) = extra {
        if c.args[k].is_null() {
            c.args[k] = v.into();
        }
    }
    if to == "press_keys" && c.args["keys"].is_null() && !c.args["key"].is_null() {
        c.args["keys"] = c.args["key"].clone();
    }
}

/// Everything a call would do, for the person deciding whether to allow it.
pub fn in_full(c: &ToolCall) -> String {
    match c.args.as_object() {
        Some(o) => o
            .iter()
            .map(|(k, v)| match v.as_str() {
                Some(s) if o.len() == 1 => s.to_string(),
                Some(s) => format!("{k}: {s}"),
                None => format!("{k}: {v}"),
            })
            .collect::<Vec<_>>()
            .join("\n"),
        None => c.args.to_string(),
    }
}

/// An address on this PC or the local network.
pub fn is_local_url(url: &str) -> bool {
    let url = url.trim();
    let url = if url.contains("://") { url.to_string() } else { format!("https://{url}") };
    reqwest::Url::parse(&url).ok().and_then(|u| u.host_str().map(is_local_host)).unwrap_or(false)
}

fn is_local_host(host: &str) -> bool {
    let host = host.trim_start_matches('[').trim_end_matches(']').trim_end_matches('.').to_lowercase();
    match host.parse::<std::net::IpAddr>() {
        Ok(ip) => is_private(ip),
        Err(_) => {
            host == "localhost"
                || !host.contains('.')
                || [".localhost", ".local", ".lan", ".internal", ".home.arpa"].iter().any(|s| host.ends_with(s))
        }
    }
}

fn is_private(ip: std::net::IpAddr) -> bool {
    use std::net::IpAddr;
    match ip {
        IpAddr::V4(a) => {
            a.is_private()
                || a.is_loopback()
                || a.is_link_local()
                || a.is_unspecified()
                || a.is_broadcast()
                || a.octets()[0] == 0
                || (a.octets()[0] == 100 && (64..128).contains(&a.octets()[1]))
        }
        IpAddr::V6(a) => a.to_ipv4_mapped().map(|v4| is_private(IpAddr::V4(v4))).unwrap_or_else(|| {
            a.is_loopback()
                || a.is_unspecified()
                || (a.segments()[0] & 0xfe00) == 0xfc00
                || (a.segments()[0] & 0xffc0) == 0xfe80
        }),
    }
}

/// Name lookups for a page on the internet, which must not lead back into the local network.
struct PublicOnly;
impl reqwest::dns::Resolve for PublicOnly {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async move {
            let found: Vec<std::net::SocketAddr> =
                tokio::net::lookup_host((name.as_str(), 0)).await?.filter(|a| !is_private(a.ip())).collect();
            if found.is_empty() {
                return Err("that name leads to a local address".into());
            }
            Ok(Box::new(found.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

/// A local address was asked for by name (and approved); anything else stays on the internet,
/// redirects included.
fn fetch_client(url: &str) -> Result<reqwest::Client, String> {
    if is_local_url(url) {
        return Ok(crate::llm::http());
    }
    let redirects = reqwest::redirect::Policy::custom(|a| {
        if a.previous().len() > 8 {
            a.error("too many redirects")
        } else if a.url().host_str().is_some_and(is_local_host) {
            a.error("redirected to a local address")
        } else {
            a.follow()
        }
    });
    reqwest::Client::builder()
        .redirect(redirects)
        .dns_resolver(std::sync::Arc::new(PublicOnly))
        .build()
        .map_err(|e| e.to_string())
}

/// Whether `url` stands whole somewhere in `text`: in what the user wrote, or in what a search or
/// a page returned.
pub fn url_appears_in(url: &str, text: &str) -> bool {
    let bare = |u: &str| u.split_once("://").map_or(u, |x| x.1).trim_end_matches('/').to_string();
    let wanted = bare(url.trim());
    if wanted.is_empty() {
        return false;
    }
    let part = |c: char| c.is_ascii_alphanumeric() || "-_~%?#&=+@:/.".contains(c);
    text.match_indices(&wanted).any(|(i, m)| {
        let before = &text[..i];
        let starts = before.ends_with("://") || !before.ends_with(part);
        let mut after = text[i + m.len()..].trim_start_matches('/').chars();
        // a full stop or a colon that only ends a sentence is not more of the address
        let ends = match after.next() {
            None => true,
            Some('.' | ':' | '?') => after.next().is_none_or(char::is_whitespace),
            Some(c) => !part(c),
        };
        starts && ends
    })
}

/// Whether an address has room in it to carry something away: a query, or a long stretch of path
/// or host name.
pub fn url_carries_data(url: &str) -> bool {
    let full = if url.contains("://") { url.to_string() } else { format!("https://{url}") };
    let Ok(u) = reqwest::Url::parse(&full) else { return true };
    u.query().is_some()
        || u.fragment().is_some()
        || !u.username().is_empty()
        || u.password().is_some()
        || u.path().len() > 80
        || u.path_segments().is_some_and(|mut s| s.any(|p| p.len() > 40))
        || u.host_str().is_some_and(|h| h.split('.').any(|label| label.len() > 30))
}

/// The words asked of a search engine, if the address is one of its results pages.
pub fn searched_for(url: &str) -> Option<String> {
    let url = url.trim();
    let url = if url.contains("://") { url.to_string() } else { format!("https://{url}") };
    let u = reqwest::Url::parse(&url).ok()?;
    let host = u.host_str()?.trim_start_matches("www.");
    let engine = host.starts_with("google.") || ["bing.com", "duckduckgo.com", "html.duckduckgo.com", "search.brave.com"].contains(&host);
    let results = ["/", "/search", "/html", "/html/"].contains(&u.path());
    let query = u.query_pairs().find(|(k, _)| k == "q")?.1.trim().to_string();
    (engine && results && !query.is_empty()).then_some(query)
}

pub fn needs_approval(def: &ToolDef, perms: &Perms) -> bool {
    perms.approval == Approval::Ask && (def.mutating || matches!(def.class, Class::Mcp))
}

pub fn prompt(defs: &[ToolDef], skills: &[Skill]) -> String {
    let mut s = String::from("## Tools\nTo use a tool, reply with ONLY a tool call block (you may write one short sentence before it), then stop and wait for the result:\n<tool_call>{\"name\":\"tool_name\",\"arguments\":{...}}</tool_call>\nResults arrive in a <tool_result> message. Chain calls until the task is done, then answer normally. Never invent results.\n\nAvailable tools:\n");
    for t in defs {
        s.push_str(&format!("- {} {} — {}\n", t.name, t.args, t.desc));
    }
    if !skills.is_empty() {
        s.push_str(
            "\n## Skills you have\nReusable procedures. If one matches the task, call skill_use first and follow it.\n",
        );
        for k in skills {
            s.push_str(&format!("- {}: {}\n", k.name, k.description));
        }
    }
    s
}

pub fn describe(c: &ToolCall) -> String {
    let a = c.args.to_string();
    let a: String = a.chars().take(160).collect();
    format!("{} {}", c.name, a)
}

/// Refuse writes into `.git`, however the folder is spelled.
fn writable(root: &Path, rel: &str) -> Result<(), String> {
    let full = resolve(root, rel)?;
    let base = std::fs::canonicalize(root).map_err(|e| e.to_string())?;
    let below = full.strip_prefix(&base).unwrap_or(&full);
    let inside_git = below.components().any(|part| {
        let part = part.as_os_str().to_string_lossy().to_lowercase();
        part.trim_end_matches(['.', ' ']) == ".git" || part.starts_with("git~") || part.contains(':')
    });
    if inside_git {
        Err("files inside .git cannot be written; use the git tools".into())
    } else {
        Ok(())
    }
}

pub(crate) fn resolve(root: &Path, rel: &str) -> Result<PathBuf, String> {
    use std::path::Component;
    let root_c = std::fs::canonicalize(root).map_err(|e| format!("workspace folder unavailable: {e}"))?;
    let rel = rel.trim();
    if rel.is_empty() {
        return Err("'path' is required".into());
    }
    let outside = || format!("'{rel}' is outside the workspace — access denied");
    // refused before it is looked at: merely opening a network path can give away a sign-in
    if rel.starts_with("\\\\") || rel.starts_with("//") {
        return Err(outside());
    }
    let p = Path::new(rel);
    // settle every `.` and `..` first, so nothing can climb out through a folder that does not exist yet
    let mut clean = PathBuf::new();
    for c in (if p.is_absolute() { p.to_path_buf() } else { root_c.join(p) }).components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !clean.pop() {
                    return Err(outside());
                }
            }
            other => clean.push(other),
        }
    }
    // then resolve the deepest part that exists, so a link or junction pointing elsewhere is caught
    let mut anc = clean.clone();
    let mut rest = vec![];
    while anc.symlink_metadata().is_err() {
        rest.push(anc.file_name().ok_or_else(outside)?.to_os_string());
        if !anc.pop() {
            return Err(outside());
        }
    }
    let mut real =
        std::fs::canonicalize(&anc).map_err(|_| format!("'{rel}' goes through a link that leads nowhere"))?;
    for part in rest.iter().rev() {
        real.push(part);
    }
    if real.starts_with(&root_c) {
        Ok(real)
    } else {
        Err(outside())
    }
}

fn clip(s: String, n: usize) -> String {
    match s.char_indices().nth(n) {
        None => s,
        Some((i, _)) => format!("{}\n…[output truncated]", &s[..i]),
    }
}

const MAX_FILE: u64 = 10_000_000;

struct TextFile {
    text: String,
    bom: bool,
    utf16: bool,
    lossy: bool,
}
impl TextFile {
    fn crlf(&self) -> bool {
        self.text.contains("\r\n")
    }
    /// Back to bytes in the encoding the file came in.
    fn bytes(&self, text: &str) -> Vec<u8> {
        if self.utf16 {
            return [0xFF, 0xFE].into_iter().chain(text.encode_utf16().flat_map(u16::to_le_bytes)).collect();
        }
        let mut out = if self.bom { vec![0xEF, 0xBB, 0xBF] } else { vec![] };
        out.extend_from_slice(text.as_bytes());
        out
    }
}

fn read_text_file(p: &Path, shown: &str) -> Result<TextFile, String> {
    let m = std::fs::metadata(p).map_err(|e| format!("cannot open '{shown}': {e}"))?;
    if m.is_dir() {
        return Err(format!("'{shown}' is a folder; use list_dir"));
    }
    if m.len() > MAX_FILE {
        return Err(format!(
            "'{shown}' is {} — too large to open here; use search_files or run_command to look inside it",
            crate::hf::human(m.len())
        ));
    }
    let b = std::fs::read(p).map_err(|e| format!("cannot read '{shown}': {e}"))?;
    if b.starts_with(&[0xFF, 0xFE]) {
        let units: Vec<u16> = b[2..].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        return Ok(TextFile { text: String::from_utf16_lossy(&units), bom: false, utf16: true, lossy: false });
    }
    if b.contains(&0) {
        return Err("binary file".into());
    }
    let bom = b.starts_with(&[0xEF, 0xBB, 0xBF]);
    let body = if bom { &b[3..] } else { &b[..] };
    Ok(match std::str::from_utf8(body) {
        Ok(s) => TextFile { text: s.to_string(), bom, utf16: false, lossy: false },
        Err(_) => TextFile { text: String::from_utf8_lossy(body).into_owned(), bom, utf16: false, lossy: true },
    })
}

/// Write beside the target and swap it in, so a crash or a full disk never leaves half a file.
fn write_atomic(p: &Path, bytes: &[u8]) -> Result<(), String> {
    let name = p.file_name().ok_or("bad file name")?.to_string_lossy();
    let tmp = p.with_file_name(format!(".{name}.{}.cytmp", data::new_id()));
    let swapped = std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, p));
    if let Err(e) = swapped {
        let _ = std::fs::remove_file(&tmp);
        // another program can hold a file open in a way that blocks the swap but not a plain write
        std::fs::write(p, bytes).map_err(|_| format!("could not write {name}: {e}"))?;
    }
    Ok(())
}

/// One page of a file, whole lines only, with directions to the next page.
fn page(text: &str, start: usize, end: usize, budget: usize, path: &str) -> String {
    let total = text.lines().count();
    if start <= 1 && end >= total && text.len() <= budget {
        return text.to_string();
    }
    if start > total {
        return format!("[{path} has only {total} lines]");
    }
    let (mut out, mut last) = (String::new(), start - 1);
    for (i, l) in text.split_inclusive('\n').enumerate().skip(start - 1) {
        if i + 1 > end || (!out.is_empty() && out.len() + l.len() > budget) {
            break;
        }
        out.push_str(&clip(l.to_string(), budget));
        last = i + 1;
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    let more = if last < total { format!(" Continue with start_line {}.", last + 1) } else { String::new() };
    format!("{out}[lines {start}-{last} of {total}.{more}]")
}

/// Where `old` sits in `text` when only trailing spaces differ: byte ranges of whole-line matches.
fn loose_matches(text: &str, old: &str) -> Vec<(usize, usize)> {
    let want: Vec<&str> = old.lines().map(str::trim_end).collect();
    if want.is_empty() || want.iter().all(|l| l.is_empty()) {
        return vec![];
    }
    let mut at = vec![0];
    let have: Vec<&str> = text.split_inclusive('\n').inspect(|l| at.push(at.last().unwrap() + l.len())).collect();
    let mut found = vec![];
    let mut i = 0;
    while i + want.len() <= have.len() {
        if (0..want.len()).all(|k| have[i + k].trim_end() == want[k]) {
            let last = i + want.len() - 1;
            let mut end = at[last + 1];
            // keep the file's line break unless `old` asked to replace it too
            if !old.ends_with('\n') {
                end -= have[last].len() - have[last].trim_end_matches(['\r', '\n']).len();
            }
            found.push((at[i], end));
            i += want.len();
        } else {
            i += 1;
        }
    }
    found
}

/// The new text of a file after replacing `old`, with the file's own line endings.
fn apply_edit(text: &str, old: &str, new: &str, all: bool) -> Result<(String, usize), String> {
    let crlf = text.contains("\r\n");
    let fit = |s: &str| if crlf { s.replace("\r\n", "\n").replace('\n', "\r\n") } else { s.replace("\r\n", "\n") };
    let (mut find, put) = (old.to_string(), fit(new));
    if !text.contains(&find) {
        find = fit(old);
    }
    let exact = text.matches(&find).count();
    if exact == 1 || (exact > 1 && all) {
        return Ok((if all { text.replace(&find, &put) } else { text.replacen(&find, &put, 1) }, exact));
    }
    if exact > 1 {
        return Err(format!("'old' text must match exactly once (found {exact}). Include more of the surrounding lines, or set replace_all to true."));
    }
    let loose = loose_matches(text, old);
    if loose.len() == 1 || (loose.len() > 1 && all) {
        let mut out = text.to_string();
        for &(a, b) in loose.iter().rev() {
            out.replace_range(a..b, &put);
        }
        return Ok((out, loose.len()));
    }
    let hint = old.lines().map(str::trim).find(|l| l.len() > 3).and_then(|first| text.lines().position(|l| l.trim() == first).map(|i| format!(" Its first line is at line {} but the lines after it (or the indentation) differ; read_file from there and copy the text exactly.", i + 1)))
        .unwrap_or_else(|| " None of it was found; read the file again and copy the text exactly.".into());
    Err(format!("'old' text must match exactly once (found {}).{hint}", loose.len()))
}

fn search(root: &Path, base: &Path, re: &Regex) -> String {
    let (mut out, mut scanned) = (vec![], 0usize);
    let walk = walkdir::WalkDir::new(base).sort_by_file_name().into_iter().filter_entry(|e| {
        e.depth() == 0
            || !matches!(
                e.file_name().to_string_lossy().as_ref(),
                ".git" | "node_modules" | "target" | ".tools" | "__pycache__"
            )
    });
    'files: for e in walk.filter_map(|e| e.ok()).filter(|e| e.file_type().is_file()) {
        if e.metadata().map(|m| m.len() > 2_000_000).unwrap_or(true) {
            continue;
        }
        scanned += 1;
        if scanned > 20_000 {
            out.push("[stopped after 20000 files; narrow the path]".into());
            break;
        }
        let Ok(b) = std::fs::read(e.path()) else { continue };
        if b.contains(&0) {
            continue;
        }
        for (i, l) in String::from_utf8_lossy(&b).lines().enumerate() {
            if !re.is_match(l) {
                continue;
            }
            out.push(format!(
                "{}:{}: {}",
                e.path().strip_prefix(root).unwrap_or(e.path()).display(),
                i + 1,
                l.trim().chars().take(180).collect::<String>()
            ));
            if out.len() >= 80 {
                out.push("[first 80 matches; narrow the pattern or path for more]".into());
                break 'files;
            }
        }
    }
    if out.is_empty() {
        "No matches.".into()
    } else {
        out.join("\n")
    }
}

async fn web_fetch(url: &str) -> Result<String, String> {
    use futures::StreamExt;
    let url = url.trim();
    if url.is_empty() {
        return Err("'url' is required".into());
    }
    let url = if url.contains("://") { url.to_string() } else { format!("https://{url}") };
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("only http and https addresses can be fetched".into());
    }
    let r = fetch_client(&url)?
        .get(&url)
        .timeout(std::time::Duration::from_secs(30))
        .header("User-Agent", "Mozilla/5.0 Nightperch")
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = r.status();
    let kind = r.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_lowercase();
    if ["image/", "audio/", "video/", "application/zip", "application/octet-stream", "application/pdf"]
        .iter()
        .any(|k| kind.starts_with(k))
    {
        return Err(format!("that address is a {kind} file, not a readable page"));
    }
    let (mut body, mut stream) = (Vec::new(), r.bytes_stream());
    while let Some(c) = stream.next().await {
        body.extend_from_slice(&c.map_err(|e| e.to_string())?);
        if body.len() > 3_000_000 {
            break;
        }
    }
    let body = String::from_utf8_lossy(&body);
    let text = clip(
        if kind.contains("html") || body.trim_start().starts_with('<') {
            html_to_text(&body)
        } else {
            body.into_owned()
        },
        12000,
    );
    if status.is_success() {
        Ok(text)
    } else {
        Err(format!("HTTP {status}\n{}", clip(text, 1500)))
    }
}

/// Run a tool, remembering how any file it changes was before.
pub async fn execute(c: &ToolCall, cx: &Ctx, perms: &Perms) -> Result<String, String> {
    let key = match c.name.as_str() {
        "write_file" | "edit_file" => Some(PATH_KEYS),
        "diagram" => Some(&["save_as"][..]),
        _ => None,
    };
    let target = key
        .and_then(|k| arg(&c.args, k))
        .and_then(Value::as_str)
        .filter(|p| !p.trim().is_empty())
        .zip(cx.root.as_ref())
        .and_then(|(p, r)| resolve(r, p).ok());
    let before = target.as_ref().and_then(|p| crate::rewind::snapshot(p).ok());
    let result = run(c, cx, perms).await;
    if let (true, Some(p), Some(before)) = (result.is_ok(), target, before) {
        if let Ok(after) = crate::rewind::snapshot(&p) {
            crate::rewind::record(&cx.conv_id, cx.turn, &p, before, after);
        }
    }
    result
}

async fn run(c: &ToolCall, cx: &Ctx, perms: &Perms) -> Result<String, String> {
    let a = &c.args;
    let s = |k: &str| a[k].as_str().unwrap_or("").to_string();
    let need = |keys: &[&str]| {
        arg(a, keys)
            .and_then(Value::as_str)
            .filter(|v| !v.trim().is_empty())
            .map(str::to_string)
            .ok_or_else(|| format!("'{}' is required", keys[0]))
    };
    let path_arg = || need(PATH_KEYS);
    let dir_arg =
        || arg(a, PATH_KEYS).and_then(Value::as_str).filter(|v| !v.trim().is_empty()).unwrap_or(".").to_string();
    let root = || cx.root.clone().ok_or_else(|| "no workspace is attached to this conversation".to_string());
    // the repository's own workings are not the model's to write: a hook or setting there runs programs
    let written = match c.name.as_str() {
        "write_file" | "edit_file" => arg(a, PATH_KEYS),
        "diagram" => a.get("save_as"),
        _ => None,
    };
    if let (Some(p), Some(r)) = (written.and_then(Value::as_str).filter(|p| !p.trim().is_empty()), cx.root.as_ref()) {
        writable(r, p)?;
    }
    // defence in depth: refuse anything the gate doesn't allow even if the model asks
    let allowed = catalog(perms, cx.root.is_some());
    if !allowed.iter().any(|t| t.name == c.name) {
        return Err(format!("tool '{}' is not available in this conversation", c.name));
    }
    if crate::studio::is_tool(&c.name) {
        return crate::studio::run(&c.name, a).await;
    }
    match c.name.as_str() {
        "remember" => {
            let (scope, sid) = match s("scope").as_str() {
                "workspace" if cx.ws_id.is_some() => ("workspace", cx.ws_id.clone().unwrap()),
                "conversation" => ("conversation", cx.conv_id.clone()),
                _ => ("global", String::new()),
            };
            let f = s("fact");
            if f.trim().len() < 3 {
                return Err("fact is empty".into());
            }
            Ok(if cx.store.add_fact(scope, &sid, f.trim()) {
                format!("Remembered ({scope}): {f}")
            } else {
                "Already remembered.".into()
            })
        }
        "recall" => {
            let q = s("query");
            let convs: Vec<String> = cx
                .store
                .conversations()
                .into_iter()
                .filter(|c| c.id == cx.conv_id || (cx.ws_id.is_some() && c.ws_id == cx.ws_id))
                .map(|c| c.id)
                .collect();
            let mut hits = vec![];
            for id in memory::hybrid(&cx.store, &q, &convs, 8) {
                if let Some(m) = cx.store.message_by_id(id) {
                    hits.push(format!("[{} #{}] {}", m.role, m.id, m.content.chars().take(500).collect::<String>()));
                }
            }
            let qv = memory::embed(&q);
            for f in cx.store.facts_for(cx.ws_id.as_deref(), &cx.conv_id) {
                if memory::cosine(&qv, &memory::embed(&f.text)) > 0.2 {
                    hits.push(format!("[fact] {}", f.text));
                }
            }
            Ok(if hits.is_empty() { "Nothing relevant found.".into() } else { hits.join("\n") })
        }
        "todo_write" => {
            let list = parse_todos(a);
            if list.is_empty() {
                return Err(r#"send the whole list as {"todos":[{"task":"...","status":"pending"}]}"#.into());
            }
            cx.store.kv_set(&format!("todos:{}", cx.conv_id), &serde_json::to_string(&list).unwrap_or_default());
            let done = list.iter().filter(|t| t.status == "done").count();
            Ok(format!("Task list updated: {done} of {} done.", list.len()))
        }
        "skill_list" => {
            let k = visible_skills(&cx.store, cx.ws_id.as_deref());
            Ok(if k.is_empty() {
                "No skills saved yet.".into()
            } else {
                k.iter().map(|k| format!("- {}: {}", k.name, k.description)).collect::<Vec<_>>().join("\n")
            })
        }
        "skill_use" => {
            let n = s("name");
            let k = visible_skills(&cx.store, cx.ws_id.as_deref())
                .into_iter()
                .find(|k| k.name.eq_ignore_ascii_case(n.trim()))
                .ok_or(format!("no skill named '{n}'. Call skill_list."))?;
            cx.store.bump_skill(&k.name);
            Ok(format!(
                "# Skill: {}\n{}\n\n{}\n\nFollow these instructions now.",
                k.name, k.description, k.instructions
            ))
        }
        "skill_create" => {
            let name = crate::skills::normalize_name(&s("name"));
            let (desc, ins) = (s("description"), s("instructions"));
            if name.is_empty() {
                return Err("name is required".into());
            }
            if desc.trim().len() < 8 {
                return Err("description must say when the skill should be used".into());
            }
            if ins.trim().len() < 30 {
                return Err("instructions are too short to be useful; include concrete steps".into());
            }
            let scope = if s("scope") == "workspace" && cx.ws_id.is_some() {
                cx.ws_id.clone().unwrap()
            } else {
                "global".into()
            };
            if cx.store.skills().iter().any(|k| k.name.eq_ignore_ascii_case(&name) && k.source != "ai") {
                return Err(format!("'{name}' is a skill the user has; save yours under another name"));
            }
            let replaced = cx.store.upsert_skill(&name, desc.trim(), ins.trim(), &scope, "ai");
            Ok(format!(
                "Skill '{name}' {} ({} scope). It is now available in every future conversation{}.",
                if replaced { "updated" } else { "saved" },
                if scope == "global" { "global" } else { "workspace" },
                if scope == "global" { "" } else { " in this workspace" }
            ))
        }
        "list_dir" => {
            let p = resolve(&root()?, &dir_arg())?;
            let mut rows: Vec<String> = std::fs::read_dir(&p)
                .map_err(|e| e.to_string())?
                .filter_map(|e| e.ok())
                .map(|e| {
                    let m = e.metadata().ok();
                    let dir = m.as_ref().map(|m| m.is_dir()).unwrap_or(false);
                    format!(
                        "{}{}",
                        e.file_name().to_string_lossy(),
                        if dir { "/".to_string() } else { format!("  ({} B)", m.map(|m| m.len()).unwrap_or(0)) }
                    )
                })
                .collect();
            rows.sort();
            Ok(if rows.is_empty() { "(empty folder)".into() } else { clip(rows.join("\n"), 6000) })
        }
        "read_file" => {
            let shown = path_arg()?;
            let p = resolve(&root()?, &shown)?;
            let f = read_text_file(&p, &shown)?;
            if f.text.is_empty() {
                return Ok("(empty file)".into());
            }
            let num = |keys: &[&str]| {
                arg(a, keys).and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())))
            };
            let start = num(&["start_line", "start", "offset"]).unwrap_or(1).max(1) as usize;
            let end = num(&["end_line", "end"]).map(|n| n as usize).unwrap_or(usize::MAX).max(start);
            let note =
                if f.lossy { "\n[this file is not valid UTF-8; unreadable bytes are shown as \u{FFFD}]" } else { "" };
            Ok(format!("{}{note}", page(&f.text, start, end, READ_BUDGET.load(Ordering::Relaxed), &shown)))
        }
        "search_files" => {
            let r = std::fs::canonicalize(root()?).map_err(|e| e.to_string())?;
            let base = resolve(&r, &dir_arg())?;
            if !base.exists() {
                return Err(format!("'{}' does not exist", dir_arg()));
            }
            let re = Regex::new(&need(&["pattern", "query", "regex"])?).map_err(|e| format!("bad regex: {e}"))?;
            tokio::task::spawn_blocking(move || search(&r, &base, &re)).await.map_err(|e| e.to_string())
        }
        "diagram" => {
            let source = need(&["source", "code", "diagram", "mermaid"])?;
            let source = source.trim().trim_start_matches("```mermaid").trim_matches('`').trim().to_string();
            let d =
                crate::mermaid::render(source.clone()).await.map_err(|e| format!("The diagram does not draw: {e}"))?;
            let save = s("save_as");
            if save.trim().is_empty() {
                return Ok(format!("The diagram draws ({}x{}). Show it by putting the same source in a ```mermaid block in your answer.", d.width, d.height));
            }
            if !perms.write {
                return Err("writing files is not allowed in this conversation".into());
            }
            let p = resolve(&root()?, &save)?;
            if let Some(par) = p.parent() {
                std::fs::create_dir_all(par).map_err(|e| e.to_string())?;
            }
            let bytes = match p.extension().and_then(|x| x.to_str()).map(str::to_lowercase).as_deref() {
                Some("svg") => std::fs::read(&d.svg),
                Some("png") => std::fs::read(&d.png),
                Some("mmd" | "mermaid") => Ok(source.into_bytes()),
                _ => return Err("save_as must end in .svg, .png or .mmd".into()),
            }
            .map_err(|e| e.to_string())?;
            write_atomic(&p, &bytes)?;
            Ok(format!("Saved the diagram to {save}."))
        }
        "schedule_task" => {
            let (when, next, extra) = crate::schedule::parse(
                &format!("{} {}", need(&["when", "time", "schedule"])?, s("prompt")),
                chrono::Local::now(),
            )
            .ok_or("'when' must be like: daily 08:00, weekdays 9am, every 2h, in 45m, at 17:30")?;
            if extra.trim().is_empty() {
                return Err("'prompt' is required".into());
            }
            let mut jobs: Vec<crate::schedule::Job> =
                cx.store.kv_get("schedules").and_then(|j| serde_json::from_str(&j).ok()).unwrap_or_default();
            let job = crate::schedule::Job {
                id: data::new_id(),
                prompt: extra,
                when,
                next,
                enabled: true,
                ws_id: cx.ws_id.clone(),
                last: None,
            };
            let said = format!(
                "Scheduled ({}). The user can see and remove it with /schedule.",
                crate::schedule::describe(&job)
            );
            jobs.push(job);
            cx.store.kv_set("schedules", &serde_json::to_string(&jobs).map_err(|e| e.to_string())?);
            Ok(said)
        }
        "write_file" => {
            let shown = path_arg()?;
            let p = resolve(&root()?, &shown)?;
            // a missing argument must never empty a file
            let content = match arg(a, CONTENT_KEYS) {
                Some(Value::String(s)) => s.clone(),
                Some(v @ (Value::Object(_) | Value::Array(_))) => serde_json::to_string_pretty(v).unwrap_or_default(),
                _ => return Err("'content' is required: send the complete text of the file".into()),
            };
            if p.is_dir() {
                return Err(format!("'{shown}' is a folder"));
            }
            if let Some(par) = p.parent() {
                std::fs::create_dir_all(par).map_err(|e| e.to_string())?;
            }
            let old = read_text_file(&p, &shown).ok();
            // overwriting keeps the line endings and encoding the file already had
            let body = if old.as_ref().is_some_and(TextFile::crlf) {
                content.replace("\r\n", "\n").replace('\n', "\r\n")
            } else {
                content
            };
            let bytes = old.as_ref().map(|f| f.bytes(&body)).unwrap_or_else(|| body.clone().into_bytes());
            write_atomic(&p, &bytes)?;
            let (a, r) = diff_counts(old.as_ref().map(|f| f.text.as_str()).unwrap_or(""), &body);
            Ok(format!("Wrote {shown} ({} bytes) [+{a} -{r}]", bytes.len()))
        }
        "edit_file" => {
            let shown = path_arg()?;
            let p = resolve(&root()?, &shown)?;
            let f = read_text_file(&p, &shown)?;
            if f.lossy {
                return Err(format!("'{shown}' is not valid UTF-8; editing it here would damage it"));
            }
            let old = arg(a, OLD_KEYS)
                .and_then(Value::as_str)
                .filter(|v| !v.is_empty())
                .ok_or("'old' is required: the exact text to replace")?;
            let new = arg(a, NEW_KEYS)
                .and_then(Value::as_str)
                .ok_or("'new' is required (send an empty string to delete the old text)")?;
            let all = a["replace_all"].as_bool().unwrap_or(false) || a["replace_all"] == "true";
            let (next, n) = apply_edit(&f.text, old, new, all)?;
            write_atomic(&p, &f.bytes(&next))?;
            let (add, del) = diff_counts(&f.text, &next);
            Ok(format!(
                "Edit applied to {shown}{}. [+{add} -{del}]",
                if n > 1 { format!(" in {n} places") } else { String::new() }
            ))
        }
        n if n.starts_with("git_") => {
            let r = root()?;
            let (name, args, perms) = (n.to_string(), a.clone(), perms.clone());
            let conv = cx.conv_id.clone();
            let turn = cx.turn;
            tokio::task::spawn_blocking(move || {
                // what a command does to the files can be rewound, the same as run_command
                let before = crate::git::touches_files(&name).then(|| crate::rewind::scan(&r).ok()).flatten();
                let result = crate::git::run(&name, &args, &r, &perms);
                if let Some(before) = before {
                    if let Ok(after) = crate::rewind::scan(&r) {
                        let _ = crate::rewind::record_tree(&conv, turn, &before, &after);
                    }
                }
                result
            })
            .await
            .map_err(|e| e.to_string())?
        }
        "run_command" => {
            let r = root()?;
            let command = need(&["command", "cmd"])?;
            // the workspace is looked over before and after, so Rewind covers what the command did
            let look = |r: PathBuf| async move {
                tokio::task::spawn_blocking(move || crate::rewind::scan(&r))
                    .await
                    .map_err(|e| e.to_string())
                    .and_then(|x| x)
            };
            let before = look(r.clone()).await;
            let result = ps(&command, Some(&r), 60).await;
            let note = match before {
                Ok(before) => match look(r.clone()).await {
                    Ok(after) => {
                        let lost = crate::rewind::record_tree(&cx.conv_id, cx.turn, &before, &after);
                        (!lost.is_empty()).then(|| {
                            format!(
                                "{} changed file(s) are too large or locked to undo, such as {}",
                                lost.len(),
                                lost[0].display()
                            )
                        })
                    }
                    Err(e) => Some(format!("this command cannot be undone: {e}")),
                },
                Err(e) => Some(format!("this command cannot be undone: {e}")),
            };
            match note {
                Some(n) => result.map(|s| format!("{s}\n(Rewind: {n}.)")).map_err(|s| format!("{s}\n(Rewind: {n}.)")),
                None => result,
            }
        }
        "web_search" => {
            let count = arg(a, &["count", "max_results"])
                .and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())))
                .unwrap_or(8);
            crate::search::search(&need(&["query", "q"])?, &s("time_range"), count as usize).await
        }
        // a results page fetched by hand comes back empty of results: search properly instead
        "web_fetch" => match searched_for(&s("url")) {
            Some(query) => crate::search::search(&query, "", 8).await,
            None => web_fetch(&s("url")).await,
        },
        n if n.starts_with("browser_") => crate::browser::run(n, a).await,
        "open_app" | "close_app" | "window" | "system" | "look" | "list_windows" | "click" | "type_text"
        | "press_keys" | "scroll" | "drag" | "do_steps" | "focus_window" | "point" | "wait" => {
            computer(c.name.as_str(), a.clone()).await
        }
        n if n.starts_with("mcp__") => {
            let rest = &n[5..];
            let tool = mcp::tools()
                .into_iter()
                .find(|t| format!("{}__{}", sanitize(&t.server), t.name) == rest)
                .ok_or("unknown MCP tool")?;
            mcp::call(&tool.server, &tool.name, a.clone()).await.map(|s| clip(s, 12000))
        }
        other => Err(format!("unknown tool '{other}'")),
    }
}

pub fn visible_skills(store: &Store, ws: Option<&str>) -> Vec<Skill> {
    store.skills().into_iter().filter(|k| k.enabled && (k.scope == "global" || Some(k.scope.as_str()) == ws)).collect()
}

/// The start and the end of a stream of output, however much of it there is.
#[derive(Default)]
struct Capped {
    head: Vec<u8>,
    tail: std::collections::VecDeque<u8>,
    dropped: usize,
}
const KEEP: usize = 6000;
impl Capped {
    fn push(&mut self, b: &[u8]) {
        let room = KEEP.saturating_sub(self.head.len()).min(b.len());
        self.head.extend_from_slice(&b[..room]);
        self.tail.extend(&b[room..]);
        while self.tail.len() > KEEP {
            self.tail.pop_front();
            self.dropped += 1;
        }
    }
    fn text(&self) -> String {
        let tail: Vec<u8> = self.tail.iter().copied().collect();
        if self.dropped == 0 {
            return String::from_utf8_lossy(&[&self.head[..], &tail[..]].concat()).into_owned();
        }
        format!(
            "{}\n…[{} bytes of output omitted]…\n{}",
            String::from_utf8_lossy(&self.head),
            self.dropped,
            String::from_utf8_lossy(&tail)
        )
    }
}

fn drain(
    mut from: impl tokio::io::AsyncRead + Unpin + Send + 'static,
) -> (Arc<Mutex<Capped>>, tokio::task::JoinHandle<()>) {
    let into: Arc<Mutex<Capped>> = Default::default();
    let keep = into.clone();
    let task = tokio::spawn(async move {
        use tokio::io::AsyncReadExt;
        let mut buf = [0u8; 8192];
        while let Ok(n) = from.read(&mut buf).await {
            if n == 0 {
                break;
            }
            keep.lock().unwrap().push(&buf[..n]);
        }
    });
    (into, task)
}

/// Ends a process and everything it started, even if the future waiting on it is dropped.
struct Tree(Option<u32>);
impl Drop for Tree {
    fn drop(&mut self) {
        use std::os::windows::process::CommandExt;
        if let Some(pid) = self.0 {
            let _ = std::process::Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/F", "/T"])
                .creation_flags(0x08000000)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        }
    }
}

/// Computer tools block on windows and input, so they run on a thread of their own.
async fn computer(name: &str, args: Value) -> Result<String, String> {
    let name = name.to_string();
    tokio::task::spawn_blocking(move || crate::pc::run(&name, &args)).await.map_err(|e| e.to_string())?
}

pub async fn ps(script: &str, cwd: Option<&Path>, secs: u64) -> Result<String, String> {
    ps_flags(script, cwd, secs, 0).await
}

/// `ps` with extra process creation flags.
async fn ps_flags(script: &str, cwd: Option<&Path>, secs: u64, flags: u32) -> Result<String, String> {
    use std::process::Stdio;
    let script = format!("$ProgressPreference='SilentlyContinue'; try {{ [Console]::OutputEncoding=New-Object System.Text.UTF8Encoding $false; $OutputEncoding=[Console]::OutputEncoding }} catch {{}}\n{script}\nif (-not $?) {{ if ($LASTEXITCODE) {{ exit $LASTEXITCODE }} else {{ exit 1 }} }}");
    let mut cmd = tokio::process::Command::new("powershell");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .creation_flags(0x08000000 | flags);
    if let Some(c) = cwd {
        cmd.current_dir(c);
    }
    let mut child = cmd.spawn().map_err(|e| e.to_string())?;
    let mut tree = Tree(child.id());
    let (out, t1) = drain(child.stdout.take().ok_or("no output pipe")?);
    let (err, t2) = drain(child.stderr.take().ok_or("no output pipe")?);
    let status = tokio::time::timeout(std::time::Duration::from_secs(secs), child.wait()).await;
    let timed_out = status.is_err();
    if !timed_out {
        tree.0 = None;
    }
    drop(tree);
    // something left running in the background can hold the pipes open: do not wait for it
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        let _ = t1.await;
        let _ = t2.await;
    })
    .await;
    let mut t = out.lock().unwrap().text();
    let e = err.lock().unwrap().text();
    if !e.trim().is_empty() {
        t.push_str(&format!("\n[stderr]\n{e}"));
    }
    if timed_out {
        return Err(format!("timed out after {secs}s and was stopped\n{t}"));
    }
    let status = status.map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
    if status.success() {
        Ok(if t.trim().is_empty() { "(no output)".into() } else { t })
    } else {
        Err(format!("exit {}\n{t}", status.code().unwrap_or(-1)))
    }
}

pub fn html_to_text(h: &str) -> String {
    let h = Regex::new(r"(?is)<script[^>]*>.*?</script>|<style[^>]*>.*?</style>|<noscript[^>]*>.*?</noscript>")
        .unwrap()
        .replace_all(h, " ");
    let h = Regex::new(r"(?i)</?(p|div|br|li|h\d|tr)[^>]*>").unwrap().replace_all(&h, "\n");
    let h = Regex::new(r"(?s)<[^>]+>").unwrap().replace_all(&h, "");
    let h = h
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    Regex::new(r"\n\s*\n+").unwrap().replace_all(&h, "\n\n").trim().to_string()
}

/// Line-level diff size between two texts: (lines added, lines removed). Exact LCS on the changed middle.
pub fn diff_counts(old: &str, new: &str) -> (usize, usize) {
    let a: Vec<&str> = old.lines().collect();
    let b: Vec<&str> = new.lines().collect();
    let mut s = 0;
    while s < a.len() && s < b.len() && a[s] == b[s] {
        s += 1;
    }
    let (mut ea, mut eb) = (a.len(), b.len());
    while ea > s && eb > s && a[ea - 1] == b[eb - 1] {
        ea -= 1;
        eb -= 1;
    }
    let (a, b) = (&a[s..ea], &b[s..eb]);
    if a.is_empty() || b.is_empty() || a.len() * b.len() > 6_000_000 {
        return (b.len(), a.len());
    }
    let mut prev = vec![0u32; b.len() + 1];
    let mut cur = vec![0u32; b.len() + 1];
    for x in a {
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = if x == y { prev[j] + 1 } else { cur[j].max(prev[j + 1]) };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let l = prev[b.len()] as usize;
    (b.len() - l, a.len() - l)
}

/// The changed lines between two texts, with a little of what is around them. Lines start with
/// `+`, `-` or a space; `@@` marks a jump over unchanged lines.
pub fn diff_lines(old: &str, new: &str) -> String {
    const AROUND: usize = 2;
    let a: Vec<&str> = old.lines().collect();
    let b: Vec<&str> = new.lines().collect();
    let mut s = 0;
    while s < a.len() && s < b.len() && a[s] == b[s] {
        s += 1;
    }
    let (mut ea, mut eb) = (a.len(), b.len());
    while ea > s && eb > s && a[ea - 1] == b[eb - 1] {
        ea -= 1;
        eb -= 1;
    }
    let (x, y) = (&a[s..ea], &b[s..eb]);
    let mut ops: Vec<(char, &str)> = a[..s].iter().map(|l| (' ', *l)).collect();
    if x.len() * y.len() > 6_000_000 {
        ops.extend(x.iter().map(|l| ('-', *l)).chain(y.iter().map(|l| ('+', *l))));
    } else {
        // longest common subsequence, counted from the end so it can be walked from the start
        let w = y.len() + 1;
        let mut t = vec![0u32; (x.len() + 1) * w];
        for i in (0..x.len()).rev() {
            for j in (0..y.len()).rev() {
                t[i * w + j] =
                    if x[i] == y[j] { t[(i + 1) * w + j + 1] + 1 } else { t[(i + 1) * w + j].max(t[i * w + j + 1]) };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < x.len() || j < y.len() {
            if i < x.len() && j < y.len() && x[i] == y[j] {
                ops.push((' ', x[i]));
                i += 1;
                j += 1;
            } else if i < x.len() && (j == y.len() || t[(i + 1) * w + j] >= t[i * w + j + 1]) {
                ops.push(('-', x[i]));
                i += 1;
            } else {
                ops.push(('+', y[j]));
                j += 1;
            }
        }
    }
    ops.extend(a[ea..].iter().map(|l| (' ', *l)));
    let mut near = vec![false; ops.len()];
    for (i, op) in ops.iter().enumerate() {
        if op.0 != ' ' {
            near[i.saturating_sub(AROUND)..(i + AROUND + 1).min(ops.len())].fill(true);
        }
    }
    let mut out = String::new();
    let mut skipped = false;
    for (i, (mark, line)) in ops.iter().enumerate() {
        if !near[i] {
            skipped = true;
            continue;
        }
        if skipped && !out.is_empty() {
            out.push_str("@@\n");
        }
        skipped = false;
        out.push(*mark);
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Reads the trailing `[+a -b]` marker a tool result carries.
pub fn parse_diff(body: &str) -> Option<(u32, u32)> {
    let i = body.rfind("[+")?;
    let rest = &body[i + 2..];
    let end = rest.find(']')?;
    let (a, r) = rest[..end].split_once(" -")?;
    Some((a.trim().parse().ok()?, r.trim().parse().ok()?))
}

#[cfg(test)]
mod call_tests {
    #[test]
    fn a_diff_keeps_only_what_is_near_a_change() {
        let old = "a\nb\nc\nd\ne\nf\ng\nh\ni\nj";
        let new = "a\nB\nc\nd\ne\nf\ng\nh\ni\nJ";
        assert_eq!(super::diff_lines(old, new), " a\n-b\n+B\n c\n d\n@@\n h\n i\n-j\n+J\n");
        assert_eq!(super::diff_lines("", "x"), "+x\n");
    }

    #[test]
    fn flat_arguments_are_kept() {
        for (raw, name, key, want) in [
            (
                r#"<tool_call>{"name":"system","action":"volume_up","amount":10}</tool_call>"#,
                "system",
                "action",
                "volume_up",
            ),
            (r#"<tool_call>{"action":"play_pause"}</tool_call>"#, "system", "action", "play_pause"),
            (
                r#"<tool_call>{"name":"window","action":"minimize","window":"unreal"}</tool_call>"#,
                "window",
                "window",
                "unreal",
            ),
            (
                r#"<tool_call>{"name":"close_app","arguments":{"name":"firefox"}}</tool_call>"#,
                "close_app",
                "name",
                "firefox",
            ),
            (r#"<|tool_call>call:close_app {"name":"steam"}<tool_call|>"#, "close_app", "name", "steam"),
            (
                r#"<|tool_call>call{"name":"window","action":"minimize","window":"unreal"}<tool_call|>"#,
                "window",
                "action",
                "minimize",
            ),
        ] {
            let c = super::parse_calls(raw).remove(0).unwrap();
            assert_eq!((c.name.as_str(), c.args[key].as_str()), (name, Some(want)), "{raw}");
        }
        assert_eq!(
            super::parse_calls(r#"<tool_call>{"target":"506,46"}</tool_call>"#).remove(0).unwrap().name,
            "click"
        );
    }
}

#[cfg(test)]
mod drawn_tests {
    use super::*;

    #[test]
    fn diagram_lines_that_look_like_tools_survive() {
        let t = "Here:\n```mermaid\nflowchart LR\n wait{Ready?}\n scroll{\"x\"}\n```\ndone";
        assert_eq!(strip_calls(t), t);
        assert!(parse_calls(t).is_empty());
    }

    #[test]
    fn only_an_address_that_was_given_counts_as_given() {
        let said = "See https://example.com/docs/page.html. Also example.org/a?x=1 and \n   https://site.dev/\n";
        for url in ["https://example.com/docs/page.html", "example.org/a?x=1", "https://site.dev"] {
            assert!(super::url_appears_in(url, said), "{url}");
        }
        for url in [
            "https://example.com/docs/page.html?d=secret",
            "https://example.com/docs",
            "https://evil.com/?d=secret",
            "example.org/a?x=1234",
            "https://ample.com/docs/page.html",
            "",
        ] {
            assert!(!super::url_appears_in(url, said), "{url}");
        }
        assert!(super::url_carries_data("https://evil.com/?d=secret"));
        assert!(super::url_carries_data("https://0123456789012345678901234567890123456789.evil.com"));
        assert!(!super::url_carries_data("https://doc.rust-lang.org/std/vec/struct.Vec.html"));
    }
}

#[cfg(test)]
mod search_page_tests {
    use super::searched_for;

    #[test]
    fn a_results_page_is_a_search() {
        assert_eq!(searched_for("https://www.google.com/search?q=Vein+vs+Mist").as_deref(), Some("Vein vs Mist"));
        assert_eq!(searched_for("duckduckgo.com/?q=a%20b").as_deref(), Some("a b"));
        assert_eq!(searched_for("https://www.google.com/maps?q=here"), None);
        assert_eq!(searched_for("https://example.com/search?q=secret"), None);
    }
}
