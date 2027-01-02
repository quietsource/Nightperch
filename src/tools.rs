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

/// The same tools as the server's own tool calling wants them described. The example arguments say
/// what each one is.
pub fn schemas(defs: &[ToolDef]) -> Value {
    let required = |tool: &str| -> &'static [&'static str] {
        match tool {
            "read_file" | "delete_file" => &["path"],
            "find_files" | "search_files" => &["pattern"],
            "write_file" => &["path", "content"],
            "edit_file" => &["path"],
            "move_file" => &["from", "to"],
            "run_command" => &["command"],
            "code_intel" => &["action", "path"],
            "explore" => &["task"],
            "todo_write" => &["todos"],
            "propose_plan" => &["title", "plan", "steps"],
            _ => &[],
        }
    };
    let out = defs.iter().map(|d| {
        let example: Value = serde_json::Deserializer::from_str(&d.args)
            .into_iter::<Value>()
            .next()
            .and_then(Result::ok)
            .unwrap_or_default();
        let mut properties = serde_json::Map::new();
        for (key, value) in example.as_object().into_iter().flatten() {
            let kind = match value {
                Value::Bool(_) => "boolean",
                Value::Number(_) => "integer",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
                _ => "string",
            };
            properties.insert(key.clone(), serde_json::json!({"type": kind}));
        }
        if d.name == "edit_file" {
            properties.extend([("edits".to_string(), serde_json::json!({"type": "array"}))]);
        }
        serde_json::json!({"type": "function", "function": {
            "name": d.name, "description": d.desc,
            "parameters": {"type": "object", "properties": properties, "required": required(&d.name)}
        }})
    });
    Value::Array(out.collect())
}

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
                        "cancelled" | "skipped" => "cancelled",
                        _ => "pending",
                    };
                    (!task.is_empty()).then(|| Todo { task, status: status.into() })
                })
                .take(60)
                .collect()
        })
        .unwrap_or_default()
}

pub fn catalog(perms: &Perms, has_ws: bool) -> Vec<ToolDef> {
    use Class::*;
    let mut v = vec![
        d("remember", "Save a durable fact about the user or project to long-term memory.", r#"{"fact":"...","scope":"global|workspace|conversation"}"#, Memory, false),
        d("recall", "Search everything remembered (all past messages, facts) for a topic.", r#"{"query":"..."}"#, Memory, false),
        d("todo_write", "Set your task list for a job with several steps; the user sees it. Send the whole list.", r#"{"todos":[{"task":"...","status":"pending|in_progress|done"}]}"#, Memory, false),
        d("todo_update", "Change one step by its number (the next one starts by itself), or add steps.", r#"{"id":2,"status":"done"} or {"updates":[...]} or {"add":["..."]}"#, Memory, false),
        d("skill_list", "List saved skills.", "{}", Memory, false),
        d("skill_use", "Load a saved skill's full instructions by name, then follow them.", r#"{"name":"..."}"#, Memory, false),
        d("skill_create", "Save a reusable skill (create or update by name). Use after something worked and the user wants it reusable.", r#"{"name":"kebab-case-name","description":"one line: when to use it","instructions":"markdown steps with exact commands/tools, placeholders, checks and pitfalls","scope":"global|workspace"}"#, Memory, true),
        d("diagram", "Check that a Mermaid diagram draws (returns the error if not) and optionally save it in the workspace as .svg, .png or .mmd.", r#"{"source":"flowchart LR\n A-->B","save_as":"docs/flow.svg (optional)"}"#, Memory, false),
        d("schedule_task", "Make a request run later or repeatedly by itself, when the user asks for that. 'when' is one of: daily 08:00, weekdays 9am, every 2h, in 45m, at 17:30.", r#"{"when":"daily 08:00","prompt":"what to do, complete on its own"}"#, Memory, true),
    ];
    if has_ws && perms.read {
        v.push(d("list_dir", "Show a folder as a tree.", r#"{"path":".","depth":2}"#, Read, false));
        v.push(d(
            "find_files",
            "Find files by name pattern, newest first.",
            r#"{"pattern":"**/*.rs","path":"."}"#,
            Read,
            false,
        ));
        v.push(d(
            "search_files",
            "Search file contents by regular expression. include narrows by file pattern; context shows lines around each match.",
            r#"{"pattern":"fn main","path":".","include":"*.rs","context":0,"ignore_case":false,"files_only":false}"#,
            Read,
            false,
        ));
        v.push(d(
            "read_file",
            "Read a text file. Lines come numbered; the numbers are not part of the file. Long files come in parts.",
            r#"{"path":"src/main.rs","start_line":1}"#,
            Read,
            false,
        ));
        v.push(d(
            "explore",
            "Send a helper to read through the project and answer a question; only its short report comes back. Use for wide questions.",
            r#"{"task":"the question to answer about this project"}"#,
            Read,
            false,
        ));
    }
    if has_ws && perms.write {
        v.push(d(
            "write_file",
            "Create or replace a file with its complete contents. append adds to the end instead.",
            r#"{"path":"notes.md","content":"...","append":false}"#,
            Write,
            true,
        ));
        v.push(d("edit_file", "Change parts of a file. 'old' is copied from the file and matches one place (or set replace_all). Several changes to one file go in 'edits', applied together or not at all.", r#"{"path":"a.txt","old":"...","new":"..."} or {"path":"a.txt","edits":[{"old":"...","new":"..."}]}"#, Write, true));
        v.push(d("move_file", "Move or rename a file or folder.", r#"{"from":"a.rs","to":"src/a.rs"}"#, Write, true));
        v.push(d("delete_file", "Delete one file.", r#"{"path":"old.rs"}"#, Write, true));
        v.push(d(
            "propose_plan",
            "Show the user your implementation plan for a large job and wait for them to approve it. Required before a large job.",
            r#"{"title":"...","summary":"two sentences","plan":"short markdown: what is built, one line per file, design, risks, how it is checked. No code","steps":["..."]}"#,
            Memory,
            false,
        ));
    }
    if has_ws {
        v.extend(crate::git::defs(perms));
    }
    if has_ws && perms.shell {
        v.push(d(
            "run_command",
            "Run a PowerShell command in the project folder. It is stopped after timeout_seconds (120, up to 600). Use background for servers and watchers.",
            r#"{"command":"cargo test","timeout_seconds":300,"background":false}"#,
            Shell,
            true,
        ));
        v.push(d(
            "check_code",
            "Compile or type-check the project with its own tools (cargo, tsc, go, dotnet, python...) and return the errors.",
            r#"{"path":"."}"#,
            Shell,
            true,
        ));
        v.push(d(
            "process_output",
            "Read what a background process has printed.",
            r#"{"id":1,"wait_seconds":5}"#,
            Shell,
            false,
        ));
        v.push(d("process_stop", "Stop a background process.", r#"{"id":1}"#, Shell, false));
    }
    // reading a project this way runs its build scripts, so it goes with permission to run things
    if has_ws && perms.read && perms.shell && !crate::lsp::installed().is_empty() {
        v.push(d(
            "code_intel",
            "Ask the language server about code: where a name is defined, every place it is used, its type and docs, the outline of a file, or a file's errors. Surer than searching for text.",
            r#"{"action":"definition|references|hover|symbols|diagnostics","path":"src/main.rs","symbol":"name","line":12}"#,
            Shell,
            false,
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
    perms.approval == Approval::Ask && (def.mutating || matches!(def.class, Class::Mcp) || def.name == "code_intel")
}

pub fn prompt(defs: &[ToolDef], skills: &[Skill]) -> String {
    let mut s = String::from("## Tools\nTo use a tool, write a tool call block (with at most a short sentence before it), then stop and wait for the result:\n<tool_call>{\"name\":\"tool_name\",\"arguments\":{...}}</tool_call>\nYou may send several blocks in one reply when they do not depend on each other, such as reading several files. Results arrive in <tool_result> messages. Keep calling tools until the task is done, then answer normally. Never invent results.\n\nAvailable tools:\n");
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

/// The arguments of a tool that name files it changes.
fn changed_paths(tool: &str) -> &'static [&'static [&'static str]] {
    match tool {
        "write_file" | "edit_file" | "delete_file" => &[PATH_KEYS],
        "move_file" => &[&["from", "source"], &["to", "destination"]],
        "diagram" => &[&["save_as"]],
        _ => &[],
    }
}

/// Run a tool, remembering how any file it changes was before.
pub async fn execute(c: &ToolCall, cx: &Ctx, perms: &Perms) -> Result<String, String> {
    let before: Vec<_> = changed_paths(&c.name)
        .iter()
        .filter_map(|keys| arg(&c.args, keys))
        .filter_map(Value::as_str)
        .filter(|p| !p.trim().is_empty())
        .zip(std::iter::repeat(cx.root.as_ref()))
        .filter_map(|(p, r)| resolve(r?, p).ok())
        .filter_map(|p| crate::rewind::snapshot(&p).ok().map(|b| (p, b)))
        .collect();
    let mut result = run(c, cx, perms).await;
    if result.is_ok() {
        for (p, before) in before {
            if let Ok(after) = crate::rewind::snapshot(&p) {
                // what the card in the chat shows when it is opened
                if matches!(c.name.as_str(), "write_file" | "edit_file") {
                    let now = read_text_file(&p, "").map(|f| f.text.replace("\r\n", "\n")).unwrap_or_default();
                    let was = before.as_ref().map(|b| String::from_utf8_lossy(b).replace("\r\n", "\n")).unwrap_or_default();
                    if now != was && now.len() + was.len() < 400_000 {
                        let diff = clip(diff_lines(&was, &now), 8000);
                        cx.store.kv_set(&format!("lastdiff:{}", cx.conv_id), &diff);
                    }
                }
                crate::rewind::record(&cx.conv_id, cx.turn, &p, before, after);
            }
        }
        // a mistake that stops a file being read is said right away, not when something next builds
        if matches!(c.name.as_str(), "write_file" | "edit_file") {
            if let Some((p, r)) = arg(&c.args, PATH_KEYS).and_then(Value::as_str).zip(cx.root.as_ref()) {
                if let Some(why) = match resolve(r, p) {
                    Ok(full) => crate::codetools::syntax(&full).await,
                    Err(_) => None,
                } {
                    result = result.map(|s| format!("{s}\n\nThe file does not parse. Fix this now:\n{why}"));
                } else if let Some(full) = perms.shell.then(|| resolve(r, p).ok()).flatten() {
                    // when asking first, only a server the user already let start is used
                    let may_start = perms.approval != Approval::Ask;
                    if let Some((server, errors)) = crate::lsp::after_edit(r, &full, may_start).await {
                        result = result.map(|s| {
                            format!("{s}\n\n{server} reports errors in this file. Fix them unless a later edit of yours will:\n{errors}")
                        });
                    }
                }
            }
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
    for keys in changed_paths(&c.name) {
        if let (Some(p), Some(r)) =
            (arg(a, keys).and_then(Value::as_str).filter(|p| !p.trim().is_empty()), cx.root.as_ref())
        {
            writable(r, p)?;
        }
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
            let mut list = list;
            crate::coder::advance(&mut list);
            Ok(save_todos(cx, &list))
        }
        "todo_update" => {
            let key = format!("todos:{}", cx.conv_id);
            let mut list: Vec<Todo> =
                cx.store.kv_get(&key).and_then(|j| serde_json::from_str(&j).ok()).unwrap_or_default();
            if list.is_empty() {
                return Err("there is no task list yet; make one with todo_write".into());
            }
            crate::coder::update_list(&mut list, a)?;
            Ok(save_todos(cx, &list))
        }
        "propose_plan" => {
            crate::coder::Plan::from_args(a)?;
            Ok("The plan is now shown to the user. Stop here: say in one sentence that it is ready for them to review, and change nothing until they approve it.".into())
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
            let base = std::fs::canonicalize(root()?).map_err(|e| e.to_string())?;
            let p = resolve(&base, &dir_arg())?;
            if !p.is_dir() {
                return Err(format!("'{}' is not a folder", dir_arg()));
            }
            let depth = num(a, &["depth"]).unwrap_or(2) as usize;
            tokio::task::spawn_blocking(move || clip(crate::codetools::tree(&base, &p, depth, 300), 9000))
                .await
                .map_err(|e| e.to_string())
        }
        "find_files" => {
            let r = std::fs::canonicalize(root()?).map_err(|e| e.to_string())?;
            let base = resolve(&r, &dir_arg())?;
            let pattern = need(&["pattern", "glob", "query", "name"])?;
            tokio::task::spawn_blocking(move || crate::codetools::find(&r, &base, &pattern))
                .await
                .map_err(|e| e.to_string())?
        }
        "read_file" => {
            let shown = path_arg()?;
            let base = std::fs::canonicalize(root()?).map_err(|e| e.to_string())?;
            let p = resolve(&base, &shown)?;
            let f = read_text_file(&p, &shown)?;
            if f.text.is_empty() {
                return Ok("(empty file)".into());
            }
            let start = num(a, &["start_line", "start", "offset"]).unwrap_or(1).max(1) as usize;
            let end = num(a, &["end_line", "end"]).map(|n| n as usize).unwrap_or(usize::MAX).max(start);
            let note =
                if f.lossy { "\n[this file is not valid UTF-8; unreadable bytes are shown as \u{FFFD}]" } else { "" };
            let rules = crate::coder::nested_rules(&base, &p, &cx.conv_id);
            let page = crate::codetools::page(&f.text, start, end, READ_BUDGET.load(Ordering::Relaxed));
            Ok(format!("{page}{note}{rules}"))
        }
        "search_files" => {
            let r = std::fs::canonicalize(root()?).map_err(|e| e.to_string())?;
            let base = resolve(&r, &dir_arg())?;
            if !base.exists() {
                return Err(format!("'{}' does not exist", dir_arg()));
            }
            let flag = |k: &str| a[k].as_bool().unwrap_or(false) || a[k] == "true";
            let q = crate::codetools::Search {
                pattern: need(&["pattern", "query", "regex"])?,
                include: s("include"),
                ignore_case: flag("ignore_case") || flag("case_insensitive"),
                literal: flag("literal"),
                context: num(a, &["context", "context_lines"]).unwrap_or(0).min(10) as usize,
                files_only: flag("files_only"),
            };
            tokio::task::spawn_blocking(move || crate::codetools::search(&r, &base, &q).map(|t| clip(t, 12000)))
                .await
                .map_err(|e| e.to_string())?
        }
        "explore" => Err("the helper needs the chat model; it cannot be run from here".into()),
        "move_file" => {
            let (from, to) = (need(&["from", "source"])?, need(&["to", "destination"])?);
            let r = root()?;
            let (a, b) = (resolve(&r, &from)?, resolve(&r, &to)?);
            if !a.exists() {
                return Err(format!("'{from}' does not exist"));
            }
            if b.exists() {
                return Err(format!("'{to}' already exists; delete it first if it should be replaced"));
            }
            if let Some(par) = b.parent() {
                std::fs::create_dir_all(par).map_err(|e| e.to_string())?;
            }
            std::fs::rename(&a, &b).map_err(|e| e.to_string())?;
            Ok(format!("Moved {from} to {to}."))
        }
        "delete_file" => {
            let shown = path_arg()?;
            let p = resolve(&root()?, &shown)?;
            if p.is_dir() {
                return Err(format!("'{shown}' is a folder; delete its files one by one, or use run_command"));
            }
            std::fs::remove_file(&p).map_err(|e| format!("could not delete '{shown}': {e}"))?;
            Ok(format!("Deleted {shown}."))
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
            let append = a["append"].as_bool().unwrap_or(false) || a["append"] == "true";
            if append && old.is_none() && p.exists() {
                return Err(format!("'{shown}' is not a text file, so nothing was added to it"));
            }
            let content = match &old {
                Some(f) if append => format!("{}{content}", f.text),
                _ => content,
            };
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
            let (next, n) = edited(&f.text, a)?;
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
                        let _ = crate::rewind::record_tree(&conv, turn, &args.to_string(), &before, &after);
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
            let dir = match arg(a, &["workdir", "cwd"]).and_then(Value::as_str).filter(|d| !d.trim().is_empty()) {
                Some(d) => resolve(&r, d)?,
                None => r.clone(),
            };
            if a["background"].as_bool().unwrap_or(false) || a["background"] == "true" {
                return crate::codetools::start(&cx.conv_id, &command, &dir)
                    .await
                    .map(|s| format!("{s}\n(Rewind does not cover what a background process changes.)"));
            }
            let secs = num(a, &["timeout_seconds", "timeout"]).unwrap_or(120).clamp(1, 600);
            // a test file run without a runner prints nothing, which is easily taken for a pass
            let testing = command.to_lowercase().contains("test");
            let said = command.clone();
            let ran = watched(cx, r, &said, async move { crate::codetools::run(&command, Some(&dir), secs, 0).await }).await;
            ran.map(|s| {
                if testing && (s.trim().is_empty() || s.trim() == "(no output)") {
                    format!("{s}\nNothing was printed, so no test is known to have run. Run the tests with their runner, such as `python -m unittest`, `cargo test` or `npm test`.")
                } else {
                    s
                }
            })
        }
        "code_intel" => {
            let r = root()?;
            let path = resolve(&r, &path_arg()?)?;
            let line = num(a, &["line", "line_number"]).map(|n| n as u64);
            crate::lsp::ask(&r, &path, &s("action"), s("symbol").trim(), line).await
        }
        "check_code" => {
            let r = root()?;
            let dir = resolve(&r, &dir_arg())?;
            // a check builds the project; what that writes is not the model's work
            crate::codetools::check(&dir).await
        }
        "process_output" => {
            let id = num(a, &["id", "process"]).ok_or("'id' is required")? as u32;
            crate::codetools::output(&cx.conv_id, id, num(a, &["wait_seconds", "wait"]).unwrap_or(0)).await
        }
        "process_stop" => {
            let id = num(a, &["id", "process"]).ok_or("'id' is required")? as u32;
            crate::codetools::stop(&cx.conv_id, id)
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

fn num(a: &Value, keys: &[&str]) -> Option<u64> {
    arg(a, keys).and_then(|v| v.as_u64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())))
}

fn save_todos(cx: &Ctx, list: &[Todo]) -> String {
    cx.store.kv_set(&format!("todos:{}", cx.conv_id), &serde_json::to_string(list).unwrap_or_default());
    crate::coder::listing(list)
}

/// The text after an edit call, which holds one change or a list of them.
fn edited(text: &str, a: &Value) -> Result<(String, usize), String> {
    let list: Vec<&Value> = match &a["edits"] {
        Value::Array(v) if !v.is_empty() => v.iter().collect(),
        _ => vec![a],
    };
    let (mut out, mut places) = (text.to_string(), 0);
    for (i, e) in list.iter().enumerate() {
        let at = if list.len() > 1 { format!("edit {} of {}: ", i + 1, list.len()) } else { String::new() };
        let old = arg(e, OLD_KEYS)
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| format!("{at}'old' is required: the exact text to replace"))?;
        let new = arg(e, NEW_KEYS)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{at}'new' is required (send an empty string to delete the old text)"))?;
        let all = e["replace_all"].as_bool().unwrap_or(false) || e["replace_all"] == "true";
        let (next, n) = crate::codetools::apply_edit(&out, old, new, all).map_err(|why| format!("{at}{why}"))?;
        out = next;
        places += n;
    }
    Ok((out, places))
}

/// Run a command, looking the project over before and after so that Rewind covers the files it
/// names. The rest of what changes is the work of the programs it ran.
async fn watched(
    cx: &Ctx,
    root: PathBuf,
    said: &str,
    work: impl std::future::Future<Output = Result<String, String>>,
) -> Result<String, String> {
    let look = |r: PathBuf| async move {
        tokio::task::spawn_blocking(move || crate::rewind::scan(&r))
            .await
            .map_err(|e| e.to_string())
            .and_then(|x| x)
    };
    let before = look(root.clone()).await;
    let result = work.await;
    let note = match before {
        Ok(before) => match look(root).await {
            Ok(after) => {
                let lost = crate::rewind::record_tree(&cx.conv_id, cx.turn, &said, &before, &after);
                (!lost.is_empty()).then(|| {
                    format!("{} changed file(s) are too large or locked to undo, such as {}", lost.len(), lost[0].display())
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

pub fn visible_skills(store: &Store, ws: Option<&str>) -> Vec<Skill> {
    let mut all: Vec<Skill> = store.skills();
    for k in crate::skills::outside() {
        // one of the user's own with the same name wins
        if !all.iter().any(|own| own.name.eq_ignore_ascii_case(&k.name)) {
            all.push(k);
        }
    }
    all.retain(|k| k.enabled && (k.scope == "global" || Some(k.scope.as_str()) == ws));
    all
}

/// Computer tools block on windows and input, so they run on a thread of their own.
async fn computer(name: &str, args: Value) -> Result<String, String> {
    let name = name.to_string();
    tokio::task::spawn_blocking(move || crate::pc::run(&name, &args)).await.map_err(|e| e.to_string())?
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
