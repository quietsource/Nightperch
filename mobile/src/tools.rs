//! What the assistant can do on a phone. Looking things up and the app's own memory are done
//! here; everything that touches Android is done by `Bridge` in Java.
use crate::calls::ToolCall;
use crate::store::{Approvals, Settings, Store};
use serde_json::{json, Value};

#[derive(Clone, Copy, PartialEq)]
pub enum Group {
    Always,
    Web,
    Device,
    Screen,
}

pub struct Tool {
    pub name: &'static str,
    pub desc: &'static str,
    pub args: &'static str,
    pub group: Group,
    /// changes or sends something: asked about first unless the person turned asking off
    pub acts: bool,
}

const fn t(name: &'static str, desc: &'static str, args: &'static str, group: Group, acts: bool) -> Tool {
    Tool { name, desc, args, group, acts }
}

use Group::*;
pub const TOOLS: &[Tool] = &[
    t("web_search", "Search the web.", r#"{"query":"..."}"#, Web, false),
    t("web_fetch", "Read a web page.", r#"{"url":"https://..."}"#, Web, false),
    t("remember", "Save a lasting fact about the person.", r#"{"fact":"..."}"#, Always, false),
    t("recall", "Search what you have saved about the person.", r#"{"query":"..."}"#, Always, false),
    t("open_app", "Open an app by name.", r#"{"name":"..."}"#, Device, false),
    t("list_apps", "The installed apps.", "{}", Device, false),
    t("open_url", "Open a link or deep link.", r#"{"url":"..."}"#, Device, true),
    t("set_alarm", "Set an alarm.", r#"{"hour":7,"minute":30,"label":"..."}"#, Device, true),
    t("set_timer", "Start a timer.", r#"{"minutes":10,"seconds":0,"label":"..."}"#, Device, true),
    t("create_event", "Add a calendar event.", r#"{"title":"...","start":"2026-01-31 14:00","end":"2026-01-31 15:00","location":"...","notes":"..."}"#, Device, true),
    t("list_events", "Upcoming calendar events.", r#"{"days":7}"#, Device, false),
    t("find_contact", "Look up a contact's numbers and addresses.", r#"{"name":"..."}"#, Device, false),
    t("compose_sms", "Write a text message for the person to send.", r#"{"to":"number","body":"..."}"#, Device, true),
    t("compose_email", "Write an email for the person to send.", r#"{"to":"...","subject":"...","body":"..."}"#, Device, true),
    t("call_number", "Open the dialler with a number.", r#"{"number":"..."}"#, Device, true),
    t("navigate", "Start directions in the maps app.", r#"{"to":"..."}"#, Device, true),
    t("flashlight", "Torch on or off.", r#"{"on":true}"#, Device, false),
    t("set_volume", "Set media volume, 0 to 100.", r#"{"percent":40}"#, Device, false),
    t("media", "Control what is playing.", r#"{"action":"play_pause|next|previous"}"#, Device, false),
    t("device_status", "Battery, network, storage and time.", "{}", Device, false),
    t("location", "Where the phone is.", "{}", Device, true),
    t("get_clipboard", "Read the clipboard.", "{}", Device, true),
    t("set_clipboard", "Put text on the clipboard.", r#"{"text":"..."}"#, Device, false),
    t("share_text", "Hand text to another app through the share sheet.", r#"{"text":"..."}"#, Device, true),
    t("open_settings", "Open a settings page.", r#"{"page":"wifi|bluetooth|display|sound|battery|apps|location|notifications"}"#, Device, false),
    t("notify", "Show a notification.", r#"{"title":"...","text":"..."}"#, Device, false),
    t("read_notifications", "The current notifications.", "{}", Device, true),
    t("read_screen", "The text and controls on the screen now, each with a number.", "{}", Screen, true),
    t("tap", "Press a control by its number or its text.", r#"{"target":"3 or Send"}"#, Screen, true),
    t("type_text", "Type into the focused field.", r#"{"text":"..."}"#, Screen, true),
    t("scroll_screen", "Scroll the screen.", r#"{"direction":"up|down"}"#, Screen, true),
    t("press", "A system button.", r#"{"button":"back|home|recents|notifications"}"#, Screen, true),
];

pub fn enabled(tool: &Tool, s: &Settings) -> bool {
    match tool.group {
        Always => true,
        Web => s.web,
        Device => s.device,
        Screen => s.screen_control,
    }
}

/// The tools as an OpenAI-style server takes them. It then holds the model to well-formed calls.
pub fn schemas(s: &Settings) -> Value {
    let function = |name: &str, desc: &str, parameters: Value| {
        json!({"type": "function", "function": {"name": name, "description": desc, "parameters": parameters}})
    };
    let out: Vec<Value> = TOOLS
        .iter()
        .filter(|t| enabled(t, s))
        .map(|t| {
            // the example arguments say what each one is
            let example: Value = serde_json::from_str(t.args).unwrap_or_default();
            let (mut properties, mut required) = (serde_json::Map::new(), vec![]);
            for (key, value) in example.as_object().into_iter().flatten() {
                let kind = if value.is_boolean() {
                    "boolean"
                } else if value.is_number() {
                    "integer"
                } else {
                    "string"
                };
                let hint = value.as_str().filter(|h| *h != "...").unwrap_or("");
                properties.insert(key.clone(), json!({"type": kind, "description": hint}));
                if !["label", "notes", "location", "end", "minute", "seconds"].contains(&key.as_str()) {
                    required.push(key.clone());
                }
            }
            function(t.name, t.desc, json!({"type": "object", "properties": properties, "required": required}))
        })
        .collect();
    Value::Array(out)
}

/// `native`: the server is given the schemas, so the prompt need not teach a format.
pub fn prompt(s: &Settings, native: bool) -> String {
    if native {
        return "Use your tools to act on the phone or to look things up. Never invent results. Answer in words when no tool is needed.\n".into();
    }
    // a real call as the example: small models copy a placeholder word for word
    let mut p = String::from("## Tools\nTo use a tool, reply with ONLY a tool call, then wait for the result. For example, to look up what you know about a birthday:\n<tool_call>{\"name\":\"recall\",\"arguments\":{\"query\":\"birthday\"}}</tool_call>\nUse the name and arguments of the tool you need, from the list below. Never invent results. Answer in words when no tool is needed.\n");
    for t in TOOLS.iter().filter(|t| enabled(t, s)) {
        p.push_str(&format!("- {} {} — {}\n", t.name, t.args, t.desc));
    }
    p
}

/// Whether the person is asked first. `tool` is None for a tool server's tool.
pub fn needs_yes(tool: Option<&Tool>, level: Approvals) -> bool {
    match level {
        Approvals::Never => false,
        Approvals::Always => tool.is_none_or(|t| t.acts),
        Approvals::Risky => tool.is_none_or(|t| {
            t.group == Screen && t.acts
                || ["compose_sms", "compose_email", "call_number", "share_text", "open_url"].contains(&t.name)
        }),
    }
}

/// What a call would do, in words, for the question asked before it is done.
pub fn describe(c: &ToolCall) -> String {
    let what = c
        .args
        .as_object()
        .map(|o| {
            o.iter()
                .map(|(k, v)| format!("{k}: {}", v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    format!("{}\n{}", c.name.replace('_', " "), what.chars().take(600).collect::<String>())
}

fn text<'a>(a: &'a Value, key: &str) -> Result<&'a str, String> {
    a[key].as_str().filter(|s| !s.trim().is_empty()).ok_or_else(|| format!("'{key}' is required"))
}

pub async fn run(c: &ToolCall, store: &Store) -> Result<String, String> {
    let a = &c.args;
    match c.name.as_str() {
        "web_search" => search(text(a, "query")?).await,
        "web_fetch" => fetch_page(text(a, "url")?).await,
        "remember" => {
            let fact = text(a, "fact")?;
            store.remember(fact);
            Ok("Saved.".into())
        }
        "recall" => {
            let q = a["query"].as_str().unwrap_or("").to_lowercase();
            let words: Vec<&str> = q.split_whitespace().collect();
            let found: Vec<String> = store
                .memories()
                .into_iter()
                .map(|m| m.1)
                .filter(|m| words.is_empty() || words.iter().any(|w| m.to_lowercase().contains(w)))
                .take(20)
                .collect();
            Ok(if found.is_empty() { "Nothing saved about that.".into() } else { found.join("\n") })
        }
        other => {
            let tool = TOOLS.iter().find(|t| t.name == other).ok_or("there is no such tool")?;
            crate::bridge::ask(tool.name, a.clone()).await
        }
    }
}

// ---- the web ----

const AGENT: &str = "Mozilla/5.0 (Linux; Android) Nightperch";

fn plain(html: &str) -> String {
    static DROP: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?is)<script.*?</script>|<style.*?</style>|<!--.*?-->|<head.*?</head>").unwrap()
    });
    // what ends a block ends a line; every other tag goes without a trace
    static BREAK: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?i)</(p|div|li|tr|h[1-6]|section|article|table|ul|ol)>|<br[^>]*>").unwrap()
    });
    static TAG: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| regex::Regex::new(r"(?s)<[^>]*>").unwrap());
    let t = DROP.replace_all(html, " ");
    let t = BREAK.replace_all(&t, "\n");
    let t = TAG.replace_all(&t, "")
        .replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&");
    t.lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n")
}

/// Search engines turn an app away now and then, so there is more than one to ask. News is asked
/// of a news feed first: it is dated and current.
async fn search(query: &str) -> Result<String, String> {
    let lower = query.to_lowercase();
    let news = ["news", "latest", "today", "headlines"].iter().any(|w| lower.contains(w));
    let order: [&str; 3] = if news { ["google", "duckduckgo", "bing"] } else { ["duckduckgo", "bing", "google"] };
    let mut why = vec![];
    for source in order {
        let found = match source {
            "duckduckgo" => duckduckgo(query).await,
            "bing" => feed("https://www.bing.com/search?format=rss", query).await,
            _ => feed("https://news.google.com/rss/search?hl=en-US&gl=US&ceid=US:en", query).await,
        };
        match found {
            Ok(found) => return Ok(found),
            Err(e) => why.push(format!("{source}: {e}")),
        }
    }
    Err(format!("the search did not work ({})", why.join("; ")))
}

/// An RSS feed of results: what both Bing and Google News answer with.
async fn feed(base: &str, query: &str) -> Result<String, String> {
    let mut url = reqwest::Url::parse(base).map_err(|e| e.to_string())?;
    // the word "news" only narrows a news search to pages that say it
    let words: Vec<&str> = query.split_whitespace().collect();
    let asked = if base.contains("news.google") {
        let kept: Vec<&str> =
            words.iter().copied().filter(|w| !["news", "latest", "about", "the", "on"].contains(&w.to_lowercase().as_str())).collect();
        if kept.is_empty() { query.to_string() } else { kept.join(" ") }
    } else {
        query.to_string()
    };
    url.query_pairs_mut().append_pair("q", &asked);
    let body = get(crate::llm::http().get(url)).await?;
    let item = regex::Regex::new(r"(?s)<item>(.*?)</item>").map_err(|e| e.to_string())?;
    let field = |from: &str, name: &str| {
        let (open, close) = (format!("<{name}>"), format!("</{name}>"));
        from.split_once(&open)
            .and_then(|x| x.1.split_once(&close))
            .map(|x| plain(&x.0.replace("<![CDATA[", "").replace("]]>", "").replace("&lt;", "<").replace("&gt;", ">")))
            .unwrap_or_default()
    };
    let mut out = String::new();
    for (n, c) in item.captures_iter(&body).take(8).enumerate() {
        let one = &c[1];
        out.push_str(&format!("{}. {}", n + 1, field(one, "title")));
        let date = field(one, "pubDate");
        if !date.is_empty() {
            out.push_str(&format!(" ({date})"));
        }
        out.push('\n');
        // Google's links are long redirects and its descriptions repeat the title
        if !base.contains("news.google") {
            let summary: String = field(one, "description").chars().take(240).collect();
            out.push_str(&format!("   {}\n   {summary}\n", field(one, "link")));
        }
    }
    if out.is_empty() { Err("nothing came back".into()) } else { Ok(out) }
}

async fn get(request: reqwest::RequestBuilder) -> Result<String, String> {
    let r = request
        .header("User-Agent", AGENT)
        .timeout(std::time::Duration::from_secs(20))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if r.status() != reqwest::StatusCode::OK {
        return Err(format!("HTTP {}", r.status()));
    }
    r.text().await.map_err(|e| e.to_string())
}

async fn duckduckgo(query: &str) -> Result<String, String> {
    let body = get(crate::llm::http().post("https://html.duckduckgo.com/html/").form(&[("q", query)])).await?;
    let hit = regex::Regex::new(
        r#"(?s)class="result__a" href="([^"]+)"[^>]*>(.*?)</a>.*?class="result__snippet"[^>]*>(.*?)</a>"#,
    )
    .map_err(|e| e.to_string())?;
    let mut out = String::new();
    for (n, c) in hit.captures_iter(&body).take(8).enumerate() {
        // links come wrapped in a redirect that carries the real address
        let href = c[1].replace("&amp;", "&");
        let real = reqwest::Url::parse(&format!("https:{href}"))
            .ok()
            .and_then(|u| u.query_pairs().find(|q| q.0 == "uddg").map(|q| q.1.into_owned()))
            .unwrap_or(href);
        out.push_str(&format!("{}. {}\n   {real}\n   {}\n", n + 1, plain(&c[2]), plain(&c[3])));
    }
    if out.is_empty() {
        Err("nothing came back".into())
    } else {
        Ok(out)
    }
}

fn private(host: &str) -> bool {
    let host = host.trim_matches(['[', ']']);
    if host == "localhost" || host.ends_with(".local") || host.ends_with(".localhost") {
        return true;
    }
    match host.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(a)) => a.is_private() || a.is_loopback() || a.is_link_local() || a.is_unspecified(),
        Ok(std::net::IpAddr::V6(a)) => a.is_loopback() || a.is_unspecified() || (a.segments()[0] & 0xfe00) == 0xfc00,
        Err(_) => false,
    }
}

async fn fetch_page(url: &str) -> Result<String, String> {
    let url = if url.contains("://") { url.to_string() } else { format!("https://{url}") };
    let parsed = reqwest::Url::parse(&url).map_err(|e| e.to_string())?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none_or(private) {
        return Err("only public web addresses can be fetched".into());
    }
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::custom(|a| {
            if a.previous().len() > 8 || a.url().host_str().is_none_or(private) {
                a.stop()
            } else {
                a.follow()
            }
        }))
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())?;
    let r = client.get(parsed).header("User-Agent", AGENT).send().await.map_err(|e| e.to_string())?;
    let status = r.status();
    let body = r.text().await.map_err(|e| e.to_string())?;
    let text: String = if body.trim_start().starts_with('<') { plain(&body) } else { body }.chars().take(9000).collect();
    if status.is_success() {
        Ok(text)
    } else {
        Err(format!("HTTP {status}"))
    }
}

/// Whether an address came from the person, a search or a page, rather than from the model.
pub fn address_was_given(url: &str, messages: &[crate::store::Msg]) -> bool {
    let bare = url.split_once("://").map_or(url, |x| x.1).trim_end_matches('/');
    let part = |c: char| c.is_ascii_alphanumeric() || "-_~%?#&=+@:/.".contains(c);
    !bare.is_empty()
        && messages.iter().filter(|m| m.role == "user" || m.role == "tool").any(|m| {
            m.content.match_indices(bare).any(|(i, f)| {
                let rest = m.content[i + f.len()..].trim_start_matches('/');
                !rest.chars().next().is_some_and(part)
            })
        })
}
