//! Tool calls shown while the model is still writing them: a reader that makes sense of
//! half-finished JSON, and the card that shows what is being written, edited or run.
use crate::app::Msg;
use crate::icons::icon;
use crate::theme::{self, *};
use crate::tools::Todo;
use crate::ui::{bold, pad, short, txt};
use iced::widget::{column, container, row, space, text};
use iced::{Alignment, Element, Font, Length};
use regex::Regex;
use serde_json::{Map, Value};
use std::sync::LazyLock;

type El<'a> = Element<'a, Msg>;

/// A tool call as far as it has been written.
#[derive(Clone, Debug)]
pub struct LiveCall { pub name: String, pub args: Value, /// the model has finished writing it
    pub closed: bool }

// ---- reading unfinished JSON ----------------------------------------------------

struct Partial<'a> { s: std::iter::Peekable<std::str::Chars<'a>>, /// a whole object was read
    complete: bool }

impl Partial<'_> {
    fn space(&mut self) { while self.s.peek().is_some_and(|c| c.is_whitespace()) { self.s.next(); } }

    fn string(&mut self) -> String {
        let mut out = String::new();
        while let Some(c) = self.s.next() {
            match c {
                '"' => {
                    // models often leave inner quotes unescaped: a quote only ends the string
                    // when what follows it can follow a string
                    let mut look = self.s.clone();
                    while look.peek().is_some_and(|c| c.is_whitespace()) { look.next(); }
                    if matches!(look.peek(), None | Some(',' | '}' | ']' | ':')) { return out; }
                    out.push('"');
                }
                '\\' => match self.s.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => {}
                    Some('b' | 'f') => {}
                    Some('u') => {
                        let hex: String = (0..4).filter_map(|_| self.s.next()).collect();
                        if hex.len() == 4 { if let Some(c) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) { out.push(c); } }
                    }
                    Some(other) => out.push(other),
                    None => {}
                },
                c => out.push(c),
            }
        }
        out
    }

    fn value(&mut self, depth: u8) -> Value {
        self.space();
        match self.s.peek() {
            Some('"') => { self.s.next(); Value::String(self.string()) }
            Some('{') if depth < 12 => {
                self.s.next();
                let mut map = Map::new();
                loop {
                    self.space();
                    match self.s.next() {
                        Some('"') => {
                            let key = self.string();
                            self.space();
                            if self.s.next() != Some(':') { break; }
                            let v = self.value(depth + 1);
                            map.insert(key, v);
                        }
                        Some(',') => {}
                        Some('}') => { if depth == 0 { self.complete = true; } break; }
                        _ => break,
                    }
                }
                Value::Object(map)
            }
            Some('[') if depth < 12 => {
                self.s.next();
                let mut list = vec![];
                loop {
                    self.space();
                    match self.s.peek() {
                        Some(',') => { self.s.next(); }
                        Some(']') => { self.s.next(); break; }
                        None | Some('}') => break,
                        _ => { let v = self.value(depth + 1); if v.is_null() { break; } list.push(v); }
                    }
                }
                Value::Array(list)
            }
            Some(_) => {
                let mut word = String::new();
                while let Some(&c) = self.s.peek() { if ",}] \n\r\t".contains(c) { break; } word.push(c); self.s.next(); }
                serde_json::from_str(&word).unwrap_or(Value::Null)
            }
            None => Value::Null,
        }
    }
}

/// The value written so far, and whether the outermost object was closed.
pub fn partial_json(raw: &str) -> (Value, bool) {
    let mut p = Partial { s: raw.chars().peekable(), complete: false };
    let v = p.value(0);
    (v, p.complete)
}

// ---- finding calls in a reply that is still arriving ----------------------------

const TAG: &str = "<tool_call>";
static BARE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^[\s`>*-]*((?:todo_write|write_file|edit_file|read_file|list_dir|search_files|run_command|web_search|web_fetch|skill_create|remember|recall|browser_\w+|click|type_text|press_keys|do_steps|open_app|focus_window|mcp__\w+))\s*[:(]?\s*\{").unwrap());
static FENCED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"```(?:json|tool_call)?\s*(\{\s*"name")"#).unwrap());

fn call_from(name: &str, mut args: Value, closed: bool) -> LiveCall {
    if let Some(s) = args.as_str() { args = partial_json(s).0; }
    LiveCall { name: name.to_string(), args, closed }
}

/// `{"name":..,"arguments":{..}}`, as far as it goes.
fn wrapped(body: &str) -> LiveCall {
    let body = body.trim_start().trim_start_matches("```json").trim_start_matches("```");
    let (v, closed) = partial_json(body);
    let args = if v["arguments"].is_null() { v["parameters"].clone() } else { v["arguments"].clone() };
    call_from(v["name"].as_str().unwrap_or(""), args, closed)
}

/// The calls in the reply so far, and the text to show alongside them.
pub fn scan(reply: &str) -> (String, Vec<LiveCall>) {
    let mut calls = vec![];
    let mut cut = reply.len();
    let native = crate::tools::native_calls(reply);
    if let Some(first) = native.first() {
        cut = first.span.start;
        calls.extend(native.into_iter().map(|n| LiveCall { name: n.name, args: n.args, closed: n.closed }));
    } else if let Some(i) = reply.find("<|tool_call>") {
        // the name is still on its way
        cut = i;
    } else if reply.contains(TAG) {
        for part in reply.split(TAG).skip(1) { calls.push(wrapped(part.split("</tool_call>").next().unwrap_or(part))); }
    } else {
        for c in BARE.captures_iter(reply) {
            let at = c.get(0).unwrap();
            let (args, closed) = partial_json(&reply[at.end() - 1..]);
            cut = cut.min(at.start());
            calls.push(call_from(&c[1], args, closed));
        }
        if calls.is_empty() {
            if let Some(c) = FENCED.captures(reply) {
                cut = c.get(0).unwrap().start();
                calls.push(wrapped(&reply[c.get(1).unwrap().start()..]));
            }
        }
    }
    let mut shown = &reply[..cut];
    if let Some(i) = shown.rfind('<') { if "<|tool_call>".starts_with(&shown[i..]) { shown = &shown[..i]; } }
    // the opening tag arrives a few letters at a time; do not flash it as text
    if let Some(i) = shown.rfind('<') { if TAG.starts_with(&shown[i..]) && shown.len() - i < TAG.len() { shown = &shown[..i]; } }
    (crate::tools::strip_calls(shown), calls)
}

/// The task list as it looks while a `todo_write` is being written: what has arrived so far,
/// followed by the old entries it has not reached yet.
pub fn merge_todos(old: &[Todo], call: &LiveCall) -> Vec<Todo> {
    let mut new = crate::tools::parse_todos(&call.args);
    if call.closed || new.is_empty() { return if new.is_empty() { old.to_vec() } else { new }; }
    // the last entry may not have its status yet
    let n = new.len();
    let raw = &call.args["todos"];
    if raw[n - 1]["status"].is_null() { if let Some(o) = old.get(n - 1) { new[n - 1].status = o.status.clone(); } }
    new.extend(old.iter().skip(n).cloned());
    new
}

// ---- the card --------------------------------------------------------------------

fn first<'a>(args: &'a Value, keys: &[&str]) -> &'a str { keys.iter().find_map(|k| args[*k].as_str()).unwrap_or("") }

/// Lines added and removed by a file call, as far as it has been written. `old` is the file
/// as it was, for `write_file`.
pub fn diff_of(c: &LiveCall, old: &str) -> Option<(u32, u32)> {
    let a = &c.args;
    let count = |(x, y): (usize, usize)| (x as u32, y as u32);
    match c.name.as_str() {
        "edit_file" => Some(count(crate::tools::diff_counts(first(a, &["old", "old_string"]), first(a, &["new", "new_string"])))),
        "write_file" => {
            let new = first(a, &["content", "contents"]);
            if c.closed && !new.is_empty() { return Some(count(crate::tools::diff_counts(old, new))); }
            // part way through, only the old lines already passed over can count as removed
            let old: Vec<&str> = old.lines().collect();
            let (mut at, mut same, mut total) = (0, 0, 0);
            for line in new.lines() {
                total += 1;
                // blank lines and lone braces repeat everywhere: they only match in place
                let reach = if line.trim().len() < 3 { 1 } else { 60 };
                if let Some(i) = old.iter().skip(at).take(reach).position(|o| *o == line) { at += i + 1; same += 1; }
            }
            Some(count((total - same, at - same)))
        }
        _ => None,
    }
}

/// The last `n` lines of a command or other text, each kept to a readable width.
fn tail(s: &str, n: usize) -> String {
    let mut lines: Vec<&str> = s.lines().rev().take(n).collect();
    lines.reverse();
    lines.iter().map(|l| short(&l.replace('\t', "    "), 120)).collect::<Vec<_>>().join("\n")
}

fn code<'a>(body: String, color: iced::Color) -> El<'a> {
    let f = theme::cur_fade();
    container(text(body).size(12.0).font(Font::MONOSPACE).color(theme::fade(color)).wrapping(iced::widget::text::Wrapping::None))
        .padding(pad(8.0, 12.0)).width(Length::Fill).clip(true)
        .style(move |_| container::Style { background: Some(fa(f, hex(0x0F1216)).into()), border: iced::Border { radius: 10.0.into(), ..Default::default() }, ..Default::default() }).into()
}

/// What a call is doing, in words, and which icon goes with it.
fn headline(c: &LiveCall) -> (&'static str, String) {
    let a = &c.args;
    let path = first(a, &["path", "file_path", "filename"]);
    let with = |verb: &str, what: &str| if what.is_empty() { verb.to_string() } else { format!("{verb} {}", short(what, 80)) };
    match c.name.as_str() {
        "write_file" => ("file", with("Writing", path)),
        "edit_file" => ("pencil", with("Editing", path)),
        "read_file" => ("file", with("Reading", path)),
        "list_dir" => ("folder", with("Listing", path)),
        "search_files" => ("search", with("Searching for", first(a, &["pattern", "query"]))),
        "run_command" => ("terminal", "Running a command".into()),
        "todo_write" => ("check", "Updating the task list".into()),
        "web_search" => ("search", with("Searching the web for", first(a, &["query", "q"]))),
        "web_fetch" => ("globe", with("Fetching", first(a, &["url"]))),
        "skill_create" => ("sparkles", with("Saving the skill", first(a, &["name"]))),
        "" => ("wrench", "Preparing a tool call".into()),
        "look" => ("monitor", "Looking at the screen".into()),
        "click" => ("pointer", "Clicking".into()),
        "type_text" => ("pencil", with("Typing", first(a, &["text"]))),
        "press_keys" => ("terminal", with("Pressing", first(a, &["keys"]))),
        "scroll" => ("pointer", "Scrolling".into()),
        "drag" => ("pointer", "Dragging".into()),
        "do_steps" => ("pointer", "Working through steps".into()),
        "open_app" => ("monitor", with("Opening", first(a, &["name", "target", "app", "url", "path"]))),
        "close_app" => ("monitor", with("Closing", first(a, &["name", "title", "target"]))),
        "window" => ("monitor", with("Arranging", first(a, &["name", "title"]))),
        "system" => ("monitor", with("System", first(a, &["action"]))),
        "focus_window" => ("monitor", with("Switching to", first(a, &["title"]))),
        "list_windows" => ("monitor", "Checking open windows".into()),
        "point" => ("pointer", "Pointing it out".into()),
        "wait" => ("monitor", "Waiting".into()),
        n if n.starts_with("browser_") => ("globe", with(&n.replace('_', " "), first(a, &["url", "target", "selector"]))),
        n => ("wrench", n.trim_start_matches("mcp__").replace("__", " · ").replace('_', " ")),
    }
}

/// The same line, for the on-screen bar.
pub fn headline_of(c: &crate::tools::ToolCall) -> String {
    let live = LiveCall { name: c.name.clone(), args: c.args.clone(), closed: true };
    headline(&live).1
}

/// File calls show only how many lines change; commands show what will run.
pub fn card<'a>(c: &LiveCall, changes: Option<El<'a>>, spinner: Option<El<'a>>) -> El<'a> {
    let a = &c.args;
    let (ic, title) = headline(c);
    let mut head = row![icon(ic, 14.0, PRIMARY), bold(title, 13.0, TEXT)].spacing(9).align_y(Alignment::Center);
    head = head.push(space().width(Length::Fill));
    if let Some(d) = changes { head = head.push(d); }
    if let Some(s) = spinner { head = head.push(s); }
    let mut col = column![head].spacing(8);
    match c.name.as_str() {
        "run_command" => { let cmd = first(a, &["command"]); if !cmd.is_empty() { col = col.push(code(tail(cmd, 8), MUTED)); } }
        "write_file" | "edit_file" | "skill_create" | "todo_write" | "read_file" | "list_dir" | "search_files" | "web_search" | "web_fetch" | "" => {}
        _ => { if a.as_object().is_some_and(|o| !o.is_empty()) { col = col.push(txt(short(&a.to_string(), 140), 12.0, FAINT).font(Font::MONOSPACE)); } }
    }
    container(col).padding(pad(10.0, 14.0)).width(Length::Fill).style(theme::card_plain(hex(0x171B21), 14.0)).into()
}
