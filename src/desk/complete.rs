//! Smart Autocomplete: after a pause in typing, a few grey words appear at the cursor; Tab takes
//! them. Written by a model on this PC only: the one that is loaded, or a small one kept for the
//! purpose. What is typed is read from the focused box when a pause comes and is not stored.
use super::win;
use crate::app::{App, Msg};
use crate::theme::{self, *};
use crate::ui::*;
use crate::ui2::{card, cell};
use crate::{data, llm, runtime};
use iced::widget::{column, row, text_input, Column};
use iced::{Length, Task};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Settings {
    pub on: bool,
    /// suggest as soon as a box gets the cursor
    pub on_focus: bool,
    /// after taking one, offer the next
    pub chaining: bool,
    /// 0 the loaded model, 1..=3 a small model of its own
    pub tier: u8,
    pub length: u8,
    pub delay_ms: u32,
    pub border: bool,
    pub about: String,
    pub ignored: String,
}
impl Default for Settings {
    fn default() -> Self {
        Settings {
            on: false,
            on_focus: false,
            chaining: false,
            tier: 0,
            length: 1,
            delay_ms: 750,
            border: true,
            about: String::new(),
            ignored: String::new(),
        }
    }
}

/// (name, what it is, repository, file, bytes, revision, SHA-256)
pub const TIERS: [(&str, &str, &str, &str, u64, &str, &str); 3] = [
    (
        "Lightweight",
        "Qwen2.5 0.5B",
        "bartowski/Qwen2.5-0.5B-Instruct-GGUF",
        "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        397_808_192,
        "41ba88dbac95fed2528c92514c131d73eb5a174b",
        "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653",
    ),
    (
        "Balanced",
        "Qwen2.5 1.5B",
        "bartowski/Qwen2.5-1.5B-Instruct-GGUF",
        "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        986_048_768,
        "9eadc66189c7641e1ddd226b8267a9119b2ce2d4",
        "1adf0b11065d8ad2e8123ea110d1ec956dab4ab038eab665614adba04b6c3370",
    ),
    (
        "Intelligent",
        "Qwen2.5 3B",
        "bartowski/Qwen2.5-3B-Instruct-GGUF",
        "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        1_929_903_264,
        "f302c64a2269a69fb27b2f9473b362f5bb8e78d8",
        "9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94",
    ),
];

fn tier_path(tier: u8) -> Option<PathBuf> {
    let t = TIERS.get((tier as usize).checked_sub(1)?)?;
    let dir = data::embed_dir().parent().map(|p| p.join("complete")).unwrap_or_else(|| data::home().join("complete"));
    let _ = std::fs::create_dir_all(&dir);
    Some(dir.join(t.3))
}

#[derive(Default)]
pub struct State {
    pub turn: u64,
    /// the suggestion on screen, and the window it belongs to
    pub offer: Option<(String, isize)>,
    pub running: Option<iced::task::Handle>,
    /// (bytes so far) of a model being fetched
    pub fetching: Option<(u8, Arc<AtomicU64>, Arc<AtomicBool>)>,
    pub error: String,
}

#[derive(Clone, Debug)]
pub struct Context {
    pub before: String,
    pub after: String,
    pub at: win::Rect,
    pub window: isize,
    pub app: String,
    pub title: String,
}

#[derive(Clone, Debug)]
pub enum Act {
    /// what is left of a suggestion after one word of it was taken
    Rest(u64, Option<(String, win::Rect, isize)>),
    Pause(u64),
    Read(u64, Option<Context>),
    Ready(u64, Context, Result<String, String>),
    Fetched(u8, Result<(), String>),
    CancelFetch,
    Delete(u8),
    On(bool),
    OnFocus(bool),
    Chaining(bool),
    Tier(u8),
    Length(u8),
    Delay(u32),
    Border(bool),
    About(String),
    Ignored(String),
}

// ---------------------------------------------------------------- the small model's server

static SERVER: Mutex<Option<(u8, u16, Child)>> = Mutex::new(None);

pub fn stop_server() {
    if let Some((_, _, mut c)) = SERVER.lock().unwrap().take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

async fn server(tier: u8) -> Result<u16, String> {
    {
        let mut s = SERVER.lock().unwrap();
        if let Some((t, port, c)) = s.as_mut() {
            if *t == tier && matches!(c.try_wait(), Ok(None)) {
                return Ok(*port);
            }
        }
    }
    static STARTING: AtomicBool = AtomicBool::new(false);
    if STARTING.swap(true, Ordering::SeqCst) {
        return Err("still loading".into());
    }
    let out = start_server(tier).await;
    STARTING.store(false, Ordering::SeqCst);
    out
}

async fn start_server(tier: u8) -> Result<u16, String> {
    stop_server();
    let info = runtime::installed().ok_or("the model runtime is not installed yet")?;
    let model = tier_path(tier).filter(|p| p.is_file()).ok_or("its model is not downloaded")?;
    let port = runtime::free_port();
    // on the graphics card when it fits, else on the processor
    for layers in ["99", "0"] {
        let mut cmd = Command::new(&info.exe);
        cmd.args([
            "-m",
            &model.to_string_lossy(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "-c",
            "4096",
            "-np",
            "1",
            "-ngl",
            layers,
        ]);
        cmd.env("LLAMA_API_KEY", runtime::api_key())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        if let Some(d) = std::path::Path::new(&info.exe).parent() {
            cmd.current_dir(d);
        }
        let child = cmd.spawn().map_err(|e| format!("could not start it: {e}"))?;
        *SERVER.lock().unwrap() = Some((tier, port, child));
        for _ in 0..200 {
            tokio::time::sleep(Duration::from_millis(300)).await;
            if SERVER.lock().unwrap().as_mut().is_none_or(|s| !matches!(s.2.try_wait(), Ok(None))) {
                break;
            }
            let ok = llm::http()
                .get(format!("http://127.0.0.1:{port}/health"))
                .timeout(Duration::from_secs(2))
                .send()
                .await
                .is_ok_and(|r| r.status().is_success());
            if ok {
                return Ok(port);
            }
        }
        stop_server();
    }
    Err("the autocomplete model did not start".into())
}

// ---------------------------------------------------------------- the suggestion

/// Apps put stand-ins where they have pictures, links and controls ("OBJ" boxes, private glyphs,
/// invisible marks). The model copies them back by the dozen, so they are taken out on the way in
/// and again on the way out.
pub fn clean(text: &str) -> String {
    text.replace("\r\n", "\n")
        .replace('\r', "\n")
        .chars()
        .filter(|&c| {
            c == '\n'
                || c == '\t'
                || !(c.is_control()
                    || matches!(c, '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202f}' | '\u{2060}'..='\u{206f}')
                    || matches!(c, '\u{feff}' | '\u{fff9}'..='\u{ffff}' | '\u{e000}'..='\u{f8ff}'))
        })
        .collect()
}

/// Showing it what completing looks like keeps a small model from answering what was typed,
/// which is what it does when simply handed the text.
const EXAMPLES: [(&str, &str); 6] = [
    ("see you at the", " usual place around 7."),
    ("I wanted to follow up on", " our conversation from last week."),
    ("could you let me know", " when you have a moment?"),
    ("thanks so much, I really", " appreciate it."),
    // a word half typed is finished, and a statement is carried on as one
    ("I'll send it over tomor", "row morning."),
    ("I looked at the numbers today and", " they look better than last month."),
];

/// (who is speaking, what they say)
fn messages(c: &Context, about: &str) -> Vec<(&'static str, String)> {
    let mut system = "You autocomplete. Given the start of something a person is typing, reply with only the few words that finish it, as the same person.".to_string();
    if !about.trim().is_empty() {
        system.push_str(&format!(" About how they write: {}", about.trim()));
    }
    if !c.title.is_empty() {
        system.push_str(&format!(" They are typing in: {}", clean(&c.title).chars().take(80).collect::<String>()));
    }
    let mut out = vec![("system", system)];
    for (typed, rest) in EXAMPLES {
        out.push(("user", typed.to_string()));
        out.push(("assistant", rest.to_string()));
    }
    let skip = c.before.chars().count().saturating_sub(1200);
    let typed: String = c.before.chars().skip(skip).collect();
    out.push(("user", typed.trim_end_matches(' ').to_string()));
    out
}

/// (tokens asked for, whether the suggestion may run past the line)
fn budget(length: u8) -> (u32, bool) {
    match length {
        0 => (7, false),
        1 => (18, false),
        _ => (48, true),
    }
}

/// How much of the end of `before` the suggestion starts by saying again, in bytes of `s`.
fn echoed(before: &str, s: &str) -> usize {
    let before = before.trim_end();
    let from = before.char_indices().rev().nth(100).map_or(0, |x| x.0);
    let tail = &before[from..];
    let said = s.trim_start();
    let lead = s.len() - said.len();
    // from the longest end of the text that starts a word
    for (i, _) in tail.char_indices() {
        if i > 0 && !tail[..i].ends_with(|c: char| c.is_whitespace()) {
            continue;
        }
        let part = &tail[i..];
        if part.chars().count() >= 2 && said.get(..part.len()).is_some_and(|x| x.eq_ignore_ascii_case(part)) {
            return lead + part.len();
        }
    }
    0
}

/// Stop where the suggestion starts going round: a line or a run of words said twice.
fn once(s: &str) -> String {
    let mut lines: Vec<&str> = vec![];
    for line in s.split('\n') {
        if !line.trim().is_empty() && lines.iter().any(|l| l.trim().eq_ignore_ascii_case(line.trim())) {
            break;
        }
        lines.push(line);
    }
    let s = lines.join("\n");
    // where each word starts and ends
    let mut words: Vec<(usize, usize)> = vec![];
    let mut at = None;
    for (i, c) in s.char_indices().chain([(s.len(), ' ')]) {
        match (c.is_whitespace(), at) {
            (false, None) => at = Some(i),
            (true, Some(a)) => {
                words.push((a, i));
                at = None;
            }
            _ => {}
        }
    }
    let word = |k: usize| s[words[k].0..words[k].1].trim_matches(|c: char| c.is_ascii_punctuation()).to_lowercase();
    for start in 0..words.len() {
        for n in 1..=(words.len() - start) / 2 {
            // one word twice is ordinary English ("had had"); three times over is not
            let times = if n == 1 { 3 } else { 2 };
            if start + n * times <= words.len() && (n..n * times).all(|k| word(start + k) == word(start + k % n)) {
                return s[..words[start + n - 1].1].to_string();
            }
        }
    }
    s
}

/// Cut what the model wrote down to something worth offering.
pub fn tidy(before: &str, after: &str, raw: &str, truncated: bool, multiline: bool) -> String {
    let mut s = clean(&if raw.contains("<think>") { llm::split_think(raw).1 } else { raw.to_string() });
    if let Some(i) = s.find("<|") {
        s.truncate(i);
    }
    s = s.trim_end().trim_start_matches('\n').to_string();
    let end = if multiline { s.find("\n\n") } else { s.find('\n') };
    if let Some(i) = end {
        s.truncate(i);
    }
    // a word the token limit cut in half is dropped
    if truncated && !s.ends_with(|c: char| c.is_whitespace() || ".,;:!?)".contains(c)) {
        if let Some(i) = s.rfind(char::is_whitespace) {
            if i > 0 {
                s.truncate(i);
            }
        }
    }
    let again = echoed(before, &s);
    s = s[again..].to_string();
    s = once(&s).trim_end().to_string();
    if before.ends_with(|c: char| c.is_whitespace()) {
        s = s.trim_start().to_string();
    } else if again == 0
        // (after a letter it may be the rest of a word, and the model says which with its own space)
        && before.ends_with(|c: char| ".,;:!?".contains(c))
        && s.starts_with(|c: char| c.is_alphanumeric())
    {
        s.insert(0, ' ');
    }
    let longest = if multiline { 240 } else { 100 };
    if s.chars().count() > longest {
        let cut: String = s.chars().take(longest).collect();
        s = cut.rsplit_once(char::is_whitespace).map_or(cut.clone(), |x| x.0.trim_end().to_string());
    }
    // never offer what is already there after the cursor, or a line they have just written
    let next: String = after.trim_start().chars().take(12).collect();
    if next.chars().count() >= 4 && s.trim_start().starts_with(&next) {
        return String::new();
    }
    let said = s.trim().to_lowercase();
    if said.split_whitespace().count() >= 3 && before.to_lowercase().contains(&said) {
        return String::new();
    }
    // the model talking about itself is not the person typing
    if said.starts_with("i'm sorry") || said.contains("as an ai") || said.chars().count() < 2 {
        return String::new();
    }
    if !said.chars().any(char::is_alphanumeric) {
        return String::new();
    }
    s
}

async fn suggest(
    port: Option<u16>,
    tier: u8,
    remote: Option<llm::Engine>,
    ask: Vec<(&'static str, String)>,
    tokens: u32,
    multiline: bool,
) -> Result<(String, bool), String> {
    let port = match (tier, port) {
        (0, Some(p)) => Some(p),
        (0, None) => None,
        (t, _) => Some(server(t).await?),
    };
    if let Some(port) = port {
        let turns: Vec<_> = ask.iter().map(|(role, content)| serde_json::json!({"role": role, "content": content})).collect();
        let stop = if multiline { "\n\n" } else { "\n" };
        let body = serde_json::json!({
            "messages": turns, "max_tokens": tokens, "temperature": 0.2, "top_p": 0.9,
            "repeat_penalty": 1.1, "repeat_last_n": 96, "cache_prompt": true, "stop": [stop],
            // a reasoning model would spend the few words there are on reasoning
            "chat_template_kwargs": {"enable_thinking": false},
        });
        let r = llm::http()
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .timeout(Duration::from_secs(20))
            .bearer_auth(runtime::api_key())
            .json(&body)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !r.status().is_success() {
            return Err(format!("the model answered {}", r.status()));
        }
        let v: serde_json::Value = r.json().await.map_err(|e| e.to_string())?;
        let choice = &v["choices"][0];
        return Ok((choice["message"]["content"].as_str().unwrap_or("").to_string(), choice["finish_reason"] == "length"));
    }
    // the Nightperch Engine
    let engine = remote.ok_or("no local model is loaded")?;
    let turns = ask.into_iter().map(|(role, content)| llm::ChatMsg { role: role.into(), content }).collect();
    let r = tokio::time::timeout(Duration::from_secs(20), llm::complete_seeing(engine, turns, tokens))
        .await
        .map_err(|_| "the model took too long".to_string())??;
    Ok((r, true))
}

impl App {
    /// Drop any suggestion and whatever was on its way.
    pub fn complete_dismiss(&mut self) {
        let c = &mut self.desk.complete;
        c.turn += 1;
        if let Some(r) = c.running.take() {
            r.abort();
        }
        if c.offer.take().is_some() {
            win::ghost(None);
        }
    }

    /// The person typed (or a box took the cursor): wait for a pause.
    pub fn complete_typed(&mut self) -> Task<Msg> {
        self.complete_dismiss();
        let s = &self.settings.desk.complete;
        if !s.on {
            return Task::none();
        }
        let (turn, delay) = (self.desk.complete.turn, s.delay_ms);
        Task::perform(async move { tokio::time::sleep(Duration::from_millis(delay as u64)).await }, move |_| {
            Msg::Desk(super::Act::Complete(Act::Pause(turn)))
        })
    }

    /// Focus moved without typing.
    pub fn complete_focused(&mut self) -> Task<Msg> {
        if self.settings.desk.complete.on && self.settings.desk.complete.on_focus {
            self.complete_typed()
        } else {
            self.complete_dismiss();
            Task::none()
        }
    }

    pub fn complete_accept(&mut self) -> Task<Msg> {
        let Some((text, window)) = self.desk.complete.offer.take() else { return Task::none() };
        win::ghost(None);
        self.desk.complete.turn += 1;
        let turn = self.desk.complete.turn;
        let chain = self.settings.desk.complete.chaining;
        Task::perform(
            async move {
                let _ = tokio::task::spawn_blocking(move || {
                    if win::front().window != window {
                        return;
                    }
                    if text.contains('\n') || text.chars().count() > 80 {
                        win::paste(&text)
                    } else {
                        win::type_text(&text)
                    }
                })
                .await;
                tokio::time::sleep(Duration::from_millis(250)).await;
            },
            move |_| Msg::Desk(super::Act::Complete(if chain { Act::Pause(turn) } else { Act::CancelFetch })),
        )
    }

    /// Take the next word of the suggestion and keep offering the rest.
    pub fn complete_accept_word(&mut self) -> Task<Msg> {
        let Some((text, window)) = self.desk.complete.offer.take() else { return Task::none() };
        win::ghost(None);
        self.desk.complete.turn += 1;
        let turn = self.desk.complete.turn;
        let (word, rest) = split_word(&text);
        let (word, rest) = (word.to_string(), rest.to_string());
        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || {
                    if win::front().window != window {
                        return None;
                    }
                    win::type_text(&word);
                    // the app moves its cursor when it gets round to the keys
                    std::thread::sleep(Duration::from_millis(80));
                    win::caret().filter(|c| c.window == window).map(|c| (rest, c.at, window))
                })
                .await
                .unwrap_or_default()
            },
            move |left| Msg::Desk(super::Act::Complete(Act::Rest(turn, left))),
        )
    }

    pub fn complete_act(&mut self, a: Act) -> Task<Msg> {
        match a {
            Act::Rest(turn, left) => {
                if let Some((rest, at, window)) = left.filter(|l| turn == self.desk.complete.turn && !l.0.is_empty()) {
                    self.desk.complete.offer = Some((rest.clone(), window));
                    win::ghost(Some((rest, at, self.settings.desk.complete.border)));
                }
            }
            Act::Pause(turn) => {
                if turn != self.desk.complete.turn
                    || !self.settings.desk.complete.on
                    || self.desk.dictate.phase != super::dictate::Phase::Idle
                {
                    return Task::none();
                }
                return Task::perform(
                    async {
                        tokio::task::spawn_blocking(|| {
                            let front = win::front();
                            if front.ours {
                                return None;
                            }
                            win::caret().map(|c| Context {
                                before: c.before,
                                after: c.after,
                                at: c.at,
                                window: c.window,
                                app: front.app,
                                title: front.title,
                            })
                        })
                        .await
                        .unwrap_or_default()
                    },
                    move |c| Msg::Desk(super::Act::Complete(Act::Read(turn, c))),
                );
            }
            Act::Read(turn, c) => {
                if turn != self.desk.complete.turn {
                    return Task::none();
                }
                let Some(mut c) = c else { return Task::none() };
                c.before = clean(&c.before);
                c.after = clean(&c.after);
                let s = &self.settings.desk.complete;
                if c.before.trim().chars().count() < 3 || super::highlight::ignored(&s.ignored, &c.app) {
                    return Task::none();
                }
                let tier = s.tier;
                let (port, engine) = if tier != 0 {
                    (None, None)
                } else {
                    // only models on this PC ever see what is typed
                    if self.working() {
                        return Task::none();
                    }
                    let perch = self.settings.active_remote.as_ref().is_some_and(|r| r.0 == crate::engine::ENGINE_ID);
                    (self.port(), self.engine().filter(|_| perch))
                };
                if tier == 0 && port.is_none() && engine.is_none() {
                    return Task::none();
                }
                let (tokens, multiline) = budget(s.length);
                let ask = messages(&c, &s.about);
                let (task, handle) = Task::perform(suggest(port, tier, engine, ask, tokens, multiline), move |r| {
                    let (raw, cut) = match r {
                        Ok(x) => x,
                        Err(e) => return Msg::Desk(super::Act::Complete(Act::Ready(turn, c.clone(), Err(e)))),
                    };
                    Msg::Desk(super::Act::Complete(Act::Ready(
                        turn,
                        c.clone(),
                        Ok(if cut { format!("\u{1}{raw}") } else { raw }),
                    )))
                })
                .abortable();
                self.desk.complete.running = Some(handle);
                return task;
            }
            Act::Ready(turn, c, r) => {
                if turn != self.desk.complete.turn {
                    return Task::none();
                }
                self.desk.complete.running = None;
                match r {
                    Err(e) => self.desk.complete.error = e,
                    Ok(raw) => {
                        self.desk.complete.error.clear();
                        let cut = raw.starts_with('\u{1}');
                        let multiline = budget(self.settings.desk.complete.length).1;
                        let s = tidy(&c.before, &c.after, raw.trim_start_matches('\u{1}'), cut, multiline);
                        if !s.is_empty() && win::front().window == c.window {
                            self.desk.complete.offer = Some((s.clone(), c.window));
                            win::ghost(Some((s, c.at, self.settings.desk.complete.border)));
                        }
                    }
                }
            }
            Act::Tier(t) => {
                self.settings.desk.complete.tier = t;
                self.save_settings();
                stop_server();
                if let Some(path) = tier_path(t).filter(|p| !p.is_file()) {
                    if let Some((_, _, stop)) = self.desk.complete.fetching.take() {
                        stop.store(true, Ordering::SeqCst);
                    }
                    let (done, cancel) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
                    self.desk.complete.fetching = Some((t, done.clone(), cancel.clone()));
                    let x = TIERS[t as usize - 1];
                    let url = format!("https://huggingface.co/{}/resolve/{}/{}", x.2, x.5, x.3);
                    let (size, sha) = (x.4, x.6);
                    return Task::perform(
                        async move {
                            crate::fetch::file(&url, None, size, &path, &cancel, &mut |n| {
                                done.fetch_add(n, Ordering::Relaxed);
                            })
                            .await?;
                            crate::fetch::require_sha256(&path, sha).await
                        },
                        move |r| Msg::Desk(super::Act::Complete(Act::Fetched(t, r))),
                    );
                }
            }
            Act::Fetched(t, r) => {
                if self.desk.complete.fetching.as_ref().is_some_and(|f| f.0 == t) {
                    self.desk.complete.fetching = None;
                }
                match r {
                    Ok(()) => self.toast("The autocomplete model is ready.", false),
                    Err(e) => self.toast(format!("Download failed: {e}"), true),
                }
            }
            Act::CancelFetch => {
                if let Some((_, _, stop)) = self.desk.complete.fetching.take() {
                    stop.store(true, Ordering::SeqCst);
                }
            }
            Act::Delete(t) => {
                stop_server();
                if let Some(p) = tier_path(t) {
                    let _ = std::fs::remove_file(p);
                }
                if self.settings.desk.complete.tier == t {
                    self.settings.desk.complete.tier = 0;
                    self.save_settings();
                }
            }
            a => {
                let s = &mut self.settings.desk.complete;
                match a {
                    Act::On(v) => s.on = v,
                    Act::OnFocus(v) => s.on_focus = v,
                    Act::Chaining(v) => s.chaining = v,
                    Act::Length(v) => s.length = v,
                    Act::Delay(v) => s.delay_ms = v,
                    Act::Border(v) => s.border = v,
                    Act::About(v) => s.about = v,
                    Act::Ignored(v) => s.ignored = v,
                    _ => {}
                }
                if !s.on {
                    self.complete_dismiss();
                    stop_server();
                }
                self.save_settings();
                self.desk_sync();
            }
        }
        Task::none()
    }

    pub fn complete_settings(&self) -> El<'_> {
        let s = &self.settings.desk.complete;
        let act = |a: Act| Msg::Desk(super::Act::Complete(a));
        let chip = |key: String, label: &str, on: bool, msg: Msg| {
            self.tap(
                &key,
                txt(label.to_string(), 12.0, if on { TEXT } else { MUTED }),
                Some(msg),
                Look::chip(on).p(pad(5.0, 11.0)),
            )
        };
        let field = |ph: &str, v: &str, f: fn(String) -> Act| {
            text_input(ph, v)
                .on_input(move |t| Msg::Desk(super::Act::Complete(f(t))))
                .padding(pad(9.0, 12.0))
                .size(13)
                .font(sans())
                .style(theme::input_style)
        };
        let mut tiers = row![chip("ct0".into(), "Default", s.tier == 0, act(Act::Tier(0)))].spacing(4);
        for (i, t) in TIERS.iter().enumerate() {
            tiers = tiers.push(chip(format!("ct{}", i + 1), t.0, s.tier == i as u8 + 1, act(Act::Tier(i as u8 + 1))));
        }
        let mut length = row![].spacing(4);
        for (i, l) in ["Short", "Medium", "Lengthy"].into_iter().enumerate() {
            length = length.push(chip(format!("cl{i}"), l, s.length == i as u8, act(Act::Length(i as u8))));
        }
        let mut delay = row![].spacing(4);
        for d in [300u32, 500, 750, 1000, 1500] {
            delay = delay.push(chip(format!("cd{d}"), &format!("{d} ms"), s.delay_ms == d, act(Act::Delay(d))));
        }
        let hint = match s.tier {
            0 => {
                let remote = self.settings.active_remote.as_ref().is_some_and(|r| r.0 != crate::engine::ENGINE_ID);
                if remote {
                    "Default uses the loaded model, but yours is an online API and typed text is never sent to one. Pick a small model instead.".to_string()
                } else {
                    "The model loaded in Nightperch writes the suggestions. A small model of its own is faster."
                        .to_string()
                }
            }
            t => {
                let x = TIERS[t as usize - 1];
                format!("{} ({}), kept for suggestions.", x.1, crate::hf::human(x.4))
            }
        };
        let mut main: Vec<El<'_>> = vec![
            self.setting("Smart Autocomplete", "Pause while typing in another app and a suggestion appears. Tab takes it, Ctrl+Right takes one word, Esc dismisses it. Password boxes are never read.", self.switch("ac-on", s.on, Some(act(Act::On(!s.on))))),
            cell(column![txt("Model", 14.0, TEXT), txt(hint, 12.0, FAINT), tiers.wrap()].spacing(8)),
        ];
        if let Some((t, done, _)) = &self.desk.complete.fetching {
            let total = TIERS[*t as usize - 1].4;
            let p = done.load(Ordering::Relaxed) as f32 / total as f32;
            main.push(cell(
                column![
                    row![
                        txt(format!("Downloading {} · {:.0}%", TIERS[*t as usize - 1].0, p * 100.0), 12.5, MUTED)
                            .width(Length::Fill),
                        self.btn(
                            "ac-cancel",
                            Some("x"),
                            "Cancel",
                            Some(act(Act::CancelFetch)),
                            Look::tonal().p(pad(5.0, 11.0)),
                            TEXT
                        )
                    ],
                    self.bar(p.min(1.0), PRIMARY, 6.0)
                ]
                .spacing(6),
            ));
        } else if s.tier > 0 {
            if tier_path(s.tier).is_some_and(|p| p.is_file()) {
                main.push(self.setting(
                    "Downloaded",
                    "",
                    self.btn(
                        "ac-del",
                        Some("trash"),
                        "Delete model",
                        Some(act(Act::Delete(s.tier))),
                        Look::tonal().p(pad(6.0, 12.0)),
                        TEXT,
                    ),
                ));
            } else {
                main.push(self.setting(
                    "Not downloaded",
                    "",
                    self.btn(
                        "ac-get",
                        Some("download"),
                        "Download",
                        Some(act(Act::Tier(s.tier))),
                        Look::primary().p(pad(6.0, 14.0)),
                        ON_PRIMARY,
                    ),
                ));
            }
        }
        let suggestions = vec![
            self.setting("Length", "", length.into()),
            self.setting("Pause before suggesting", "", delay.wrap().into()),
            self.setting(
                "Suggest when a box takes the cursor",
                "Without waiting for you to type.",
                self.switch("ac-focus", s.on_focus, Some(act(Act::OnFocus(!s.on_focus)))),
            ),
            self.setting(
                "Suggestion chaining",
                "After you take one, offer the next.",
                self.switch("ac-chain", s.chaining, Some(act(Act::Chaining(!s.chaining)))),
            ),
            self.setting("Animated border", "", self.switch("ac-border", s.border, Some(act(Act::Border(!s.border))))),
        ];
        let writing = vec![
            cell(
                column![
                    txt("About your writing", 14.0, TEXT),
                    txt(
                        "A few words the model should know, for example your name, your job, or British spelling.",
                        12.0,
                        FAINT
                    ),
                    field("I write short, friendly emails in British English", &s.about, Act::About)
                ]
                .spacing(6),
            ),
            cell(
                column![
                    txt("Ignored apps", 14.0, TEXT),
                    txt("Program names, separated by commas.", 12.0, FAINT),
                    field("code, windowsterminal", &s.ignored, Act::Ignored)
                ]
                .spacing(6),
            ),
        ];
        let mut c: Column<'_, Msg> =
            column![card("Autocomplete", main), card("Suggestions", suggestions), card("Your writing", writing)]
                .spacing(22);
        if !self.desk.complete.error.is_empty() {
            c = c.push(txt(format!("Last attempt: {}", self.desk.complete.error), 12.0, AMBER));
        }
        c.into()
    }
}

/// The next word of a suggestion, with the space before it, and what follows.
fn split_word(text: &str) -> (&str, &str) {
    let start = text.len() - text.trim_start().len();
    let end = text[start..].find(char::is_whitespace).map_or(text.len(), |i| start + i);
    text.split_at(end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_suggestion_is_one_clean_line() {
        assert_eq!(tidy("Thanks for ", "", " the update.\nBest", false, false), "the update.");
        assert_eq!(tidy("Thanks for", "", " the upd", true, false), " the");
        assert_eq!(tidy("See you ", "on Monday", "on Monday at noon", false, false), "");
        assert_eq!(tidy("a", "", " b", false, false), "");
        // the space the model leaves out after a stop is put in; a half word is finished without
        assert_eq!(tidy("Done.", "", "See you", false, false), " See you");
        assert_eq!(tidy("tomor", "", "row", false, false), "row");
    }

    #[test]
    fn stand_ins_for_pictures_never_reach_the_screen() {
        assert_eq!(clean("a\u{fffc}\u{fffc}\u{200b}b\u{e001}"), "ab");
        assert_eq!(tidy("Look at this ", "", "\u{fffc}\u{fffc}\u{fffc}\u{fffc}", false, false), "");
    }

    #[test]
    fn nothing_is_offered_twice() {
        assert_eq!(tidy("Well ", "", "see you soon see you soon see you soon", false, false), "see you soon");
        assert_eq!(tidy("Thank you for your ", "", "Thank you for your patience.", false, false), "patience.");
        assert_eq!(tidy("Notes:\n", "", "call the bank\ncall the bank\ncall the bank", false, true), "call the bank");
        assert_eq!(tidy("I am on my way. ", "", "I am on my way.", false, false), "");
        assert_eq!(tidy("She ", "", "had had enough", false, false), "had had enough");
    }

    #[test]
    fn a_suggestion_is_taken_a_word_at_a_time() {
        assert_eq!(split_word(" the quick fox"), (" the", " quick fox"));
        assert_eq!(split_word("fox"), ("fox", ""));
        assert_eq!(split_word(""), ("", ""));
    }
}
