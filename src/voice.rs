//! Live voice conversations. Nightperch installs the voice engine on request (pinned packages and
//! models, run by the bundled Python) and talks to it over pipes; all audio stays on this PC.
//! The worker is a child process, so it ends with the app like everything else.
use crate::{app::Msg, data};
use futures::channel::mpsc::{unbounded, UnboundedSender};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

const WORKER: &str = include_str!("../assets/voice/worker.py");
const INSTALLER: &str = include_str!("../assets/voice/install.py");
const LOCK: &str = include_str!("../assets/voice/requirements.lock");

/// Download size shown before installing.
pub const SIZE: &str = "about 1 GB";

/// (speaker number, name, description)
pub const VOICES: [(u8, &str, &str); 28] = [
    (3, "Heart", "American woman"),
    (2, "Bella", "American woman"),
    (6, "Nicole", "American woman, soft"),
    (9, "Sarah", "American woman"),
    (7, "Nova", "American woman"),
    (10, "Sky", "American woman"),
    (0, "Alloy", "American woman"),
    (1, "Aoede", "American woman"),
    (5, "Kore", "American woman"),
    (4, "Jessica", "American woman"),
    (8, "River", "American woman"),
    (16, "Michael", "American man"),
    (14, "Fenrir", "American man, deep"),
    (18, "Puck", "American man, lively"),
    (15, "Liam", "American man"),
    (11, "Adam", "American man"),
    (12, "Echo", "American man"),
    (13, "Eric", "American man"),
    (17, "Onyx", "American man, low"),
    (19, "Santa", "American man, jolly"),
    (21, "Emma", "British woman"),
    (22, "Isabella", "British woman"),
    (20, "Alice", "British woman"),
    (23, "Lily", "British woman"),
    (26, "George", "British man"),
    (25, "Fable", "British man"),
    (27, "Lewis", "British man"),
    (24, "Daniel", "British man"),
];

#[derive(Clone, Debug)]
pub enum Event {
    Listening,
    /// "Hey <name>" was said.
    Wake,
    Level(f32),
    /// How loud the reply being spoken is right now.
    Out(f32),
    /// The user started talking.
    Hearing,
    /// Whatever it was, it is over.
    Idle,
    Utterance(String),
    /// Dictation stopped listening and is writing down what it heard.
    Finishing,
    Dictated(String),
    /// the sentence so far, while it is still being said
    Partial(String),
    /// The user talked over the reply.
    BargeIn,
    Speaking(bool),
    /// The microphones and speakers there are, and which ones "Automatic" means.
    Devices {
        inputs: Vec<String>,
        outputs: Vec<String>,
        input: String,
        output: String,
    },
    /// A device was opened (`true` = the microphone).
    Using(bool, String),
    /// Nothing at all is coming from the microphone.
    Silent(bool),
    Progress(f32, String),
    Installed(Result<(), String>),
    Error(String),
    Gone,
}

static SINK: Mutex<Option<UnboundedSender<Event>>> = Mutex::new(None);
/// Counts deliberate stops, so only a worker that died by itself is reported.
static STOPS: AtomicU32 = AtomicU32::new(0);
static WORKING: Mutex<Option<(Child, ChildStdin)>> = Mutex::new(None);

fn emit(e: Event) {
    if let Some(s) = SINK.lock().unwrap().as_ref() {
        let _ = s.unbounded_send(e);
    }
}

fn events() -> impl futures::Stream<Item = Msg> {
    use futures::StreamExt;
    let (tx, rx) = unbounded();
    *SINK.lock().unwrap() = Some(tx);
    rx.map(Msg::Voice)
}
pub fn subscription() -> iced::Subscription<Msg> {
    iced::Subscription::run(events)
}

pub fn home() -> PathBuf {
    data::home().join("voice")
}

pub fn installed() -> bool {
    std::fs::read_to_string(home().join("lock.installed")).is_ok_and(|s| s == LOCK)
        && home().join("installed").is_file()
}

/// Installed by an earlier version, so only the parts that changed need fetching.
pub fn outdated() -> bool {
    !installed() && home().join("installed").is_file()
}

/// The bundled interpreter and package installer (they arrive with web search).
fn python() -> Result<(PathBuf, PathBuf), String> {
    let b = crate::search::bundle().ok_or("Nightperch's bundled Python is missing. Reinstall Nightperch.")?;
    Ok((b.join("python").join("python.exe"), b.join("uv.exe")))
}

fn command(exe: &std::path::Path) -> Command {
    use std::os::windows::process::CommandExt;
    let mut c = Command::new(exe);
    for v in
        ["PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "VIRTUAL_ENV", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "UV_PYTHON"]
    {
        c.env_remove(v);
    }
    c.creation_flags(0x08000000).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    c
}

fn unpack() -> Result<(), String> {
    let h = home();
    std::fs::create_dir_all(&h).map_err(|e| e.to_string())?;
    for (name, text) in [("worker.py", WORKER), ("install.py", INSTALLER), ("requirements.lock", LOCK)] {
        std::fs::write(h.join(name), text).map_err(|e| format!("could not write {name}: {e}"))?;
    }
    Ok(())
}

/// Download and set up the voice engine, reporting progress as events.
pub fn install() {
    std::thread::spawn(|| {
        let done = (|| -> Result<(), String> {
            let (py, uv) = python()?;
            unpack()?;
            let h = home();
            let _ = std::fs::remove_file(h.join("lock.installed"));
            let mut child = command(&py)
                .args(["-I", "-B"])
                .arg(h.join("install.py"))
                .arg(&h)
                .arg(uv)
                .arg(h.join("requirements.lock"))
                .spawn()
                .map_err(|e| format!("could not start the voice installer: {e}"))?;
            let mut failed = None;
            for line in BufReader::new(child.stdout.take().ok_or("no installer output")?).lines().map_while(Result::ok)
            {
                let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
                if let Some(e) = v["error"].as_str() {
                    failed = Some(e.to_string());
                } else {
                    emit(Event::Progress(
                        v["progress"].as_f64().unwrap_or(0.0) as f32,
                        v["text"].as_str().unwrap_or("").into(),
                    ));
                }
            }
            let ok = child.wait().map_err(|e| e.to_string())?.success();
            if let Some(e) = failed {
                return Err(e);
            }
            if !ok {
                return Err("the voice installer stopped unexpectedly".into());
            }
            std::fs::write(h.join("lock.installed"), LOCK).map_err(|e| e.to_string())
        })();
        emit(Event::Installed(done));
    });
}

fn parse(line: &str) -> Option<Event> {
    let v: Value = serde_json::from_str(line).ok()?;
    let s = |k: &str| v[k].as_str().unwrap_or("").to_string();
    Some(match v["ev"].as_str()? {
        "listening" => Event::Listening,
        "wake" => Event::Wake,
        "level" => Event::Level(v["v"].as_f64().unwrap_or(0.0) as f32),
        "out" => Event::Out(v["v"].as_f64().unwrap_or(0.0) as f32),
        "hearing" => Event::Hearing,
        "idle" => Event::Idle,
        "utterance" => Event::Utterance(s("text")),
        "partial" => Event::Partial(s("text")),
        "finishing" => Event::Finishing,
        "dictated" => Event::Dictated(s("text")),
        "barge_in" => Event::BargeIn,
        "speaking" => Event::Speaking(v["on"].as_bool().unwrap_or(false)),
        "devices" => {
            let list = |k: &str| {
                v[k].as_array()
                    .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                    .unwrap_or_default()
            };
            Event::Devices { inputs: list("inputs"), outputs: list("outputs"), input: s("input"), output: s("output") }
        }
        "using" => Event::Using(s("kind") == "input", s("name")),
        "silent" => Event::Silent(v["on"].as_bool().unwrap_or(false)),
        "error" | "fatal" => Event::Error(s("message")),
        _ => return None,
    })
}

fn start() -> Result<(Child, ChildStdin), String> {
    let (py, _) = python()?;
    unpack()?;
    let mut child = command(&py)
        .args(["-I", "-B", "-u"])
        .arg(home().join("worker.py"))
        .arg(home())
        .spawn()
        .map_err(|e| format!("could not start the voice engine: {e}"))?;
    let stdin = child.stdin.take().ok_or("no voice input pipe")?;
    let out = child.stdout.take().ok_or("no voice output pipe")?;
    let born = STOPS.load(Ordering::SeqCst);
    std::thread::spawn(move || {
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            if let Some(e) = parse(&line) {
                emit(e);
            }
        }
        if STOPS.load(Ordering::SeqCst) == born {
            emit(Event::Gone);
        }
    });
    Ok((child, stdin))
}

/// Send a command to the voice engine, starting it first if it isn't running.
pub fn send(cmd: Value) {
    let mut w = WORKING.lock().unwrap();
    if w.as_mut().is_some_and(|(c, _)| !matches!(c.try_wait(), Ok(None))) {
        *w = None;
    }
    if w.is_none() {
        match start() {
            Ok(p) => *w = Some(p),
            Err(e) => {
                emit(Event::Error(e));
                return;
            }
        }
    }
    if let Some((_, i)) = w.as_mut() {
        if writeln!(i, "{cmd}").and_then(|_| i.flush()).is_err() {
            *w = None;
        }
    }
}

/// End the voice engine and free its memory.
pub fn stop() {
    STOPS.fetch_add(1, Ordering::SeqCst);
    if let Some((mut c, i)) = WORKING.lock().unwrap().take() {
        drop(i);
        let _ = c.kill();
        let _ = c.wait();
    }
}

/// `mic` and `speaker` are device names; empty lets the engine choose.
pub fn listen(voice: u8, speed: f32, mic: &str, speaker: &str) {
    send(json!({"cmd": "listen", "voice": voice, "speed": speed, "mic": mic, "speaker": speaker}));
}
/// Ask what microphones and speakers there are (and switch speakers).
pub fn devices(speaker: &str) {
    send(json!({"cmd": "devices", "speaker": speaker}));
}
pub fn say(text: &str) {
    send(json!({"cmd": "say", "text": text}));
}
pub fn sample(voice: u8, speed: f32, speaker: &str) {
    let name = VOICES.iter().find(|v| v.0 == voice).map(|v| v.1).unwrap_or("your assistant");
    send(json!({"cmd": "hush"}));
    send(
        json!({"cmd": "say", "voice": voice, "speed": speed, "speaker": speaker, "text": format!("Hi, I'm {name}. Here's how I sound when we talk. What would you like to do today?")}),
    );
}

/// Wait for "Hey <name>" and nothing else; an empty name stops waiting.
pub fn wake(name: &str, mic: &str) {
    send(json!({"cmd": "wake", "name": name, "mic": mic}));
}

/// A name the wake-word model can spell: plain letters and single spaces.
pub fn clean_name(s: &str) -> Option<String> {
    let kept: String = s.chars().filter(|c| c.is_ascii_alphabetic() || *c == ' ' || *c == '\'').collect();
    let name = kept.split_whitespace().collect::<Vec<_>>().join(" ");
    ((2..=20).contains(&name.len())).then_some(name)
}

/// The names offered: two favourites and two drawn at random.
pub fn name_choices() -> Vec<String> {
    let mut pool = vec![
        "Nova", "Echo", "Atlas", "Juno", "Orion", "Pixel", "Willow", "Marlow", "Ziggy", "Juniper", "Comet", "Indigo",
        "Sable", "Clover",
    ];
    let dice = uuid::Uuid::new_v4().into_bytes();
    let mut out = vec!["Perch".to_string(), "Jarvis".to_string()];
    for d in &dice[..2] {
        out.push(pool.remove(*d as usize % pool.len()).to_string());
    }
    out
}

/// The part of a reply worth saying aloud: no code, markup, links or symbols.
pub fn speakable(text: &str) -> String {
    let mut out = String::new();
    let mut code = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            code = !code;
            if code {
                out.push_str("The code is on screen. ");
            }
            continue;
        }
        if code {
            continue;
        }
        let line =
            line.trim_start().trim_start_matches(['#', '>', '|']).trim_start_matches("- ").trim_start_matches("* ");
        let mut rest = line;
        // [words](address) is read as the words
        while let Some(a) = rest.find('[') {
            let Some(mid) = rest[a..].find("](") else { break };
            let Some(end) = rest[a + mid..].find(')') else { break };
            out.push_str(&rest[..a]);
            out.push_str(&rest[a + 1..a + mid]);
            rest = &rest[a + mid + end + 1..];
        }
        out.push_str(rest);
        out.push(' ');
    }
    out.split_whitespace()
        .map(|w| if w.starts_with("http://") || w.starts_with("https://") { "that link" } else { w })
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .filter(|c| !matches!(c, '*' | '`' | '_' | '~' | '|') && (*c as u32) < 0x2190)
        .collect()
}

/// Where the next piece to say ends in `text`, if a whole one is there. The first piece of a reply
/// may break at a comma so that speech starts sooner.
pub fn piece_end(text: &str, first: bool) -> Option<usize> {
    let b = text.as_bytes();
    for (i, c) in text.char_indices() {
        let next_space = b.get(i + c.len_utf8()).is_some_and(|n| n.is_ascii_whitespace());
        let end = match c {
            '\n' => i >= 8,
            '.' | '!' | '?' => next_space && i >= 2,
            ':' | ';' => next_space && i >= 40,
            ',' => next_space && first && i >= 24,
            _ => false,
        };
        if end {
            return Some(i + c.len_utf8());
        }
    }
    None
}

#[cfg(test)]
mod name_tests {
    use super::*;

    #[test]
    fn names_the_wake_model_can_spell() {
        assert_eq!(clean_name("  Mr   Jeeves ").as_deref(), Some("Mr Jeeves"));
        assert_eq!(clean_name("R2!"), None);
        assert_eq!(clean_name(""), None);
        let four = name_choices();
        assert_eq!((four.len(), four[0].as_str(), four[1].as_str()), (4, "Perch", "Jarvis"));
        assert_ne!(four[2], four[3]);
    }
}
