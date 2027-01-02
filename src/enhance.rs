//! The prompt model: a small model of our choosing that rewrites what the user typed to a fixed
//! standard before the chat's own model reads it. It has its own llama-server, on the CPU so the
//! graphics memory stays with the chat model, started when needed and stopped after a quiet spell.
use crate::{data, runtime};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const NAME: &str = "Qwen 3.5 2B";
const REPO: &str = "unsloth/Qwen3.5-2B-GGUF";
const FILE: &str = "Qwen3.5-2B-Q4_K_M.gguf";
const SIZE: u64 = 1_280_835_840;
const SHA256: &str = "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223";
const LINGER: Duration = Duration::from_secs(300);

static SERVER: Mutex<Option<(Child, u16)>> = Mutex::new(None);
static STARTING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static LAST_USE: Mutex<Option<Instant>> = Mutex::new(None);
static STATUS: Mutex<String> = Mutex::new(String::new());
static FETCHING: AtomicBool = AtomicBool::new(false);

/// The standard every enhanced prompt is held to.
const STANDARD: &str = "You rewrite a user's message into a clearer prompt for another AI. You never answer it and never do what it asks.

The standard:
1. Say what is wanted first, plainly, as the user speaking.
2. Keep every detail: names, numbers, file paths, links, quoted text, limits and preferences, exactly as written.
3. Add nothing the user did not say or clearly mean. No new features, tools, languages, steps or requirements.
4. If the message has several asks, list them as short numbered points.
5. State what a finished result looks like only if the user's words make it clear.
6. Fix spelling and grammar. Keep it short: a clear message needs little change.
7. Keep the user's tone and language. Words like \"it\" or \"that\" stay if you cannot tell what they mean.

Reply with the rewritten message only: no preamble, no quotes around it, no comments.";

/// Worked examples. A small model told only the rules tends to do the request instead of rewriting it.
const EXAMPLES: [(&str, &str); 4] = [
    (
        "write me a poem about my dog rex hes 12 and loves the beach, not too long",
        "Write a short poem about my dog Rex. He is 12 and loves the beach.",
    ),
    (
        "draft a msg to my boss asking if i can take friday off bc my sister is visiting",
        "Draft a message to my boss asking whether I can take Friday off because my sister is visiting.",
    ),
    (
        "the search box dont work when theres a space in it, can you sort that and also make the button bigger",
        "1. Fix the search box so it works when the search contains a space.\n2. Make the button bigger.",
    ),
    (
        "nope still broken, it does the same thing when i press back",
        "That did not fix it: the same thing still happens when I press back.",
    ),
];

fn ask(text: &str) -> String {
    format!("Rewrite this message. Do not answer it.\n<message>\n{text}\n</message>")
}

pub fn model_path() -> PathBuf {
    data::embed_dir().join(FILE)
}
pub fn downloaded() -> bool {
    model_path().exists()
}
pub fn status() -> String {
    STATUS.lock().unwrap().clone()
}
fn set_status(s: impl Into<String>) {
    *STATUS.lock().unwrap() = s.into();
}

/// Fetch the model if it is not here yet.
pub async fn download() -> Result<(), String> {
    if downloaded() {
        return Ok(());
    }
    if FETCHING.swap(true, Ordering::SeqCst) {
        return Err("the prompt model is still downloading".into());
    }
    let path = model_path();
    let part = path.with_extension("unchecked");
    let url = format!("https://huggingface.co/{REPO}/resolve/main/{FILE}");
    let got = async {
        if !part.exists() {
            let mut seen = |n: u64| set_status(format!("Downloading {NAME}: {}%", n * 100 / SIZE));
            crate::fetch::file(&url, None, SIZE, &part, &AtomicBool::new(false), &mut seen).await?;
        }
        set_status(format!("Checking {NAME}"));
        if let Err(e) = crate::fetch::require_sha256(&part, SHA256).await {
            let _ = std::fs::remove_file(&part);
            return Err(e);
        }
        std::fs::rename(&part, &path).map_err(|e| e.to_string())
    }
    .await;
    FETCHING.store(false, Ordering::SeqCst);
    set_status(match &got {
        Ok(()) => String::new(),
        Err(e) => format!("Download failed: {e}"),
    });
    got
}

pub fn stop() {
    if let Some((mut c, _)) = SERVER.lock().unwrap().take() {
        let _ = c.kill();
        let _ = c.wait();
    }
}

/// Stop the server once it has had nothing to do for a while.
pub fn stop_if_idle() {
    if LAST_USE.lock().unwrap().is_some_and(|t| t.elapsed() > LINGER) {
        *LAST_USE.lock().unwrap() = None;
        stop();
    }
}

fn running() -> Option<u16> {
    let mut s = SERVER.lock().unwrap();
    let (child, port) = s.as_mut()?;
    if child.try_wait().ok().flatten().is_none() {
        return Some(*port);
    }
    *s = None;
    None
}

async fn server() -> Result<u16, String> {
    let _one = STARTING.lock().await;
    if let Some(p) = running() {
        return Ok(p);
    }
    let info = runtime::installed().ok_or("the model runtime is not set up yet")?;
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        l.local_addr().map_err(|e| e.to_string())?.port()
    };
    let log = std::fs::File::create(data::home().join("enhance.log")).map_err(|e| e.to_string())?;
    let mut cmd = Command::new(&info.exe);
    cmd.arg("-m")
        .arg(model_path())
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .args(["-c", "8192", "-np", "1", "-ngl", "0", "--device", "none", "--jinja", "--cache-ram", "0"])
        .env("LLAMA_API_KEY", runtime::api_key())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    if let Some(d) = Path::new(&info.exe).parent() {
        cmd.current_dir(d);
    }
    let child = cmd.spawn().map_err(|e| format!("could not start the prompt model: {e}"))?;
    *SERVER.lock().unwrap() = Some((child, port));
    let http = reqwest::Client::new();
    for _ in 0..300 {
        tokio::time::sleep(Duration::from_millis(200)).await;
        if running().is_none() {
            return Err("the prompt model stopped while loading (see enhance.log)".into());
        }
        let health = http.get(format!("http://127.0.0.1:{port}/health")).send().await;
        if health.is_ok_and(|r| r.status().is_success()) {
            return Ok(port);
        }
    }
    stop();
    Err("the prompt model took too long to load".into())
}

/// Messages left as they are: short replies, commands, pasted code and anything already long.
pub fn worth_it(text: &str) -> bool {
    let t = text.trim();
    t.split_whitespace().count() >= 5 && t.len() <= 4000 && !t.starts_with('/') && !t.contains("```")
}

/// Whether the rewrite kept what must not change and did not balloon.
fn faithful(original: &str, rewrite: &str) -> bool {
    let low = rewrite.to_lowercase();
    let exact = |w: &str| {
        w.chars().any(|c| c.is_ascii_digit() || c == '/' || c == '\\' || c == '_' || c == '`')
            || w.trim_end_matches(['.', ',', '?', '!']).contains('.')
    };
    !rewrite.is_empty()
        && rewrite.len() <= original.len() * 3 + 400
        && original
            .split_whitespace()
            .filter(|w| exact(w))
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '/' && c != '\\' && c != '_'))
            .all(|w| low.contains(&w.to_lowercase()))
}

/// Rewrite `text` to the standard. An error leaves the user's own words to be sent.
pub async fn enhance(text: String) -> Result<String, String> {
    download().await?;
    set_status("Loading the prompt model");
    let port = server().await;
    set_status("");
    let port = port?;
    *LAST_USE.lock().unwrap() = Some(Instant::now());
    let mut messages = vec![serde_json::json!({"role": "system", "content": STANDARD})];
    for (said, better) in EXAMPLES {
        messages.push(serde_json::json!({"role": "user", "content": ask(said)}));
        messages.push(serde_json::json!({"role": "assistant", "content": better}));
    }
    messages.push(serde_json::json!({"role": "user", "content": ask(&text)}));
    let body = serde_json::json!({
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1200,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let reply: serde_json::Value = reqwest::Client::new()
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .bearer_auth(runtime::api_key())
        .timeout(Duration::from_secs(120))
        .json(&body)
        .send()
        .await
        .map_err(|e| e.to_string())?
        .error_for_status()
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    *LAST_USE.lock().unwrap() = Some(Instant::now());
    let said = reply["choices"][0]["message"]["content"].as_str().unwrap_or_default();
    let said = said.rsplit("</think>").next().unwrap_or(said);
    let said = said.replace("<message>", "").replace("</message>", "");
    let said = said.trim().to_string();
    if !faithful(&text, &said) {
        return Err("the rewrite changed or lost details, so your own words are kept".into());
    }
    Ok(said)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_messages_worth_rewriting_and_only_faithful_rewrites() {
        assert!(worth_it("can u make the login page look nicer"));
        for plain in ["yes go ahead", "/schedule daily 9am check the news", "why does this fail ```x = 1``` here"] {
            assert!(!worth_it(plain), "{plain}");
        }
        let said = "fix the bug in src/app.rs, it crashes after 30 seconds";
        assert!(faithful(said, "Fix the crash in src/app.rs that happens after 30 seconds."));
        assert!(!faithful(said, "Fix the crash that happens after a while."));
        assert!(!faithful(said, &"src/app.rs 30 ".repeat(100)));
    }
}
