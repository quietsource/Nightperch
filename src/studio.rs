//! Making pictures, video, 3D models, music and sounds with Open Generation, the companion studio,
//! over its local API. Its address and key are read from its own settings each time, so nothing
//! has to be copied across and Nightperch keeps no copy of the key.
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// The switch in Settings.
static ENABLED: AtomicBool = AtomicBool::new(false);

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// Tool name, the API route behind it, the audio subtype, and what the model is told.
pub const TOOLS: &[(&str, &str, &str, &str, &str)] = &[
    ("generate_image", "images", "", "Make a picture on this PC. Describe it fully in the prompt.", r#"{"prompt":"...","width":1024,"height":1024}"#),
    ("generate_video", "video", "", "Make a short video clip on this PC, from words or from a picture. Takes minutes.", r#"{"prompt":"...","source_image":"path of a picture (optional)"}"#),
    ("generate_3d", "3d", "", "Make a 3D model on this PC, from words or from a picture.", r#"{"prompt":"...","source_image":"path of a picture (optional)","format":"glb|obj|stl"}"#),
    ("generate_music", "audio", "music", "Compose a piece of music on this PC.", r#"{"prompt":"style, mood, instruments","duration_secs":30}"#),
    ("generate_sound", "audio", "sfx", "Make a sound effect on this PC.", r#"{"prompt":"what is heard","duration_secs":5}"#),
];

pub fn is_tool(name: &str) -> bool {
    TOOLS.iter().any(|t| t.0 == name)
}

fn home() -> Option<PathBuf> {
    std::env::var_os("OPENGEN_HOME")
        .map(PathBuf::from)
        .or_else(|| dirs::data_local_dir().map(|d| d.join("OpenGeneration")))
}

/// What Open Generation's own settings say about its server.
#[derive(Debug, PartialEq)]
pub enum Link {
    NotInstalled,
    ApiOff,
    Ready { port: u16, key: String },
}

pub fn link() -> Link {
    let Some(home) = home() else { return Link::NotInstalled };
    let db = home.join("db").join("opengeneration.db");
    if !db.is_file() {
        return Link::NotInstalled;
    }
    let saved = rusqlite::Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
        .and_then(|c| c.query_row("SELECT value FROM settings WHERE key='app'", [], |r| r.get::<_, String>(0)));
    parse(saved.ok().as_deref().unwrap_or(""), |sealed| open_key(&home, sealed))
}

fn parse(settings: &str, open: impl Fn(&str) -> String) -> Link {
    let v: Value = serde_json::from_str(settings).unwrap_or(Value::Null);
    let key = open(v["api_key"].as_str().unwrap_or(""));
    if v["api_enabled"].as_bool() != Some(true) || key.is_empty() {
        return Link::ApiOff;
    }
    let port = v["api_port"].as_u64().and_then(|p| u16::try_from(p).ok()).unwrap_or(11510);
    Link::Ready { port, key }
}

#[cfg(windows)]
fn open_key(_home: &Path, sealed: &str) -> String {
    crate::secret::open(sealed)
}

#[cfg(not(windows))]
fn open_key(home: &Path, sealed: &str) -> String {
    crate::secret::open_with_key_file(sealed, &home.join("secret.key"))
}

/// Whether the tools are offered to the model.
pub fn available() -> bool {
    ENABLED.load(Ordering::Relaxed) && matches!(link(), Link::Ready { .. })
}

/// One line for the settings page.
pub fn status() -> &'static str {
    match link() {
        Link::NotInstalled => "Open Generation was not found on this PC.",
        Link::ApiOff => "Found. Turn on its API in Open Generation: Settings, API & MCP.",
        Link::Ready { .. } => "Connected. Keep Open Generation running, in its window or the tray.",
    }
}

fn request(name: &str, args: &Value) -> Result<(&'static str, Value), String> {
    let tool = TOOLS.iter().find(|t| t.0 == name).ok_or_else(|| format!("unknown tool '{name}'"))?;
    let mut body = serde_json::Map::new();
    for key in ["prompt", "negative_prompt", "source_image", "format", "width", "height", "seed", "duration_secs"] {
        let v = &args[key];
        // small models send numbers as words
        let v = match (key, v.as_str()) {
            ("width" | "height" | "seed" | "duration_secs", Some(s)) => serde_json::from_str::<Value>(s.trim()).unwrap_or(Value::Null),
            _ => v.clone(),
        };
        if !v.is_null() && v.as_str() != Some("") {
            body.insert(key.into(), v);
        }
    }
    if let Some(p) = body.get("source_image").and_then(Value::as_str) {
        if !is_picture(Path::new(p)) || !Path::new(p).is_file() {
            return Err(format!("source_image must be the path of an existing picture, not '{p}'"));
        }
    }
    if body.get("prompt").is_none() && body.get("source_image").is_none() {
        return Err("'prompt' is required".into());
    }
    if !tool.2.is_empty() {
        body.insert("subtype".into(), json!(tool.2));
    }
    Ok((tool.1, Value::Object(body)))
}

pub async fn run(name: &str, args: &Value) -> Result<String, String> {
    let (route, body) = request(name, args)?;
    let (port, key) = match link() {
        Link::Ready { port, key } => (port, key),
        Link::ApiOff => return Err("Open Generation's API is off. It is turned on in Open Generation under Settings, API & MCP.".into()),
        Link::NotInstalled => return Err("Open Generation is not installed on this PC.".into()),
    };
    // no overall time limit: a video can take a long while, and Stop drops the connection
    let client = reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(std::time::Duration::from_secs(5))
        .build()
        .map_err(|e| e.to_string())?;
    let reply = client
        .post(format!("http://127.0.0.1:{port}/v1/{route}/generations"))
        .bearer_auth(key)
        .json(&body)
        .send()
        .await
        .map_err(|e| {
            if e.is_connect() {
                "Open Generation isn't running. Open it, then try again.".to_string()
            } else {
                format!("Open Generation did not finish: {e}")
            }
        })?;
    let ok = reply.status().is_success();
    let v: Value = reply.json().await.map_err(|e| format!("Open Generation sent an unreadable answer: {e}"))?;
    if !ok {
        return Err(v["error"].as_str().unwrap_or("Open Generation refused the request.").to_string());
    }
    let path = v["file_path"].as_str().ok_or("Open Generation did not say where it saved the result.")?;
    Ok(format!(
        "{SAVED}{path}\nModel: {} · seed {}\nThe user already sees the result in the chat.",
        v["model"].as_str().unwrap_or("unknown"),
        v["seed"]
    ))
}

const SAVED: &str = "Saved to: ";

fn extension(p: &Path) -> String {
    p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

pub fn is_picture(p: &Path) -> bool {
    matches!(extension(p).as_str(), "png" | "jpg" | "jpeg" | "webp")
}

/// The file a finished generation saved, if this message reports one. Only kinds of file that are
/// safe to open with their usual program are accepted.
pub fn made(content: &str) -> Option<PathBuf> {
    let head = content.lines().next()?;
    let name = head.split("name=\"").nth(1)?.split('"').next()?;
    if !is_tool(name) || !head.contains("status=\"ok\"") {
        return None;
    }
    let path = PathBuf::from(content.lines().nth(1)?.strip_prefix(SAVED)?.trim());
    matches!(extension(&path).as_str(), "png" | "jpg" | "jpeg" | "webp" | "wav" | "mp3" | "mp4" | "webm" | "gif" | "obj" | "glb" | "stl")
        .then_some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_settings_are_read_as_open_generation_writes_them() {
        let open = |s: &str| s.strip_prefix("sealed:").unwrap_or("").to_string();
        assert_eq!(parse("", open), Link::ApiOff);
        assert_eq!(parse(r#"{"api_enabled":false,"api_key":"sealed:og-x"}"#, open), Link::ApiOff);
        assert_eq!(
            parse(r#"{"api_enabled":true,"api_port":12000,"api_key":"sealed:og-x"}"#, open),
            Link::Ready { port: 12000, key: "og-x".into() }
        );
    }

    #[test]
    fn requests_and_results_are_shaped_and_checked() {
        let (route, body) = request("generate_music", &json!({"prompt":"calm piano","duration_secs":"20","junk":1})).unwrap();
        assert_eq!((route, body), ("audio", json!({"prompt":"calm piano","duration_secs":20,"subtype":"music"})));
        assert!(request("generate_image", &json!({})).is_err());
        assert!(request("generate_3d", &json!({"source_image":"C:/secrets.txt"})).is_err());
        let ok = "<tool_result name=\"generate_image\" status=\"ok\">\nSaved to: C:/g/a.png\nModel: x\n</tool_result>";
        assert_eq!(made(ok), Some(PathBuf::from("C:/g/a.png")));
        assert_eq!(made(&ok.replace("a.png", "a.exe")), None);
        assert_eq!(made(&ok.replace("generate_image", "read_file")), None);
    }
}
