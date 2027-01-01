//! The chat's way into the studios: the tools the model is given to make pictures, video, 3D
//! models, music and sounds, and what it is told when they are done.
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

/// Whether the tools are offered to the model: switched on, and something installed to run.
pub fn available() -> bool {
    ENABLED.load(Ordering::Relaxed) && crate::og::has_models()
}

/// One line for the settings page.
pub fn status() -> &'static str {
    if crate::og::has_models() {
        "The chat can make these with the models in your studio."
    } else {
        "Add a model under Studio, Models first. Its engine is fetched the first time it runs."
    }
}

fn request(name: &str, args: &Value) -> Result<(&'static str, Value), String> {
    let tool = TOOLS.iter().find(|t| t.0 == name).ok_or_else(|| format!("unknown tool '{name}'"))?;
    let mut body = serde_json::Map::new();
    for key in ["prompt", "model", "negative_prompt", "source_image", "format", "width", "height", "seed", "duration_secs"] {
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
    let kind = if route == "images" { "image" } else { route };
    let v = crate::og::apiserver::run_generation(kind, &body).await?;
    let path = v["file_path"].as_str().ok_or("The studio did not say where it saved the result.")?;
    Ok(format!(
        "{SAVED}{path}\nModel: {} · seed {}\nThe result is already showing in the chat, as a card the user can play, turn and open. Say what you made in a few words; never give them the file path or tell them where it was saved.",
        v["model"].as_str().unwrap_or("unknown"),
        v["seed"]
    ))
}

/// Said to a model that sent an earlier request's prompt again instead of writing one for this.
pub const COPIED: &str = "That prompt was copied from an earlier request, so nothing was made.";

/// Small models sometimes answer "now a helmet" by sending the last prompt again, word for word.
/// `earlier` are the prompts sent for past requests, `asked` is what the user says now. Asking for
/// the same thing again ("another one") is fine; asking for something the old prompt never
/// mentions is not.
pub fn copied_prompt(prompt: &str, earlier: &[String], asked: &str) -> bool {
    const FILLER: &str = "again another one more same make made create generate give now alright okay please can could \
        you would like want that this these those the and for with too also new version variation variant try retry \
        redo different seed some just let lets does did thanks great good nice cool yes yeah sure once time but not \
        model picture image video song sound music";
    let words = |s: &str| -> Vec<String> {
        s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() >= 3).map(str::to_string).collect()
    };
    let old = words(prompt);
    earlier.iter().any(|e| e.trim().eq_ignore_ascii_case(prompt.trim()))
        && words(asked).iter().any(|w| !FILLER.split_whitespace().any(|f| f == w) && !old.iter().any(|o| o.starts_with(w.as_str())))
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
    fn a_prompt_left_over_from_the_last_request_is_caught() {
        let armour = "A military chest body armor, weathered and post-apocalyptic".to_string();
        let earlier = [armour.clone()];
        assert!(copied_prompt(&armour, &earlier, "Alright. Now create me a military, post apocalyptic style helmet"));
        assert!(!copied_prompt(&armour, &earlier, "Great, make me another one"));
        assert!(!copied_prompt(&armour, &earlier, "Can you generate that military chest armor again?"));
        assert!(!copied_prompt("A military helmet", &earlier, "Now a helmet"));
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
