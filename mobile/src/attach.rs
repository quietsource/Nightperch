//! Pictures travel inside a message as a marker naming a file the app put away itself.
use base64::Engine;
use serde_json::{json, Value};
use std::path::Path;

const MARK: char = '\u{E000}';

pub fn image_marker(path: &str) -> String {
    format!("{MARK}{path}{MARK}")
}

/// The message without its markers, for showing and for background work.
pub fn blind(content: &str) -> String {
    content.split(MARK).step_by(2).collect()
}

pub fn pictures(content: &str) -> Vec<String> {
    content.split(MARK).skip(1).step_by(2).map(String::from).collect()
}

/// A marker is only text, and text can come from a web page or a file. So it may only name a
/// picture inside the app's own folder.
fn ours(path: &str) -> bool {
    let p = Path::new(path);
    p.starts_with(crate::data::home()) && !p.components().any(|c| c == std::path::Component::ParentDir)
}

pub fn wire(content: &str, anthropic: bool) -> Value {
    if !content.contains(MARK) {
        return json!(content);
    }
    let mut parts = vec![json!({"type": "text", "text": blind(content)})];
    for path in pictures(content).iter().filter(|p| ours(p)) {
        let Ok(bytes) = std::fs::read(path) else { continue };
        let mime = if path.ends_with(".png") { "image/png" } else { "image/jpeg" };
        let data = base64::engine::general_purpose::STANDARD.encode(bytes);
        parts.push(if anthropic {
            json!({"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}})
        } else {
            json!({"type": "image_url", "image_url": {"url": format!("data:{mime};base64,{data}")}})
        });
    }
    Value::Array(parts)
}
