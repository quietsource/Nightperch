//! Managed data space: everything the studios install or store lives under one root.
use std::path::{Path, PathBuf};

/// Names an earlier private build of the studios used. A PC that has them keeps using them, so no
/// model or result has to move.
pub const OLD_NAME: &str = "OpenGeneration";
const OLD_DB: &str = "opengeneration.db";
pub const OLD_PROCESS: &str = "opengeneration";
pub const OLD_MANIFEST: &str = "opengen.json";

/// A home set for testing, so a scratch run never touches real models or results.
fn scratch() -> Option<PathBuf> {
    std::env::var_os("NIGHTPERCH_STUDIO_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("NIGHTPERCH_HOME").map(|h| PathBuf::from(h).join("studio")))
}

pub fn home() -> PathBuf {
    static DEFAULT: std::sync::LazyLock<PathBuf> = std::sync::LazyLock::new(|| {
        let old = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from(".")).join(OLD_NAME);
        if old.join("db").join(OLD_DB).is_file() { old } else { crate::data::home().join("studio") }
    });
    let p = scratch().unwrap_or_else(|| DEFAULT.clone());
    let _ = std::fs::create_dir_all(&p);
    p
}

fn sub(name: &str) -> PathBuf {
    let p = home().join(name);
    let _ = std::fs::create_dir_all(&p);
    p
}

pub fn default_models_dir() -> PathBuf {
    sub("models")
}

fn models_pointer() -> PathBuf {
    home().join("models_dir.txt")
}

pub fn models_dir() -> PathBuf {
    if let Ok(t) = std::fs::read_to_string(models_pointer()) {
        let p = PathBuf::from(t.trim());
        if !t.trim().is_empty() && (p.is_dir() || std::fs::create_dir_all(&p).is_ok()) {
            return p;
        }
    }
    default_models_dir()
}

pub fn set_models_dir(p: Option<&Path>) -> std::io::Result<()> {
    match p {
        Some(p) => {
            std::fs::create_dir_all(p)?;
            std::fs::write(models_pointer(), p.to_string_lossy().as_bytes())
        }
        None => {
            let _ = std::fs::remove_file(models_pointer());
            Ok(())
        }
    }
}

pub fn runtime_dir() -> PathBuf {
    let p = std::env::var_os("NIGHTPERCH_TOOLS_HOME").map(PathBuf::from).unwrap_or_else(home).join("runtimes");
    let _ = std::fs::create_dir_all(&p);
    p
}

pub fn py_runtime_dir() -> PathBuf {
    let p = runtime_dir().join("py-env");
    let _ = std::fs::create_dir_all(&p);
    p
}

pub fn uv_dir() -> PathBuf {
    let p = runtime_dir().join("uv");
    let _ = std::fs::create_dir_all(&p);
    p
}

pub fn sd_runtime_dir() -> PathBuf {
    let p = runtime_dir().join("sd-cpp");
    let _ = std::fs::create_dir_all(&p);
    p
}

/// `Documents/Nightperch/<name>`. A scratch home keeps results inside it.
pub fn default_output_dir(name: &str) -> PathBuf {
    let base = if scratch().is_some() {
        home().join("Documents")
    } else {
        dirs::document_dir().unwrap_or_else(home)
    };
    let old = base.join(OLD_NAME);
    if old.is_dir() { old.join(name) } else { base.join("Nightperch").join(name) }
}

pub fn gallery_dir(kind: &str) -> PathBuf {
    let p = sub("gallery").join(kind);
    let _ = std::fs::create_dir_all(&p);
    p
}

pub fn db_path() -> PathBuf {
    let old = home().join("db").join(OLD_DB);
    if old.is_file() { old } else { sub("db").join("studio.db") }
}

pub fn now() -> i64 {
    chrono::Utc::now().timestamp()
}

pub fn new_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..12].to_string()
}

pub fn dir_size(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Ok(meta) = entry.metadata() {
                if meta.is_dir() {
                    total += dir_size(&p);
                } else {
                    total += meta.len();
                }
            }
        }
    }
    total
}

pub fn fmt_bytes(b: u64) -> String {
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const KB: f64 = 1024.0;
    let f = b as f64;
    if f >= GB {
        format!("{:.2} GB", f / GB)
    } else if f >= MB {
        format!("{:.1} MB", f / MB)
    } else if f >= KB {
        format!("{:.0} KB", f / KB)
    } else {
        format!("{b} B")
    }
}
