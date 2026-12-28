//! Where the app keeps its files: its private storage, which Android tells us at start.
use std::path::PathBuf;
use std::sync::OnceLock;

static HOME: OnceLock<PathBuf> = OnceLock::new();
static NATIVE: OnceLock<PathBuf> = OnceLock::new();

pub fn set_dirs(files: &str, native_libs: &str) {
    let _ = HOME.set(PathBuf::from(files));
    let _ = NATIVE.set(PathBuf::from(native_libs));
}

pub fn home() -> PathBuf {
    HOME.get().cloned().unwrap_or_else(std::env::temp_dir)
}

/// Where Android unpacked the programs that ship inside the app.
pub fn native_dir() -> PathBuf {
    NATIVE.get().cloned().unwrap_or_default()
}

pub fn dir(name: &str) -> PathBuf {
    let d = home().join(name);
    let _ = std::fs::create_dir_all(&d);
    d
}

pub fn now() -> i64 {
    chrono::Utc::now().timestamp()
}

pub fn new_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..16].to_string()
}
