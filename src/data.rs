//! Managed data space: everything Nightperch installs or stores lives under one root.
use std::path::PathBuf;

/// The app was first called Cypher. Moves a folder from its old name to its new one and leaves a
/// link behind, so paths saved under the old name keep working. If it cannot be moved (the old app
/// is still open), the old folder is used as it is.
pub fn adopt(old: PathBuf, new: PathBuf) -> PathBuf {
    let real = |p: &PathBuf| p.symlink_metadata().is_ok_and(|m| m.is_dir());
    if new.symlink_metadata().is_ok() || !real(&old) { return new; }
    if std::fs::rename(&old, &new).is_err() { return old; }
    if link(&old, &new) { return new; }
    if std::fs::rename(&new, &old).is_ok() { old } else { new }
}
/// A directory junction, which needs no special rights.
fn link(at: &std::path::Path, to: &std::path::Path) -> bool {
    let mut c = std::process::Command::new("cmd");
    #[cfg(windows)]
    { use std::os::windows::process::CommandExt; c.raw_arg(format!("/C mklink /J \"{}\" \"{}\"", at.display(), to.display())).creation_flags(0x08000000); }
    c.output().is_ok_and(|o| o.status.success()) && at.is_dir()
}

pub fn home() -> PathBuf {
    static DEFAULT: std::sync::LazyLock<PathBuf> = std::sync::LazyLock::new(|| {
        let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
        adopt(base.join("Cypher"), base.join("Nightperch"))
    });
    let p = std::env::var_os("NIGHTPERCH_HOME").map(PathBuf::from).unwrap_or_else(|| DEFAULT.clone());
    let _ = std::fs::create_dir_all(&p);
    p
}
fn sub(name: &str) -> PathBuf {
    let p = home().join(name);
    let _ = std::fs::create_dir_all(&p);
    p
}
/// Built-in models folder inside the managed data space.
pub fn default_models_dir() -> PathBuf { sub("models") }
fn models_pointer() -> PathBuf { home().join("models_dir.txt") }
/// Where downloads go and what gets indexed. User-selectable; falls back to the managed default.
pub fn models_dir() -> PathBuf {
    if let Ok(t) = std::fs::read_to_string(models_pointer()) {
        let p = PathBuf::from(t.trim());
        if !t.trim().is_empty() && (p.is_dir() || std::fs::create_dir_all(&p).is_ok()) { return p; }
    }
    default_models_dir()
}
pub fn set_models_dir(p: Option<&std::path::Path>) -> std::io::Result<()> {
    match p {
        Some(p) => { std::fs::create_dir_all(p)?; std::fs::write(models_pointer(), p.to_string_lossy().as_bytes()) }
        None => { let _ = std::fs::remove_file(models_pointer()); Ok(()) }
    }
}
pub fn models_dir_is_custom() -> bool { models_dir() != default_models_dir() }
/// Root for installed tools (runtime, embedding model). Normally the data home; tests may share one.
fn tools_root() -> PathBuf {
    let p = std::env::var_os("NIGHTPERCH_TOOLS_HOME").map(PathBuf::from).unwrap_or_else(home);
    let _ = std::fs::create_dir_all(&p);
    p
}
pub fn runtime_dir() -> PathBuf { let p = tools_root().join("runtime"); let _ = std::fs::create_dir_all(&p); p }
pub fn embed_dir() -> PathBuf { let p = tools_root().join("embed"); let _ = std::fs::create_dir_all(&p); p }
pub fn db_path() -> PathBuf {
    let dir = sub("db");
    let (old, new) = (dir.join("cypher.db"), dir.join("nightperch.db"));
    if new.exists() || !old.exists() { return new; }
    // the write-ahead files go first: if anything holds the database, nothing is moved
    let mut moved = vec![];
    for end in ["-wal", "-shm", ""] {
        let (a, b) = (dir.join(format!("cypher.db{end}")), dir.join(format!("nightperch.db{end}")));
        if !a.exists() { continue; }
        if std::fs::rename(&a, &b).is_err() {
            for (a, b) in moved { let _ = std::fs::rename(b, a); }
            return old;
        }
        moved.push((a, b));
    }
    new
}
pub fn browser_profile() -> PathBuf { sub("browser-profile") }
pub fn shots_dir() -> PathBuf { sub("shots") }
pub fn pid_file() -> PathBuf { home().join("server.pid") }

pub fn now() -> i64 { chrono::Utc::now().timestamp() }
pub fn new_id() -> String { uuid::Uuid::new_v4().simple().to_string()[..12].to_string() }
