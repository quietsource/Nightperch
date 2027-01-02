//! Rewind: every file the agent writes or edits is kept as it was, so the changes made for one
//! request can be taken back (and put back). A file the user has touched since is left alone.
//! A shell command can change anything, so the whole workspace is compared before and after it;
//! dependency, build and version-control folders are left out, as is anything outside the workspace.
use crate::data;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Larger files are not copied.
const MAX_FILE: u64 = 20 * 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Change {
    pub path: PathBuf,
    /// content hashes; `None` is "no such file"
    pub before: Option<String>,
    pub after: Option<String>,
}

/// What was changed for one request.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Turn {
    pub changes: Vec<Change>,
    pub undone: bool,
}

impl Turn {
    /// One entry per file: how it was before the request, and how the request left it.
    pub fn net(&self) -> Vec<Change> {
        let mut files: Vec<Change> = vec![];
        for c in &self.changes {
            match files.iter_mut().find(|f| f.path == c.path) {
                Some(f) => f.after = c.after.clone(),
                None => files.push(c.clone()),
            }
        }
        files.retain(|f| f.before != f.after);
        files
    }
}

/// The journal of one chat, by the id of the request's message.
pub type Journal = BTreeMap<i64, Turn>;

fn root() -> PathBuf {
    data::home().join("rewind")
}

fn hash(bytes: &[u8]) -> String {
    ring::digest::digest(&ring::digest::SHA256, bytes).as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn load_from(dir: &Path, conv: &str) -> Journal {
    std::fs::read(dir.join(format!("{conv}.json")))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}
fn save_to(dir: &Path, conv: &str, j: &Journal) {
    let _ = std::fs::write(dir.join(format!("{conv}.json")), serde_json::to_vec(j).unwrap_or_default());
}
pub fn load(conv: &str) -> Journal {
    load_from(&root(), conv)
}

/// A kept copy, by its hash.
pub fn content(hash: &str) -> Option<Vec<u8>> {
    std::fs::read(root().join("blobs").join(hash)).ok()
}

/// The content of a file as it is now, or `None` if there is none. `Err` if it cannot be kept.
pub fn snapshot(path: &Path) -> Result<Option<Vec<u8>>, ()> {
    match std::fs::metadata(path) {
        Err(_) => Ok(None),
        Ok(m) if m.is_file() && m.len() <= MAX_FILE => std::fs::read(path).map(Some).map_err(|_| ()),
        Ok(_) => Err(()),
    }
}

fn keep(dir: &Path, bytes: &Option<Vec<u8>>) -> Option<String> {
    let b = bytes.as_ref()?;
    let h = hash(b);
    let blobs = dir.join("blobs");
    let _ = std::fs::create_dir_all(&blobs);
    let p = blobs.join(&h);
    if !p.exists() {
        let _ = std::fs::write(p, b);
    }
    Some(h)
}

pub fn record_in(dir: &Path, conv: &str, turn: i64, path: &Path, before: Option<Vec<u8>>, after: Option<Vec<u8>>) {
    if before == after {
        return;
    }
    let _ = std::fs::create_dir_all(dir);
    let mut j = load_from(dir, conv);
    let t = j.entry(turn).or_default();
    t.undone = false;
    t.changes.push(Change { path: path.to_path_buf(), before: keep(dir, &before), after: keep(dir, &after) });
    save_to(dir, conv, &j);
}
pub fn record(conv: &str, turn: i64, path: &Path, before: Option<Vec<u8>>, after: Option<Vec<u8>>) {
    record_in(&root(), conv, turn, path, before, after)
}

/// Take a request's changes back, or put them back again. Returns how many files were restored and
/// the ones left alone because they are no longer as expected.
pub fn flip_in(dir: &Path, conv: &str, turn: i64) -> (usize, Vec<PathBuf>) {
    let mut j = load_from(dir, conv);
    let Some(t) = j.get_mut(&turn) else { return (0, vec![]) };
    let undoing = !t.undone;
    let (mut done, mut left) = (0, vec![]);
    for c in t.net() {
        let (expect, want) = if undoing { (&c.after, &c.before) } else { (&c.before, &c.after) };
        let now = snapshot(&c.path).ok().map(|b| b.as_deref().map(hash));
        if now.as_ref() == Some(want) {
            done += 1;
            continue;
        }
        if now.as_ref() != Some(expect) {
            left.push(c.path.clone());
            continue;
        }
        let ok = match want {
            None => std::fs::remove_file(&c.path).is_ok(),
            Some(h) => std::fs::read(dir.join("blobs").join(h)).ok().is_some_and(|b| {
                if let Some(p) = c.path.parent() {
                    let _ = std::fs::create_dir_all(p);
                }
                std::fs::write(&c.path, b).is_ok()
            }),
        };
        if ok {
            done += 1;
        } else {
            left.push(c.path.clone());
        }
    }
    if done > 0 {
        t.undone = undoing;
        save_to(dir, conv, &j);
    }
    (done, left)
}
pub fn flip(conv: &str, turn: i64) -> (usize, Vec<PathBuf>) {
    flip_in(&root(), conv, turn)
}

// ------------------------------------------------------------------ whole folders (shell commands)

/// Folders that are rebuilt or managed by something else.
const SKIPPED: &[&str] = &[
    ".git",
    ".jj",
    ".hg",
    ".svn",
    "node_modules",
    "target",
    ".venv",
    "venv",
    "__pycache__",
    ".tools",
    ".gradle",
    ".next",
    ".cache",
];

/// Build output that shares its name with folders people write by hand, so it is told apart by
/// what lies next to or inside it.
fn built(dir: &Path) -> bool {
    let name = dir.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    // .NET: bin and obj beside a project file
    let dotnet = matches!(name.as_str(), "bin" | "obj")
        && dir.parent().and_then(|p| std::fs::read_dir(p).ok()).is_some_and(|entries| {
            entries.flatten().any(|e| {
                let ext = e.path().extension().map(|x| x.to_ascii_lowercase());
                ext.is_some_and(|x| x == "csproj" || x == "fsproj" || x == "vbproj")
            })
        });
    dotnet || dir.join("CMakeCache.txt").is_file()
}

#[derive(Clone, Copy)]
pub struct Bounds {
    pub files: usize,
    /// content copied, in all
    pub bytes: u64,
}
const BOUNDS: Bounds = Bounds { files: 20_000, bytes: 512 * 1024 * 1024 };

/// A file as it was seen: unchanged size and time means unchanged content.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Seen {
    size: u64,
    time: u128,
    /// `None` if it was too large to keep
    hash: Option<String>,
}
pub type Tree = BTreeMap<PathBuf, Seen>;

fn index_file(dir: &Path, root: &Path) -> PathBuf {
    dir.join("index").join(format!("{}.json", &hash(root.to_string_lossy().as_bytes())[..24]))
}

/// Every file under `root`, its content kept. `Err` if all of it cannot be seen: a partial picture
/// would make old files look newly made, and undoing would then delete them.
pub fn scan_in(dir: &Path, root: &Path, limit: Bounds) -> Result<Tree, String> {
    let index = index_file(dir, root);
    let known: Tree = std::fs::read(&index)
        .ok()
        .and_then(|b| serde_json::from_slice::<Vec<(PathBuf, Seen)>>(&b).ok())
        .map(|v| v.into_iter().collect())
        .unwrap_or_default();
    // sizes are added up before anything is read, so a folder too large costs only a listing
    let (mut found, mut bytes) = (vec![], 0u64);
    let walk = walkdir::WalkDir::new(root).into_iter().filter_entry(|e| {
        e.depth() == 0
            || !(e.file_type().is_dir()
                && (SKIPPED.iter().any(|s| e.file_name().eq_ignore_ascii_case(s)) || built(e.path())))
    });
    for entry in walk {
        let entry = entry.map_err(|e| format!("part of the folder could not be read ({e})"))?;
        if !entry.file_type().is_file() {
            continue;
        }
        if found.len() >= limit.files {
            return Err(format!("the folder has more than {} files", limit.files));
        }
        let meta = entry.metadata().map_err(|e| e.to_string())?;
        let size = meta.len();
        let time = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        if size <= MAX_FILE {
            bytes += size;
        }
        if bytes > limit.bytes {
            return Err(format!("the folder holds more than {} MB", limit.bytes / (1024 * 1024)));
        }
        found.push((entry.into_path(), size, time));
    }
    let mut tree = Tree::new();
    for (path, size, time) in found {
        let small = size <= MAX_FILE;
        let kept = known
            .get(&path)
            .filter(|k| {
                k.size == size && k.time == time && k.hash.as_ref().is_some_and(|h| dir.join("blobs").join(h).exists())
            })
            .map(|k| k.hash.clone());
        // unreadable (locked by another program) counts as not kept
        let hash = match kept {
            Some(h) => h,
            None if small => std::fs::read(&path).ok().and_then(|b| keep(dir, &Some(b))),
            None => None,
        };
        tree.insert(path, Seen { size, time, hash });
    }
    if let Some(p) = index.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    let _ = std::fs::write(&index, serde_json::to_vec(&tree.iter().collect::<Vec<_>>()).unwrap_or_default());
    Ok(tree)
}

/// Journal what differs between two looks at a folder. Returns the files that changed but could
/// not be kept.
pub fn record_tree_in(dir: &Path, conv: &str, turn: i64, before: &Tree, after: &Tree) -> Vec<PathBuf> {
    let mut lost = vec![];
    let mut changes = vec![];
    for path in before.keys().chain(after.keys().filter(|p| !before.contains_key(*p))) {
        let (b, a) = (before.get(path), after.get(path));
        if b == a {
            continue;
        }
        // a side that exists must have been kept, or there is nothing to put back
        if b.is_some_and(|s| s.hash.is_none()) || a.is_some_and(|s| s.hash.is_none()) {
            lost.push(path.clone());
            continue;
        }
        let (b, a) = (b.and_then(|s| s.hash.clone()), a.and_then(|s| s.hash.clone()));
        if b != a {
            changes.push(Change { path: path.clone(), before: b, after: a });
        }
    }
    if !changes.is_empty() {
        let _ = std::fs::create_dir_all(dir);
        let mut j = load_from(dir, conv);
        let t = j.entry(turn).or_default();
        t.undone = false;
        t.changes.extend(changes);
        save_to(dir, conv, &j);
    }
    lost
}
pub fn scan(root_folder: &Path) -> Result<Tree, String> {
    scan_in(&root(), root_folder, BOUNDS)
}
pub fn record_tree(conv: &str, turn: i64, before: &Tree, after: &Tree) -> Vec<PathBuf> {
    record_tree_in(&root(), conv, turn, before, after)
}

/// Delete kept copies that no journal or folder index refers to any more, and indexes of folders
/// not worked in for a month.
pub fn sweep_in(dir: &Path, spare: std::time::Duration) {
    let age = |p: &Path| {
        std::fs::metadata(p).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).unwrap_or_default()
    };
    let files =
        |d: PathBuf| std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_file());
    let mut used = std::collections::HashSet::new();
    for p in files(dir.to_path_buf()) {
        let Some(j) = std::fs::read(&p).ok().and_then(|b| serde_json::from_slice::<Journal>(&b).ok()) else { return };
        used.extend(j.into_values().flat_map(|t| t.changes).flat_map(|c| [c.before, c.after]).flatten());
    }
    for p in files(dir.join("index")) {
        if age(&p).as_secs() > 30 * 86_400 {
            let _ = std::fs::remove_file(&p);
            continue;
        }
        used.extend(
            std::fs::read(&p)
                .ok()
                .and_then(|b| serde_json::from_slice::<Vec<(PathBuf, Seen)>>(&b).ok())
                .into_iter()
                .flatten()
                .filter_map(|(_, s)| s.hash),
        );
    }
    for p in files(dir.join("blobs")) {
        // a fresh copy may belong to a journal that is just being written
        if age(&p) >= spare && !p.file_name().is_some_and(|n| used.contains(n.to_string_lossy().as_ref())) {
            let _ = std::fs::remove_file(&p);
        }
    }
}
pub fn sweep() {
    sweep_in(&root(), std::time::Duration::from_secs(3600))
}

/// Forget a deleted chat's journal. Kept copies may be shared, so they stay until unused.
pub fn forget(conv: &str) {
    let _ = std::fs::remove_file(root().join(format!("{conv}.json")));
}

#[cfg(test)]
mod tests {
    #[test]
    fn build_output_is_told_from_source() {
        let root = std::env::temp_dir().join(format!("np-built-{}", std::process::id()));
        for d in ["app/bin", "app/obj", "tool/bin", "out"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
        }
        std::fs::write(root.join("app/App.csproj"), "").unwrap();
        std::fs::write(root.join("out/CMakeCache.txt"), "").unwrap();
        assert!(super::built(&root.join("app/bin")) && super::built(&root.join("app/obj")));
        assert!(super::built(&root.join("out")));
        assert!(!super::built(&root.join("tool/bin")));
        let _ = std::fs::remove_dir_all(root);
    }

    use super::*;

    #[test]
    fn undo_redo_and_leaving_the_users_edits_alone() {
        let d = std::env::temp_dir().join(format!("np-rewind-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let (a, b, journal) = (d.join("a.txt"), d.join("b.txt"), d.join("journal"));
        std::fs::write(&a, "one").unwrap();
        let change = |p: &Path, text: &str| {
            let before = snapshot(p).unwrap();
            std::fs::write(p, text).unwrap();
            record_in(&journal, "c", 1, p, before, snapshot(p).unwrap());
        };
        change(&a, "two");
        change(&a, "three");
        change(&b, "new");
        assert_eq!(flip_in(&journal, "c", 1), (2, vec![]));
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "one");
        assert!(!b.exists());
        assert_eq!(flip_in(&journal, "c", 1), (2, vec![]));
        assert_eq!(
            (std::fs::read_to_string(&a).unwrap(), std::fs::read_to_string(&b).unwrap()),
            ("three".into(), "new".into())
        );
        std::fs::write(&a, "mine now").unwrap();
        assert_eq!(flip_in(&journal, "c", 1), (1, vec![a.clone()]));
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "mine now");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn what_a_command_did_to_a_folder_can_be_taken_back() {
        let d = std::env::temp_dir().join(format!("np-rewind-tree-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let (work, journal) = (d.join("work"), d.join("journal"));
        std::fs::create_dir_all(work.join("sub")).unwrap();
        std::fs::create_dir_all(work.join("node_modules")).unwrap();
        let (edited, removed, made, skipped) = (
            work.join("a.txt"),
            work.join("sub").join("b.txt"),
            work.join("new.txt"),
            work.join("node_modules").join("x.js"),
        );
        std::fs::write(&edited, "one").unwrap();
        std::fs::write(&removed, "keep me").unwrap();
        let all = Bounds { files: 100, bytes: 1 << 20 };
        let before = scan_in(&journal, &work, all).unwrap();
        // what a command might do
        std::fs::write(&edited, "one and two").unwrap();
        std::fs::remove_dir_all(work.join("sub")).unwrap();
        std::fs::write(&made, "made").unwrap();
        std::fs::write(&skipped, "built").unwrap();
        let after = scan_in(&journal, &work, all).unwrap();
        assert!(record_tree_in(&journal, "c", 1, &before, &after).is_empty());
        sweep_in(&journal, std::time::Duration::ZERO);
        assert_eq!(flip_in(&journal, "c", 1), (3, vec![]));
        assert_eq!(std::fs::read_to_string(&edited).unwrap(), "one");
        assert_eq!(std::fs::read_to_string(&removed).unwrap(), "keep me");
        assert!(!made.exists() && skipped.exists());
        assert_eq!(flip_in(&journal, "c", 1), (3, vec![]));
        assert!(made.exists() && !removed.exists());
        assert!(scan_in(&journal, &work, Bounds { files: 1, bytes: 1 << 20 }).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
