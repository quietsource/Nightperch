//! Rewind: every file the agent writes or edits is kept as it was, until the user accepts the
//! change or rejects it and gets the file back. A file the user has touched since is left alone.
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
    /// still waiting to be accepted or rejected (changes recorded by older versions are not)
    #[serde(default)]
    pub pending: bool,
}

/// What was changed for one request.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Turn {
    pub changes: Vec<Change>,
}

/// The journal of one chat, by the id of the request's message.
pub type Journal = BTreeMap<i64, Turn>;

/// One file waiting to be accepted or rejected.
#[derive(Clone, Debug, PartialEq)]
pub struct Pending {
    pub path: PathBuf,
    /// what the agent did, as (before, after) stretches. There is more than one when the file was
    /// changed by someone else in between, which is not the agent's doing and is not counted.
    pub stretches: Vec<(Option<String>, Option<String>)>,
}

impl Pending {
    fn before(&self) -> &Option<String> {
        &self.stretches[0].0
    }
    fn after(&self) -> &Option<String> {
        &self.stretches[self.stretches.len() - 1].1
    }
}

/// Every file with changes not yet dealt with, across all requests, oldest first.
pub fn pending(j: &Journal) -> Vec<Pending> {
    let mut files: Vec<Pending> = vec![];
    for c in j.values().flat_map(|t| &t.changes).filter(|c| c.pending) {
        let stretch = (c.before.clone(), c.after.clone());
        match files.iter_mut().find(|f| f.path == c.path) {
            Some(f) => match f.stretches.last_mut() {
                Some(last) if last.1 == c.before => last.1 = stretch.1,
                _ => f.stretches.push(stretch),
            },
            None => files.push(Pending { path: c.path.clone(), stretches: vec![stretch] }),
        }
    }
    // changed and changed back is nothing to decide about
    files.retain(|f| f.stretches.iter().any(|(a, b)| a != b) && (f.stretches.len() > 1 || f.before() != f.after()));
    files
}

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
    let change = Change { path: path.to_path_buf(), before: keep(dir, &before), after: keep(dir, &after), pending: true };
    t.changes.push(change);
    save_to(dir, conv, &j);
}
pub fn record(conv: &str, turn: i64, path: &Path, before: Option<Vec<u8>>, after: Option<Vec<u8>>) {
    record_in(&root(), conv, turn, path, before, after)
}

fn settle(j: &mut Journal, path: &Path) {
    j.values_mut().flat_map(|t| &mut t.changes).filter(|c| c.path == path).for_each(|c| c.pending = false);
}

/// Keep a file's changes (or every file's, with no `path`).
pub fn accept_in(dir: &Path, conv: &str, path: Option<&Path>) {
    let mut j = load_from(dir, conv);
    for f in pending(&j) {
        if path.is_none_or(|p| p == f.path) {
            settle(&mut j, &f.path);
        }
    }
    save_to(dir, conv, &j);
}
pub fn accept(conv: &str, path: Option<&Path>) {
    accept_in(&root(), conv, path)
}

/// Put a file (or every file) back as it was before the agent's changes. Returns how many were
/// restored and the ones left alone, still waiting, because someone else has changed them since.
pub fn reject_in(dir: &Path, conv: &str, path: Option<&Path>) -> (usize, Vec<PathBuf>) {
    let mut j = load_from(dir, conv);
    let (mut done, mut left) = (0, vec![]);
    for f in pending(&j) {
        if path.is_some_and(|p| p != f.path) {
            continue;
        }
        let now = snapshot(&f.path).ok().map(|b| b.as_deref().map(hash));
        // putting it back would also undo what was done to it between the agent's changes
        let untouched = f.stretches.len() == 1 && now.as_ref() == Some(f.after());
        let ok = now.as_ref() == Some(f.before())
            || untouched
                && match f.before() {
                    None => std::fs::remove_file(&f.path).is_ok(),
                    Some(h) => std::fs::read(dir.join("blobs").join(h)).ok().is_some_and(|b| {
                        if let Some(p) = f.path.parent() {
                            let _ = std::fs::create_dir_all(p);
                        }
                        std::fs::write(&f.path, b).is_ok()
                    }),
                };
        if ok {
            done += 1;
            settle(&mut j, &f.path);
        } else {
            left.push(f.path);
        }
    }
    save_to(dir, conv, &j);
    (done, left)
}
pub fn reject(conv: &str, path: Option<&Path>) -> (usize, Vec<PathBuf>) {
    reject_in(&root(), conv, path)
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
pub(crate) fn built(dir: &Path) -> bool {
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
pub fn record_tree_in(dir: &Path, conv: &str, turn: i64, said: &str, before: &Tree, after: &Tree) -> Vec<PathBuf> {
    let said = said.to_lowercase();
    let mut lost = vec![];
    let mut changes = vec![];
    for path in before.keys().chain(after.keys().filter(|p| !before.contains_key(*p))) {
        let (b, a) = (before.get(path), after.get(path));
        // a build writes many files: only those the command names are the model's own doing
        if b == a || !names(&said, path) {
            continue;
        }
        // a side that exists must have been kept, or there is nothing to put back
        if b.is_some_and(|s| s.hash.is_none()) || a.is_some_and(|s| s.hash.is_none()) {
            lost.push(path.clone());
            continue;
        }
        let (b, a) = (b.and_then(|s| s.hash.clone()), a.and_then(|s| s.hash.clone()));
        if b != a && !binary(dir, &b) && !binary(dir, &a) {
            changes.push(Change { path: path.clone(), before: b, after: a, pending: true });
        }
    }
    if !changes.is_empty() {
        let _ = std::fs::create_dir_all(dir);
        let mut j = load_from(dir, conv);
        let t = j.entry(turn).or_default();
        t.changes.extend(changes);
        save_to(dir, conv, &j);
    }
    lost
}
pub fn scan(root_folder: &Path) -> Result<Tree, String> {
    scan_in(&root(), root_folder, BOUNDS)
}
pub fn record_tree(conv: &str, turn: i64, said: &str, before: &Tree, after: &Tree) -> Vec<PathBuf> {
    record_tree_in(&root(), conv, turn, said, before, after)
}

/// Whether `said` (a command, lowercased) names this file as a whole word.
fn names(said: &str, path: &Path) -> bool {
    let Some(name) = path.file_name().map(|n| n.to_string_lossy().to_lowercase()) else { return false };
    let part = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
    said.match_indices(&name).any(|(at, _)| {
        let (head, tail) = (&said[..at], &said[at + name.len()..]);
        !head.chars().next_back().is_some_and(part) && !tail.chars().next().is_some_and(part)
    })
}

/// A compiled or packed file, not something written as text.
fn binary(dir: &Path, hash: &Option<String>) -> bool {
    hash.as_ref()
        .and_then(|h| std::fs::read(dir.join("blobs").join(h)).ok())
        .is_some_and(|b| b.iter().take(8000).any(|&x| x == 0))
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
    fn accepting_rejecting_and_leaving_the_users_edits_alone() {
        let d = std::env::temp_dir().join(format!("np-rewind-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let (a, b, journal) = (d.join("a.txt"), d.join("b.txt"), d.join("journal"));
        std::fs::write(&a, "one").unwrap();
        let change = |p: &Path, turn: i64, text: &str| {
            let before = snapshot(p).unwrap();
            std::fs::write(p, text).unwrap();
            record_in(&journal, "c", turn, p, before, snapshot(p).unwrap());
        };
        let waiting = || pending(&load_from(&journal, "c")).into_iter().map(|f| f.path).collect::<Vec<_>>();
        // one file, however many requests changed it, goes back to before the first of them
        change(&a, 1, "two");
        change(&a, 2, "three");
        change(&b, 2, "new");
        assert_eq!(waiting(), [a.clone(), b.clone()]);
        assert_eq!(reject_in(&journal, "c", Some(&a)), (1, vec![]));
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "one");
        assert_eq!(waiting(), [b.clone()]);
        accept_in(&journal, "c", None);
        assert!(waiting().is_empty() && b.exists());
        // what was accepted is not counted or undone again
        change(&b, 3, "newer");
        assert_eq!(reject_in(&journal, "c", None), (1, vec![]));
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "new");
        // edited by the user afterwards, or in between: left alone and still waiting
        change(&a, 4, "agent");
        std::fs::write(&a, "mine now").unwrap();
        assert_eq!(reject_in(&journal, "c", None), (0, vec![a.clone()]));
        change(&a, 5, "agent again");
        assert_eq!(pending(&load_from(&journal, "c"))[0].stretches.len(), 2);
        assert_eq!(reject_in(&journal, "c", None), (0, vec![a.clone()]));
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "agent again");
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
        // what a build leaves behind: not named by the command, or not text
        let (artifact, program) = (work.join("app.map"), work.join("tool.exe"));
        std::fs::write(&artifact, "generated").unwrap();
        std::fs::write(&program, [0u8, 1, 2]).unwrap();
        let said = "edit a.txt; remove sub/b.txt; write new.txt and x.js; build -o tool.exe";
        let after = scan_in(&journal, &work, all).unwrap();
        assert!(record_tree_in(&journal, "c", 1, said, &before, &after).is_empty());
        sweep_in(&journal, std::time::Duration::ZERO);
        assert_eq!(reject_in(&journal, "c", None), (3, vec![]));
        assert_eq!(std::fs::read_to_string(&edited).unwrap(), "one");
        assert_eq!(std::fs::read_to_string(&removed).unwrap(), "keep me");
        assert!(!made.exists() && skipped.exists() && artifact.exists() && program.exists());
        assert!(scan_in(&journal, &work, Bounds { files: 1, bytes: 1 << 20 }).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
