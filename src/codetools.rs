//! The working end of the coding tools: looking through a project, changing files so that small
//! slips in what a model copied do not lose an edit, running programs, and checking what was written.
use regex::Regex;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc, Mutex,
};
use std::time::Duration;

const NO_WINDOW: u32 = 0x0800_0000;

// ------------------------------------------------------------------ looking through a project

/// Folders that hold what was downloaded or built, never what someone wrote.
const NOISE: &[&str] = &[
    ".git", ".hg", ".svn", ".jj", "node_modules", "target", ".venv", "venv", "__pycache__", ".tools", ".gradle",
    ".next", ".cache", ".idea", ".vs", ".pytest_cache", ".mypy_cache",
];

/// `*`, `**`, `?` and `{a,b}` as a pattern over paths written with `/`.
pub fn glob(pattern: &str) -> Result<Regex, String> {
    let pattern = pattern.trim().trim_start_matches("./").replace('\\', "/");
    let mut out = String::from("(?i)^");
    // a bare name or `*.ext` means anywhere in the tree
    if !pattern.contains('/') {
        out.push_str("(?:.*/)?");
    }
    let mut chars = pattern.chars().peekable();
    let mut braces = 0;
    while let Some(c) = chars.next() {
        match c {
            '*' if chars.peek() == Some(&'*') => {
                chars.next();
                if chars.peek() == Some(&'/') {
                    chars.next();
                    out.push_str("(?:.*/)?");
                } else {
                    out.push_str(".*");
                }
            }
            '*' => out.push_str("[^/]*"),
            '?' => out.push_str("[^/]"),
            '{' => {
                braces += 1;
                out.push_str("(?:");
            }
            '}' if braces > 0 => {
                braces -= 1;
                out.push(')');
            }
            ',' if braces > 0 => out.push('|'),
            c => out.push_str(&regex::escape(&c.to_string())),
        }
    }
    out.push('$');
    Regex::new(&out).map_err(|e| format!("bad file pattern: {e}"))
}

/// The simple entries of the project's `.gitignore`. Lines that re-include are left alone.
fn ignored(root: &Path) -> Vec<Regex> {
    let text = std::fs::read_to_string(root.join(".gitignore")).unwrap_or_default();
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with('!'))
        .filter_map(|l| {
            let rooted = l.starts_with('/');
            let l = l.trim_start_matches('/').trim_end_matches('/');
            let mut g = glob(l).ok()?.as_str().to_string();
            if rooted && !l.contains('/') {
                g = g.replacen("(?:.*/)?", "", 1);
            }
            Regex::new(&g).ok()
        })
        .collect()
}

fn relative(root: &Path, p: &Path) -> String {
    p.strip_prefix(root).unwrap_or(p).to_string_lossy().replace('\\', "/")
}

/// Every entry under `base` worth looking at, with its path from `root`.
fn entries(root: &Path, base: &Path, depth: usize) -> impl Iterator<Item = (walkdir::DirEntry, String)> {
    let ignore = ignored(root);
    let top = root.to_path_buf();
    let root = root.to_path_buf();
    walkdir::WalkDir::new(base)
        .max_depth(depth)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(move |e| {
            if e.depth() == 0 {
                return true;
            }
            let name = e.file_name().to_string_lossy();
            let dir = e.file_type().is_dir();
            if dir && (NOISE.iter().any(|n| name.eq_ignore_ascii_case(n)) || crate::rewind::built(e.path())) {
                return false;
            }
            let rel = relative(&top, e.path());
            !ignore.iter().any(|r| r.is_match(&rel))
        })
        .filter_map(Result::ok)
        .filter(|e| e.depth() > 0)
        .map(move |e| {
            let rel = relative(&root, e.path());
            (e, rel)
        })
}

/// An indented tree of a folder, `depth` levels down.
pub fn tree(root: &Path, base: &Path, depth: usize, limit: usize) -> String {
    let mut out = vec![];
    let mut more = 0usize;
    for (e, _) in entries(root, base, depth.clamp(1, 6)) {
        if out.len() >= limit {
            more += 1;
            // counting on through a very large folder would only cost time
            if more >= 500 {
                break;
            }
            continue;
        }
        let pad = "  ".repeat(e.depth() - 1);
        let name = e.file_name().to_string_lossy();
        out.push(if e.file_type().is_dir() {
            format!("{pad}{name}/")
        } else {
            let size = e.metadata().map(|m| m.len()).unwrap_or(0);
            format!("{pad}{name}  ({size} B)")
        });
    }
    if more > 0 {
        out.push(format!("[{more} more entries; list a sub-folder or use find_files]"));
    }
    if out.is_empty() {
        "(empty folder)".into()
    } else {
        out.join("\n")
    }
}

/// The project's files by relative path, for picking one by name. Remembered for a few seconds, since
/// it is asked for on every letter typed.
pub fn files(root: &Path) -> Vec<String> {
    static LAST: std::sync::Mutex<Option<(std::path::PathBuf, std::time::Instant, Vec<String>)>> =
        std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap();
    if let Some((at, when, list)) = last.as_ref() {
        if at == root && when.elapsed().as_secs() < 10 {
            return list.clone();
        }
    }
    let list: Vec<String> = entries(root, root, 24)
        .take(20_000)
        .filter(|(e, _)| e.file_type().is_file())
        .map(|(_, rel)| rel)
        .collect();
    *last = Some((root.to_path_buf(), std::time::Instant::now(), list.clone()));
    list
}

/// Files whose path matches a glob, most recently changed first.
pub fn find(root: &Path, base: &Path, pattern: &str) -> Result<String, String> {
    const LIMIT: usize = 100;
    let re = glob(pattern)?;
    let mut hits: Vec<(std::time::SystemTime, String)> = entries(root, base, 64)
        .take(50_000)
        .filter(|(e, _)| e.file_type().is_file() && re.is_match(&relative(base, e.path())))
        .map(|(e, rel)| {
            let at = e.metadata().ok().and_then(|m| m.modified().ok()).unwrap_or(std::time::UNIX_EPOCH);
            (at, rel)
        })
        .collect();
    hits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let total = hits.len();
    let mut out: Vec<String> = hits.into_iter().take(LIMIT).map(|h| h.1).collect();
    if total > LIMIT {
        out.push(format!("[{LIMIT} of {total} matches; narrow the pattern]"));
    }
    Ok(if out.is_empty() { "No files match.".into() } else { out.join("\n") })
}

pub struct Search {
    pub pattern: String,
    pub include: String,
    pub ignore_case: bool,
    pub literal: bool,
    pub context: usize,
    pub files_only: bool,
}

pub fn search(root: &Path, base: &Path, q: &Search) -> Result<String, String> {
    const LIMIT: usize = 100;
    let mut pattern = if q.literal { regex::escape(&q.pattern) } else { q.pattern.clone() };
    // an expression that does not parse was almost always meant as plain text
    let mut note = "";
    if Regex::new(&pattern).is_err() {
        pattern = regex::escape(&q.pattern);
        note = "[not a valid expression, so it was searched for as plain text]\n";
    }
    let re = regex::RegexBuilder::new(&pattern).case_insensitive(q.ignore_case).build().map_err(|e| e.to_string())?;
    let include = (!q.include.trim().is_empty()).then(|| glob(&q.include)).transpose()?;
    let mut out: Vec<String> = vec![];
    let mut matches = 0;
    let single = base.is_file();
    let files: Vec<(PathBuf, String)> = if single {
        vec![(base.to_path_buf(), relative(root, base))]
    } else {
        entries(root, base, 64)
            .filter(|(e, _)| e.file_type().is_file())
            .take(20_000)
            .map(|(e, rel)| (e.into_path(), rel))
            .collect()
    };
    'files: for (path, rel) in files {
        if include.as_ref().is_some_and(|g| !g.is_match(&rel)) {
            continue;
        }
        if std::fs::metadata(&path).map(|m| m.len() > 2_000_000).unwrap_or(true) {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else { continue };
        if bytes.contains(&0) {
            continue;
        }
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        let mut shown_to = 0;
        for (i, line) in lines.iter().enumerate() {
            if !re.is_match(line) {
                continue;
            }
            matches += 1;
            if q.files_only {
                out.push(rel.clone());
                continue 'files;
            }
            let from = i.saturating_sub(q.context).max(shown_to);
            let to = (i + q.context + 1).min(lines.len());
            for (j, l) in lines.iter().enumerate().take(to).skip(from) {
                let mark = if re.is_match(l) { ':' } else { '-' };
                out.push(format!("{rel}:{}{mark} {}", j + 1, l.trim_end().chars().take(200).collect::<String>()));
            }
            shown_to = to;
            if matches >= LIMIT {
                out.push(format!("[first {LIMIT} matches; narrow the pattern, path or include for more]"));
                break 'files;
            }
        }
    }
    Ok(if out.is_empty() { format!("{note}No matches.") } else { format!("{note}{}", out.join("\n")) })
}

// ------------------------------------------------------------------ reading

/// One page of a file as numbered lines, whole lines only, with directions to the next page.
pub fn page(text: &str, start: usize, end: usize, budget: usize) -> String {
    let total = text.lines().count();
    if start > total {
        return format!("[the file has only {total} lines]");
    }
    let mut out = String::new();
    let mut last = start - 1;
    for (i, line) in text.lines().enumerate().skip(start - 1) {
        if i + 1 > end || (!out.is_empty() && out.len() + line.len() > budget) {
            break;
        }
        let line: String = line.chars().take(2000).collect();
        out.push_str(&format!("{:>4}| {line}\n", i + 1));
        last = i + 1;
    }
    if start > 1 || last < total {
        let more = if last < total { format!(" Continue with start_line {}.", last + 1) } else { String::new() };
        out.push_str(&format!("[lines {start}-{last} of {total}.{more}]"));
    }
    out.trim_end_matches('\n').to_string()
}

// ------------------------------------------------------------------ editing

/// Text copied out of a numbered listing, numbers and all, with the numbers taken off.
fn unnumbered(s: &str) -> Option<String> {
    static NUMBER: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| Regex::new(r"^\s*\d+\| ?").unwrap());
    let mut lines = s.lines().filter(|l| !l.trim().is_empty()).peekable();
    lines.peek()?;
    if !lines.all(|l| NUMBER.is_match(l)) {
        return None;
    }
    let mut out = s.lines().map(|l| NUMBER.replace(l, "").into_owned()).collect::<Vec<_>>().join("\n");
    if s.ends_with('\n') {
        out.push('\n');
    }
    Some(out)
}

fn indent(l: &str) -> &str {
    &l[..l.len() - l.trim_start().len()]
}

/// Byte ranges of whole-line matches of `old`, comparing each line through `same`.
fn line_matches(text: &str, old: &str, same: fn(&str) -> String) -> Vec<(usize, usize, usize)> {
    let want: Vec<String> = old.lines().map(same).collect();
    if want.is_empty() || want.iter().all(|l| l.is_empty()) {
        return vec![];
    }
    let mut at = vec![0];
    let have: Vec<&str> = text.split_inclusive('\n').inspect(|l| at.push(at.last().unwrap() + l.len())).collect();
    let plain: Vec<String> = have.iter().map(|l| same(l.trim_end_matches(['\r', '\n']))).collect();
    let mut found = vec![];
    let mut i = 0;
    while i + want.len() <= have.len() {
        if plain[i..i + want.len()] == want[..] {
            let last = i + want.len() - 1;
            let mut end = at[last + 1];
            // keep the file's line break unless `old` asked to replace it too
            if !old.ends_with('\n') {
                end -= have[last].len() - have[last].trim_end_matches(['\r', '\n']).len();
            }
            found.push((at[i], end, i));
            i += want.len();
        } else {
            i += 1;
        }
    }
    found
}

/// `new`, moved from the indentation `old` was written with to the one the file really has.
fn reindent(new: &str, old: &str, found: &str) -> String {
    let first = |s: &str| s.lines().find(|l| !l.trim().is_empty()).map(indent).unwrap_or("").to_string();
    let (was, is) = (first(old), first(found));
    if was == is {
        return new.to_string();
    }
    let mut out = new
        .lines()
        .map(|l| match l.strip_prefix(&was) {
            _ if l.trim().is_empty() => String::new(),
            Some(rest) => format!("{is}{rest}"),
            None => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n");
    if new.ends_with('\n') {
        out.push('\n');
    }
    out
}

/// The part of the file most like `old`, as numbered lines, so the next try can copy it exactly.
fn closest(text: &str, old: &str) -> Option<String> {
    let want: Vec<&str> = old.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let have: Vec<&str> = text.lines().collect();
    if want.is_empty() || have.is_empty() {
        return None;
    }
    let words = |s: &str| {
        s.split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|w| w.len() > 2)
            .map(str::to_string)
            .collect::<std::collections::HashSet<_>>()
    };
    let wanted: Vec<_> = want.iter().map(|l| words(l)).collect();
    let got: Vec<_> = have.iter().map(|l| words(l)).collect();
    let span = old.lines().count().clamp(1, 40);
    let score = |i: usize| -> f32 {
        let window = i..(i + span).min(have.len());
        want.iter()
            .zip(&wanted)
            .map(|(w, ws)| {
                window
                    .clone()
                    .map(|j| {
                        if have[j].trim() == *w {
                            1.0
                        } else {
                            let shared = ws.intersection(&got[j]).count() as f32;
                            0.8 * shared / ws.union(&got[j]).count().max(1) as f32
                        }
                    })
                    .fold(0.0, f32::max)
            })
            .sum::<f32>()
            / want.len() as f32
    };
    let mut best = (0, 0.0);
    for i in 0..have.len() {
        let s = score(i);
        if s > best.1 {
            best = (i, s);
        }
    }
    (best.1 > 0.25).then(|| page(text, best.0.saturating_sub(1) + 1, best.0 + span + 2, 4000))
}

/// The new text of a file after replacing `old`, keeping the file's line endings.
pub fn apply_edit(text: &str, old: &str, new: &str, all: bool) -> Result<(String, usize), String> {
    let crlf = text.contains("\r\n");
    let fit = |s: &str| if crlf { s.replace("\r\n", "\n").replace('\n', "\r\n") } else { s.replace("\r\n", "\n") };
    let many = |n: usize| {
        format!("'old' text matches {n} places. Include more of the surrounding lines, or set replace_all to true.")
    };
    // what the model sent, then the same with the usual copying slips undone
    let mut tries = vec![(old.to_string(), new.to_string())];
    if let Some(o) = unnumbered(old) {
        tries.push((o, unnumbered(new).unwrap_or_else(|| new.to_string())));
    }
    if !old.contains('\n') && old.contains("\\n") {
        let un = |s: &str| s.replace("\\n", "\n").replace("\\t", "\t").replace("\\\"", "\"");
        tries.push((un(old), un(new)));
    }
    for (old, new) in &tries {
        let put = fit(new);
        let find = if text.contains(old.as_str()) { old.clone() } else { fit(old) };
        let n = text.matches(&find).count();
        if n == 1 || (n > 1 && all) {
            return Ok((if all { text.replace(&find, &put) } else { text.replacen(&find, &put, 1) }, n));
        }
        if n > 1 {
            return Err(many(n));
        }
    }
    // then line by line, forgiving trailing space, then indentation, then spacing inside a line
    let ways: [fn(&str) -> String; 3] = [
        |l| l.trim_end().to_string(),
        |l| l.trim().to_string(),
        |l| l.split_whitespace().collect::<Vec<_>>().join(" "),
    ];
    for (old, new) in &tries {
        for (k, same) in ways.iter().enumerate() {
            let found = line_matches(text, old, *same);
            if found.len() > 1 && !all {
                return Err(many(found.len()));
            }
            if found.is_empty() {
                continue;
            }
            let mut out = text.to_string();
            for &(a, b, _) in found.iter().rev() {
                let put = if k == 0 { new.clone() } else { reindent(new, old, &text[a..b]) };
                out.replace_range(a..b, &fit(&put));
            }
            return Ok((out, found.len()));
        }
    }
    Err(match closest(text, old) {
        Some(near) => format!(
            "'old' text was not found, so nothing was changed. The closest part of the file is below; copy the lines \
             you mean exactly (without the line numbers) and send the edit again.\n{near}"
        ),
        None => "'old' text was not found, so nothing was changed. Read the file again and copy the text exactly.".into(),
    })
}

// ------------------------------------------------------------------ running programs

/// The start and the end of a stream of output, however much of it there is.
#[derive(Default)]
pub struct Capped {
    head: Vec<u8>,
    tail: std::collections::VecDeque<u8>,
    dropped: usize,
}
const KEEP: usize = 6000;
impl Capped {
    pub fn push(&mut self, b: &[u8]) {
        let room = KEEP.saturating_sub(self.head.len()).min(b.len());
        self.head.extend_from_slice(&b[..room]);
        self.tail.extend(&b[room..]);
        while self.tail.len() > KEEP {
            self.tail.pop_front();
            self.dropped += 1;
        }
    }
    pub fn text(&self) -> String {
        let tail: Vec<u8> = self.tail.iter().copied().collect();
        if self.dropped == 0 {
            return String::from_utf8_lossy(&[&self.head[..], &tail[..]].concat()).into_owned();
        }
        format!(
            "{}\n…[{} bytes of output omitted]…\n{}",
            String::from_utf8_lossy(&self.head),
            self.dropped,
            String::from_utf8_lossy(&tail)
        )
    }
}

fn drain(
    mut from: impl tokio::io::AsyncRead + Unpin + Send + 'static,
    into: Arc<Mutex<Capped>>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        use tokio::io::AsyncReadExt;
        let mut buf = [0u8; 8192];
        while let Ok(n) = from.read(&mut buf).await {
            if n == 0 {
                break;
            }
            into.lock().unwrap().push(&buf[..n]);
        }
    })
}

/// Ends a process and everything it started, even if the future waiting on it is dropped.
struct Tree(Option<u32>);
impl Drop for Tree {
    fn drop(&mut self) {
        use std::os::windows::process::CommandExt;
        if let Some(pid) = self.0 {
            let _ = std::process::Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/F", "/T"])
                .creation_flags(NO_WINDOW)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
}

fn powershell(script: &str, cwd: Option<&Path>, flags: u32) -> tokio::process::Command {
    let script = format!("$ProgressPreference='SilentlyContinue'; try {{ [Console]::OutputEncoding=New-Object System.Text.UTF8Encoding $false; $OutputEncoding=[Console]::OutputEncoding }} catch {{}}\n{script}\nif (-not $?) {{ if ($LASTEXITCODE) {{ exit $LASTEXITCODE }} else {{ exit 1 }} }}");
    let mut cmd = tokio::process::Command::new("powershell");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .creation_flags(NO_WINDOW | flags);
    if let Some(c) = cwd {
        cmd.current_dir(c);
    }
    cmd
}

/// Run a PowerShell script to its end, or stop it and everything it started after `secs`.
pub async fn run(script: &str, cwd: Option<&Path>, secs: u64, flags: u32) -> Result<String, String> {
    let mut child = powershell(script, cwd, flags).spawn().map_err(|e| e.to_string())?;
    let mut tree = Tree(child.id());
    let (out, err): (Arc<Mutex<Capped>>, Arc<Mutex<Capped>>) = Default::default();
    let t1 = drain(child.stdout.take().ok_or("no output pipe")?, out.clone());
    let t2 = drain(child.stderr.take().ok_or("no output pipe")?, err.clone());
    let status = tokio::time::timeout(Duration::from_secs(secs), child.wait()).await;
    let timed_out = status.is_err();
    if !timed_out {
        tree.0 = None;
    }
    drop(tree);
    // something left running in the background can hold the pipes open: do not wait for it
    let _ = tokio::time::timeout(Duration::from_secs(2), async {
        let _ = t1.await;
        let _ = t2.await;
    })
    .await;
    let mut t = out.lock().unwrap().text();
    let e = err.lock().unwrap().text();
    if !e.trim().is_empty() {
        t.push_str(&format!("\n[stderr]\n{e}"));
    }
    if timed_out {
        return Err(format!(
            "timed out after {secs}s and was stopped. Pass a larger timeout_seconds, or background: true for a server \
             or watcher.\n{t}"
        ));
    }
    let status = status.map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
    if status.success() {
        Ok(if t.trim().is_empty() { "(no output)".into() } else { t })
    } else {
        Err(format!("exit {}\n{t}", status.code().unwrap_or(-1)))
    }
}

struct Background {
    id: u32,
    conv: String,
    command: String,
    out: Arc<Mutex<Capped>>,
    child: tokio::process::Child,
    tree: Tree,
}

static RUNNING: Mutex<Vec<Background>> = Mutex::new(Vec::new());
static NEXT: AtomicU32 = AtomicU32::new(1);
const MOST_BACKGROUND: usize = 6;

/// Start a program that keeps going: a server, a watcher, a long build. It ends with the app at the
/// latest, which holds every process it starts.
pub async fn start(conv: &str, command: &str, cwd: &Path) -> Result<String, String> {
    {
        let mut all = RUNNING.lock().unwrap();
        all.retain_mut(|b| !matches!(b.child.try_wait(), Ok(Some(_))) || b.conv == conv);
        if all.iter_mut().filter_map(|b| b.child.try_wait().ok()).filter(Option::is_none).count() >= MOST_BACKGROUND {
            return Err("too many programs are already running; stop one with process_stop".into());
        }
    }
    let mut child = powershell(command, Some(cwd), 0).spawn().map_err(|e| e.to_string())?;
    let tree = Tree(child.id());
    let out: Arc<Mutex<Capped>> = Default::default();
    drain(child.stdout.take().ok_or("no output pipe")?, out.clone());
    drain(child.stderr.take().ok_or("no output pipe")?, out.clone());
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    RUNNING.lock().unwrap().push(Background { id, conv: conv.into(), command: command.into(), out, child, tree });
    // long enough to see a program that fails straight away
    tokio::time::sleep(Duration::from_secs(3)).await;
    Ok(format!("Started as process {id}.\n{}", report(conv, id)?))
}

fn report(conv: &str, id: u32) -> Result<String, String> {
    let mut all = RUNNING.lock().unwrap();
    let b = all
        .iter_mut()
        .find(|b| b.id == id && b.conv == conv)
        .ok_or_else(|| format!("there is no process {id} in this chat"))?;
    let state = match b.child.try_wait() {
        Ok(None) => "still running".to_string(),
        Ok(Some(s)) => {
            b.tree.0 = None;
            format!("ended with exit {}", s.code().unwrap_or(-1))
        }
        Err(e) => e.to_string(),
    };
    let text = b.out.lock().unwrap().text();
    let text = if text.trim().is_empty() { "(no output yet)" } else { text.trim_end() };
    Ok(format!("[process {id} `{}`: {state}]\n{text}", b.command))
}

pub async fn output(conv: &str, id: u32, wait: u64) -> Result<String, String> {
    tokio::time::sleep(Duration::from_secs(wait.min(60))).await;
    report(conv, id)
}

pub fn stop(conv: &str, id: u32) -> Result<String, String> {
    let last = report(conv, id)?;
    RUNNING.lock().unwrap().retain(|b| !(b.id == id && b.conv == conv));
    Ok(format!("Stopped.\n{last}"))
}

// ------------------------------------------------------------------ checking what was written

async fn quiet(program: &str, args: &[&str], cwd: &Path) -> Option<(bool, String)> {
    let mut c = tokio::process::Command::new(program);
    c.args(args).current_dir(cwd).stdin(Stdio::null()).kill_on_drop(true).creation_flags(NO_WINDOW);
    let out = tokio::time::timeout(Duration::from_secs(25), c.output()).await.ok()?.ok()?;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stderr), String::from_utf8_lossy(&out.stdout));
    Some((out.status.success(), text))
}

/// Read a file that was just written for mistakes that stop it being read at all. Nothing is run.
/// `None` if it is fine or there is no way to tell here.
pub async fn syntax(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_string_lossy().to_lowercase();
    let dir = path.parent()?;
    let shown = path.to_string_lossy().trim_start_matches(r"\\?\").to_string();
    let file = shown.as_str();
    let (ok, text) = match ext.as_str() {
        "json" => {
            let name = path.file_name()?.to_string_lossy().to_lowercase();
            let body = std::fs::read_to_string(path).ok()?;
            // settings files of several tools allow comments
            if name.starts_with("tsconfig") || name.starts_with("jsconfig") || body.contains("//") {
                return None;
            }
            match serde_json::from_str::<serde_json::Value>(body.trim_start_matches('\u{feff}')) {
                Ok(_) => return None,
                Err(e) => (false, e.to_string()),
            }
        }
        // -I keeps the project's own files from being imported in place of the library's
        "py" => {
            let check = "import ast,sys; ast.parse(open(sys.argv[1],encoding='utf-8-sig').read(), sys.argv[1])";
            quiet("python", &["-I", "-c", check, file], dir).await?
        }
        "js" | "mjs" | "cjs" => {
            let (ok, text) = quiet("node", &["--check", file], dir).await?;
            // which kind of module a file is comes from settings `--check` does not always see
            if text.contains("outside a module") || text.contains("Unexpected token 'export'") {
                return None;
            }
            (ok, text)
        }
        "rs" => quiet("rustfmt", &["--edition", "2021", "--emit", "stdout", "--quiet", file], dir).await?,
        "ps1" => {
            let script = format!(
                "$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile('{}',[ref]$null,[ref]$e); \
                 $e | ForEach-Object {{ \"line $($_.Extent.StartLineNumber): $($_.Message)\" }}; if($e){{exit 1}}",
                file.replace('\'', "''")
            );
            quiet("powershell", &["-NoProfile", "-NonInteractive", "-Command", &script], dir).await?
        }
        _ => return None,
    };
    // the Microsoft Store stub that stands in for a missing Python is not a verdict
    if ok || text.contains("Python was not found") || text.contains("is not installed for the toolchain") {
        return None;
    }
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let from = lines.len().saturating_sub(14);
    Some(lines[from..].join("\n"))
}

/// The commands that check a project compiles, from what is in its folder.
pub fn checks(dir: &Path) -> Vec<String> {
    let has = |f: &str| dir.join(f).is_file();
    let with_ext = |ext: &[&str]| {
        std::fs::read_dir(dir).ok().is_some_and(|d| {
            d.flatten().any(|e| e.path().extension().is_some_and(|x| ext.iter().any(|w| x.eq_ignore_ascii_case(w))))
        })
    };
    let mut out = vec![];
    if has("Cargo.toml") {
        out.push("cargo check --message-format=short".into());
    }
    if has("package.json") {
        let pkg: serde_json::Value = std::fs::read(dir.join("package.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let script = |n: &str| pkg["scripts"][n].is_string();
        if script("typecheck") {
            out.push("npm run typecheck".into());
        } else if has("tsconfig.json") {
            out.push("npx --no-install tsc --noEmit".into());
        }
        if script("lint") {
            out.push("npm run lint".into());
        }
        if out.is_empty() && script("build") {
            out.push("npm run build".into());
        }
    }
    if has("go.mod") {
        out.push("go vet ./...".into());
    }
    if with_ext(&["sln", "slnx", "csproj", "fsproj"]) {
        out.push("dotnet build --nologo -v q".into());
    }
    if has("pyproject.toml") || has("requirements.txt") || has("setup.py") || with_ext(&["py"]) {
        out.push("python -m compileall -q -x \"[\\\\/](\\.venv|venv|node_modules|\\.git)[\\\\/]\" .".into());
    }
    if has("pom.xml") {
        out.push("mvn -q -DskipTests compile".into());
    }
    if has("gradlew.bat") {
        out.push(".\\gradlew.bat build -x test --quiet".into());
    }
    out
}

/// Run every check that fits the folder, and say which passed.
pub async fn check(dir: &Path) -> Result<String, String> {
    let commands = checks(dir);
    if commands.is_empty() {
        return Err("no known kind of project here; build or test it with run_command instead".into());
    }
    let (mut out, mut failed) = (String::new(), false);
    for c in commands {
        match run(&c, Some(dir), 600, 0).await {
            Ok(t) => out.push_str(&format!("$ {c}\npassed\n{t}\n")),
            Err(t) => {
                failed = true;
                out.push_str(&format!("$ {c}\nFAILED\n{t}\n"));
            }
        }
    }
    if failed {
        Err(out)
    } else {
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edits_survive_the_usual_copying_slips() {
        let file = "fn a() {\n    if x {\n        go();\n    }\n}\n";
        let edit = |old: &str, new: &str| apply_edit(file, old, new, false).map(|r| r.0);
        // indentation lost: the file's own is kept
        assert_eq!(
            edit("if x {\n    go();\n}", "if y {\n    stop();\n}").unwrap(),
            "fn a() {\n    if y {\n        stop();\n    }\n}\n"
        );
        // line numbers copied along from a listing
        assert!(edit("   3|         go();", "   3|         run();").unwrap().contains("        run();\n"));
        // spacing inside a line
        assert!(edit("if  x  {", "if z {").unwrap().contains("    if z {\n"));
        let miss = edit("if x {\n    walk();\n}", "").unwrap_err();
        assert!(miss.contains("closest part") && miss.contains("go();"), "{miss}");
        assert!(apply_edit("a\na\n", "a", "b", false).unwrap_err().contains("2 places"));
        assert_eq!(apply_edit("a\r\nb\r\n", "a\nb", "c\nd", false).unwrap().0, "c\r\nd\r\n");
    }

    #[test]
    fn globs_and_pages() {
        assert!(glob("*.rs").unwrap().is_match("src/app/turn.rs"));
        assert!(glob("src/**/*.{rs,toml}").unwrap().is_match("src/a.rs"));
        assert!(!glob("src/*.rs").unwrap().is_match("src/app/turn.rs"));
        assert_eq!(page("a\nb\nc\n", 2, 2, 100), "   2| b\n[lines 2-2 of 3. Continue with start_line 3.]");
        assert_eq!(page("a\n", 1, usize::MAX, 100), "   1| a");
    }

    #[test]
    fn a_search_skips_what_is_built_and_takes_plain_text() {
        let dir = std::env::temp_dir().join(format!("np-search-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("target")).unwrap();
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("target/x.rs"), "call(").unwrap();
        std::fs::write(dir.join("src/m.rs"), "fn a() {\n    call(1);\n}\n").unwrap();
        let q = Search {
            pattern: "call(".into(),
            include: "*.rs".into(),
            ignore_case: false,
            literal: false,
            context: 1,
            files_only: false,
        };
        let out = search(&dir, &dir, &q).unwrap();
        assert!(out.contains("src/m.rs:2:     call(1);") && out.contains("src/m.rs:1- fn a() {"), "{out}");
        assert!(!out.contains("target"), "{out}");
        assert_eq!(find(&dir, &dir, "**/*.rs").unwrap(), "src/m.rs");
        let _ = std::fs::remove_dir_all(dir);
    }
}
