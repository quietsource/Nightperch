//! Git, for models and for the workspace's history view. `git` is run directly (never through a
//! shell), so nothing in a branch name or message is ever read as a command.
use crate::store::Perms;
use crate::tools::{Class, ToolDef};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;

/// Is the workspace on screen a repository? Decides which git tools a model is offered.
static REPO: AtomicBool = AtomicBool::new(false);
pub fn set_repo(on: bool) {
    REPO.store(on, Ordering::Relaxed);
}

pub fn available() -> bool {
    static HAS: LazyLock<bool> =
        LazyLock::new(|| command().arg("--version").output().is_ok_and(|o| o.status.success()));
    *HAS
}

fn command() -> std::process::Command {
    #[allow(unused_mut)]
    let mut c = std::process::Command::new("git");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x08000000);
    }
    // never stop to ask for a password or open an editor: there is nobody at that prompt
    c.env("GIT_TERMINAL_PROMPT", "0")
        .env("GCM_INTERACTIVE", "never")
        .env("GIT_EDITOR", "true")
        .env("GIT_SEQUENCE_EDITOR", "true")
        .env("GIT_PAGER", "cat")
        .args([
            "--no-pager",
            "-c",
            "color.ui=never",
            "-c",
            "core.quotepath=false",
            "-c",
            "core.fsmonitor=false",
            "--literal-pathspecs",
        ]);
    c
}

/// Settings in the repository's own config that make git start a program. Cloning never writes
/// these, but a folder unpacked from somewhere else can carry them.
fn unsafe_setting(dir: &Path) -> Option<String> {
    let mut c = command();
    let out = c.arg("-C").arg(dir).args(["config", "--local", "--includes", "--list"]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).lines().find_map(|l| {
        let (key, value) = l.split_once('=').unwrap_or((l, ""));
        let k = key.to_lowercase();
        let runs = (k.starts_with("filter.")
            && [".clean", ".smudge", ".process"].iter().any(|e| k.ends_with(e))
            && !value.starts_with("git-lfs "))
            || (k.starts_with("diff.")
                && (k.ends_with(".textconv") || k.ends_with(".command") || k == "diff.external"))
            || (k.starts_with("gpg.") && k.ends_with("program"))
            || (k.starts_with("credential.") && k.ends_with("helper"))
            || ["core.sshcommand", "core.hookspath", "core.editor", "core.pager", "sequence.editor"]
                .contains(&k.as_str());
        runs.then(|| key.to_string())
    })
}

fn blocked(key: &str) -> String {
    format!("This repository's own config sets {key}, which runs a program. Nightperch leaves it alone unless the workspace allows running commands.")
}

/// Run git in `dir`. Hooks are programs in the repository, so they only run when `hooks` says the
/// model may run programs.
fn git(dir: &Path, args: &[&str], secs: u64, hooks: bool) -> Result<String, String> {
    use std::io::Read;
    use std::process::Stdio;
    if !hooks {
        if let Some(key) = unsafe_setting(dir) {
            return Err(blocked(&key));
        }
    }
    let mut c = command();
    if !hooks {
        c.args(["-c", if cfg!(windows) { "core.hooksPath=NUL" } else { "core.hooksPath=/dev/null" }]);
    }
    let mut child = c
        .arg("-C")
        .arg(dir)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("git could not be started: {e}"))?;
    // both pipes are drained as they fill, so a large diff cannot stall it
    let drain = |mut p: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut kept = vec![];
            let mut buf = [0u8; 16384];
            while let Ok(n) = p.read(&mut buf) {
                if n == 0 {
                    break;
                }
                if kept.len() < 2_000_000 {
                    kept.extend_from_slice(&buf[..n]);
                }
            }
            kept
        })
    };
    let out = drain(Box::new(child.stdout.take().ok_or("no output")?));
    let err = drain(Box::new(child.stderr.take().ok_or("no output")?));
    let start = std::time::Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().map_err(|e| e.to_string())? {
            break s;
        }
        if start.elapsed().as_secs() >= secs {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("git did not finish within {secs}s and was stopped"));
        }
        std::thread::sleep(std::time::Duration::from_millis(8));
    };
    let out = String::from_utf8_lossy(&out.join().unwrap_or_default()).into_owned();
    let err = String::from_utf8_lossy(&err.join().unwrap_or_default()).into_owned();
    if status.success() {
        // what git says about a push or a merge arrives on stderr
        Ok(match (out.trim().is_empty(), err.trim().is_empty()) {
            (false, true) => out,
            (true, false) => err,
            (false, false) => format!("{out}\n{err}"),
            _ => String::new(),
        })
    } else {
        Err(format!("{}{}", out, err).trim().to_string())
    }
}

// ---------------------------------------------------------------- cloning, with a sign-in

/// Git arguments that answer for `url`'s host, and only that host, from the environment. Every
/// other credential helper is switched off, so nothing gets saved.
fn sign_in(url: &str) -> Result<Vec<String>, String> {
    let host = url
        .strip_prefix("https://")
        .and_then(|r| r.split('/').next())
        .filter(|h| !h.is_empty() && h.chars().all(|c| c.is_ascii_alphanumeric() || ".-:".contains(c)))
        .ok_or("a sign-in can only be used with an https:// address")?;
    Ok(vec!["-c".into(), "credential.helper=".into(), "-c".into(), format!("credential.https://{host}.helper=!f() {{ test \"$1\" = get && printf 'username=%s\\npassword=%s\\n' \"$NP_GIT_USER\" \"$NP_GIT_TOKEN\"; }}; f")])
}

fn signed(user: &str, token: &str) -> std::process::Command {
    let mut c = command();
    // tracing would write the sign-in to a log
    for k in [
        "GIT_TRACE",
        "GIT_TRACE_CURL",
        "GIT_CURL_VERBOSE",
        "GIT_TRACE_PACKET",
        "GIT_TRACE_SETUP",
        "GIT_TRACE2",
        "GIT_TRACE2_EVENT",
        "GIT_TRACE2_PERF",
    ] {
        c.env_remove(k);
    }
    c.env("NP_GIT_USER", if user.is_empty() { "x-access-token" } else { user }).env("NP_GIT_TOKEN", token);
    c
}

/// Clone `url` into the new folder `dest`. The sign-in lives in this one process's environment.
pub fn clone_into(url: &str, dest: &Path, auth: Option<(&str, &str)>) -> Result<(), String> {
    let url = safe_url(url.to_string())?;
    if dest.is_dir() && std::fs::read_dir(dest).map_err(|e| e.to_string())?.next().is_some() {
        return Err(format!(
            "{} already exists and is not empty. Pick another place, or add it as a folder.",
            dest.display()
        ));
    }
    if let Some(p) = dest.parent() {
        std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let mut c = match auth {
        Some((u, t)) => {
            let mut c = signed(u, t);
            c.args(sign_in(&url)?);
            c
        }
        None => command(),
    };
    let out = c
        .args(["clone", "--", &url])
        .arg(dest)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("git could not be started: {e}"))?;
    if out.status.success() {
        return Ok(());
    }
    let mut said = String::from_utf8_lossy(&out.stderr).trim().to_string();
    if let Some((_, t)) = auth.filter(|(_, t)| !t.is_empty()) {
        said = said.replace(t, "***");
    }
    if said.contains("Authentication failed") || said.contains("could not read Username") || said.contains("not found")
    {
        said.push_str("\nFor a private repository, enter an access token that can read it.");
    }
    Err(said)
}

// ---------------------------------------------------------------- what the app shows

#[derive(Clone, Debug, Default)]
pub struct Info {
    pub branch: String,
    pub upstream: String,
    pub ahead: u32,
    pub behind: u32,
    /// (two-letter status, path), as `git status` reports them
    pub changed: Vec<(String, String)>,
    /// why the repository is not being read
    pub blocked: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Commit {
    pub hash: String,
    pub short: String,
    pub author: String,
    pub when: String,
    pub refs: String,
    pub subject: String,
}

/// The repository `dir` is in, if it is in one.
pub fn info(dir: &Path) -> Option<Info> {
    if !available() {
        return None;
    }
    if let Some(key) = unsafe_setting(dir) {
        return Some(Info { blocked: Some(blocked(&key)), ..Default::default() });
    }
    let out = git(dir, &["status", "--porcelain=v2", "--branch", "--untracked-files=normal"], 20, false).ok()?;
    Some(parse_status(&out))
}

fn parse_status(out: &str) -> Info {
    let mut i = Info::default();
    for line in out.lines() {
        if let Some(b) = line.strip_prefix("# branch.head ") {
            i.branch = b.to_string();
        } else if let Some(u) = line.strip_prefix("# branch.upstream ") {
            i.upstream = u.to_string();
        } else if let Some(ab) = line.strip_prefix("# branch.ab ") {
            let mut p = ab.split(' ');
            i.ahead = p.next().and_then(|x| x.trim_start_matches('+').parse().ok()).unwrap_or(0);
            i.behind = p.next().and_then(|x| x.trim_start_matches('-').parse().ok()).unwrap_or(0);
        } else if let Some(p) = line.strip_prefix("? ") {
            i.changed.push(("??".into(), p.to_string()));
        } else if line.starts_with("1 ") || line.starts_with("2 ") || line.starts_with("u ") {
            // the number of fields before the path depends on the kind of entry
            let skip = match &line[..1] {
                "1" => 8,
                "2" => 9,
                _ => 10,
            };
            let mut parts = line.splitn(skip + 1, ' ');
            let xy = parts.nth(1).unwrap_or("").replace('.', " ");
            let path = parts.last().unwrap_or("").split('\t').next().unwrap_or("").to_string();
            i.changed.push((xy, path));
        }
    }
    i
}

/// Newest first. A repository with no commits yet has no history, not an error.
pub fn log(dir: &Path, limit: usize) -> Vec<Commit> {
    let n = format!("-{limit}");
    let Ok(out) =
        git(dir, &["log", &n, "--date=relative", "--pretty=format:%H%x1f%h%x1f%an%x1f%ad%x1f%D%x1f%s"], 30, false)
    else {
        return vec![];
    };
    out.lines()
        .filter_map(|l| {
            let mut p = l.splitn(6, '\u{1f}');
            Some(Commit {
                hash: p.next()?.into(),
                short: p.next()?.into(),
                author: p.next()?.into(),
                when: p.next()?.into(),
                refs: p.next()?.into(),
                subject: p.next().unwrap_or("").into(),
            })
        })
        .collect()
}

/// One commit's message, files and changes.
pub fn commit_diff(dir: &Path, hash: &str) -> String {
    git(dir, &["show", "--no-ext-diff", "--no-textconv", "--stat", "--patch", "--format=%B", hash, "--"], 30, false)
        .unwrap_or_else(|e| e)
}

/// What has changed in one file since the last commit.
pub fn file_diff(dir: &Path, path: &str, untracked: bool) -> String {
    let top = git(dir, &["rev-parse", "--show-toplevel"], 10, false)
        .map(|t| PathBuf::from(t.trim()))
        .unwrap_or_else(|_| dir.to_path_buf());
    if untracked {
        return match std::fs::read(top.join(path)) {
            Ok(b) if b.contains(&0) => "A new binary file.".into(),
            Ok(b) => String::from_utf8_lossy(&b[..b.len().min(60_000)]).lines().map(|l| format!("+{l}\n")).collect(),
            Err(_) => "A new folder, or a file that cannot be read.".into(),
        };
    }
    git(&top, &["diff", "--no-ext-diff", "--no-textconv", "HEAD", "--", path], 30, false).unwrap_or_else(|e| e)
}

// ---------------------------------------------------------------- the tools

/// (name, description, arguments, changes something, needs: 0 read, 1 write, 2 shell)
const TOOLS: [(&str, &str, &str, bool, u8); 24] = [
    ("git_status", "Current branch, ahead/behind and changed files.", "{}", false, 0),
    (
        "git_diff",
        "Changes. staged shows what is added; from/to compare commits or branches.",
        r#"{"path":"optional","staged":false,"from":"optional","to":"optional"}"#,
        false,
        0,
    ),
    (
        "git_log",
        "Commit history.",
        r#"{"limit":20,"path":"optional","author":"optional","search":"text in messages","ref":"optional"}"#,
        false,
        0,
    ),
    ("git_show", "One commit: message, files and changes.", r#"{"commit":"abc123","path":"optional"}"#, false, 0),
    (
        "git_blame",
        "Who last changed each line of a file.",
        r#"{"path":"src/main.rs","start_line":1,"end_line":60}"#,
        false,
        0,
    ),
    (
        "git_branch",
        "List, create, switch, rename or delete branches.",
        r#"{"action":"list|create|switch|rename|delete","name":"...","from":"optional start point","new_name":"for rename","force":false}"#,
        true,
        1,
    ),
    ("git_add", "Stage files for the next commit.", r#"{"paths":["src/a.rs"]}  or  {"all":true}"#, true, 1),
    ("git_unstage", "Take files out of the next commit, keeping their changes.", r#"{"paths":["src/a.rs"]}"#, true, 1),
    ("git_commit", "Commit what is staged.", r#"{"message":"...","all":false,"amend":false}"#, true, 1),
    (
        "git_restore",
        "Throw away changes to files (or take them from another commit).",
        r#"{"paths":["src/a.rs"],"from":"optional"}"#,
        true,
        1,
    ),
    (
        "git_reset",
        "Move the current branch to a commit. hard also throws away changes.",
        r#"{"to":"HEAD~1","mode":"soft|mixed|hard"}"#,
        true,
        1,
    ),
    ("git_merge", "Merge a branch into the current one.", r#"{"branch":"feature","abort":false}"#, true, 1),
    (
        "git_rebase",
        "Replay the current branch onto another.",
        r#"{"onto":"main","continue":false,"abort":false}"#,
        true,
        1,
    ),
    ("git_revert", "Make a new commit that undoes one.", r#"{"commit":"abc123","abort":false}"#, true, 1),
    ("git_cherry_pick", "Apply one commit onto the current branch.", r#"{"commit":"abc123","abort":false}"#, true, 1),
    (
        "git_stash",
        "Set changes aside and bring them back.",
        r#"{"action":"push|pop|apply|list|show|drop","message":"optional","index":0}"#,
        true,
        1,
    ),
    (
        "git_tag",
        "List, create or delete tags.",
        r#"{"action":"list|create|delete","name":"v1.0","message":"optional","commit":"optional"}"#,
        true,
        1,
    ),
    (
        "git_remote",
        "List or change remotes.",
        r#"{"action":"list|add|set_url|remove","name":"origin","url":"..."}"#,
        true,
        2,
    ),
    ("git_fetch", "Download from a remote without changing files.", r#"{"remote":"optional","prune":false}"#, true, 2),
    (
        "git_pull",
        "Fetch and merge (or rebase).",
        r#"{"remote":"optional","branch":"optional","rebase":false}"#,
        true,
        2,
    ),
    (
        "git_push",
        "Upload commits to a remote.",
        r#"{"remote":"origin","branch":"optional","set_upstream":false,"force":false,"tags":false}"#,
        true,
        2,
    ),
    ("git_conflicts", "Files still in conflict, with the conflicting parts.", "{}", false, 0),
    ("git_init", "Make the workspace a git repository.", r#"{"branch":"main"}"#, true, 1),
    (
        "git_clone",
        "Clone a repository into a new folder in the workspace.",
        r#"{"url":"https://...","folder":"optional"}"#,
        true,
        2,
    ),
];

pub fn defs(perms: &Perms) -> Vec<ToolDef> {
    if !available() {
        return vec![];
    }
    let repo = REPO.load(Ordering::Relaxed);
    TOOLS
        .iter()
        .filter(|t| repo || matches!(t.0, "git_init" | "git_clone"))
        .filter(|t| match t.4 {
            0 => perms.read,
            1 => perms.write,
            _ => perms.shell,
        })
        .map(|t| ToolDef {
            name: t.0.into(),
            desc: t.1.into(),
            args: t.2.into(),
            class: if !t.3 {
                Class::Read
            } else if t.4 == 2 {
                Class::Shell
            } else {
                Class::Write
            },
            mutating: t.3,
        })
        .collect()
}

/// Tools that can rewrite files in the folder, so Rewind looks before and after.
pub fn touches_files(name: &str) -> bool {
    matches!(
        name,
        "git_branch"
            | "git_restore"
            | "git_reset"
            | "git_merge"
            | "git_rebase"
            | "git_revert"
            | "git_cherry_pick"
            | "git_stash"
            | "git_pull"
    )
}

/// A branch, tag, remote or commit given by the model: it must not be able to pose as an option.
fn name(v: &Value, key: &str) -> Result<Option<String>, String> {
    let s = v[key].as_str().unwrap_or("").trim();
    if s.is_empty() {
        return Ok(None);
    }
    if s.starts_with('-') || s.contains(['\n', '\r', '\0']) {
        return Err(format!("'{key}' is not a valid name: {s}"));
    }
    Ok(Some(s.to_string()))
}
/// A remote by the name it was set up under: an address given here could send the repository anywhere.
fn remote(v: &Value) -> Result<Option<String>, String> {
    let r = name(v, "remote")?;
    if r.as_deref().is_some_and(|r| r.contains([':', '/', '\\'])) {
        return Err("'remote' is the name of a configured remote; add one with git_remote".into());
    }
    Ok(r)
}
fn need(v: &Value, key: &str) -> Result<String, String> {
    name(v, key)?.ok_or_else(|| format!("'{key}' is required"))
}

fn paths(a: &Value) -> Vec<String> {
    let v = if a["paths"].is_null() { &a["path"] } else { &a["paths"] };
    match v {
        Value::Array(x) => x.iter().filter_map(|p| p.as_str().map(str::to_string)).collect(),
        Value::String(s) if !s.trim().is_empty() => vec![s.clone()],
        _ => vec![],
    }
}

fn clip(s: String) -> String {
    const MAX: usize = 24_000;
    if s.chars().count() <= MAX {
        return if s.trim().is_empty() { "(nothing)".into() } else { s };
    }
    format!("{}\n… (cut off; ask about one path or fewer commits)", s.chars().take(MAX).collect::<String>())
}

/// Run one git tool in the workspace folder. Blocking.
pub fn run(tool: &str, a: &Value, root: &Path, perms: &Perms) -> Result<String, String> {
    let hooks = perms.shell;
    let flag = |k: &str| a[k].as_bool().unwrap_or(false) || a[k].as_str() == Some("true");
    let action = a["action"].as_str().unwrap_or("list").to_string();
    // paths are kept inside the workspace
    let files = || -> Result<Vec<String>, String> {
        let list = paths(a);
        for p in &list {
            if p != "." {
                crate::tools::resolve(root, p)?;
            }
        }
        Ok(list)
    };
    let go = |args: Vec<String>, secs: u64| -> Result<String, String> {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        git(root, &args, secs, hooks).map(clip)
    };
    let v = |x: &[&str]| -> Vec<String> { x.iter().map(|s| s.to_string()).collect() };
    let with = |mut base: Vec<String>, files: Vec<String>| {
        if !files.is_empty() {
            base.push("--".into());
            base.extend(files);
        }
        base
    };
    // changing actions of the listing tools need the same permission as their siblings
    let may_change = || {
        if perms.write {
            Ok(())
        } else {
            Err("changing the repository is not allowed in this conversation".to_string())
        }
    };

    match tool {
        "git_status" => go(v(&["status", "--short", "--branch"]), 30),
        "git_diff" => {
            let mut args = v(&["diff", "--no-ext-diff", "--no-textconv", "--stat", "--patch"]);
            if flag("staged") {
                args.push("--cached".into());
            }
            args.extend(name(a, "from")?);
            args.extend(name(a, "to")?);
            go(with(args, files()?), 40)
        }
        "git_log" => {
            let n = a["limit"]
                .as_u64()
                .or_else(|| a["limit"].as_str().and_then(|s| s.parse().ok()))
                .unwrap_or(20)
                .clamp(1, 200);
            let mut args = vec![
                "log".to_string(),
                format!("-{n}"),
                "--date=short".into(),
                "--pretty=format:%h %ad %an%d%n    %s".into(),
            ];
            if let Some(x) = name(a, "author")? {
                args.push(format!("--author={x}"));
            }
            if let Some(x) = a["search"].as_str().filter(|s| !s.is_empty()) {
                args.push(format!("--grep={x}"));
                args.push("-i".into());
            }
            args.extend(name(a, "ref")?);
            go(with(args, files()?), 40)
        }
        "git_show" => go(
            with(
                vec![
                    "show".into(),
                    "--no-ext-diff".into(),
                    "--no-textconv".into(),
                    "--stat".into(),
                    "--patch".into(),
                    need(a, "commit")?,
                    "--".into(),
                ],
                vec![],
            )
            .into_iter()
            .chain(files()?)
            .collect(),
            40,
        ),
        "git_blame" => {
            let f = files()?.into_iter().next().ok_or("'path' is required")?;
            let mut args = v(&["blame", "--date=short"]);
            let start = a["start_line"].as_u64().unwrap_or(1).max(1);
            let end = a["end_line"].as_u64().unwrap_or(start + 199).max(start);
            args.push(format!("-L{start},{end}"));
            go(with(args, vec![f]), 40)
        }
        "git_conflicts" => {
            let files = git(root, &["diff", "--name-only", "--diff-filter=U"], 30, false)?;
            if files.trim().is_empty() {
                return Ok("Nothing is in conflict.".into());
            }
            Ok(clip(format!(
                "In conflict:\n{files}\n{}",
                git(root, &["diff", "--no-ext-diff", "--no-textconv"], 30, false)?
            )))
        }
        "git_branch" => match action.as_str() {
            "list" => go(v(&["branch", "--all", "--verbose", "--no-abbrev-commit"]), 30),
            "create" => {
                may_change()?;
                let mut args = vec!["switch".into(), "-c".into(), need(a, "name")?];
                args.extend(name(a, "from")?);
                go(args, 60)
            }
            "switch" => {
                may_change()?;
                go(vec!["switch".into(), need(a, "name")?], 60)
            }
            "rename" => {
                may_change()?;
                go(vec!["branch".into(), "-m".into(), need(a, "name")?, need(a, "new_name")?], 30)
            }
            "delete" => {
                may_change()?;
                go(vec!["branch".into(), if flag("force") { "-D".into() } else { "-d".into() }, need(a, "name")?], 30)
            }
            other => Err(format!("unknown branch action '{other}'")),
        },
        "git_add" => {
            if flag("all") {
                return go(v(&["add", "--all", "--verbose"]), 120);
            }
            let f = files()?;
            if f.is_empty() {
                return Err("say which 'paths' to stage, or set all".into());
            }
            go(with(v(&["add", "--verbose"]), f), 120)
        }
        "git_unstage" => {
            let f = files()?;
            go(with(v(&["reset", "--quiet"]), f), 60)
        }
        "git_commit" => {
            let message = a["message"].as_str().unwrap_or("").trim().to_string();
            let mut args = v(&["commit"]);
            if flag("all") {
                args.push("--all".into());
            }
            if flag("amend") {
                args.push("--amend".into());
                if message.is_empty() {
                    args.push("--no-edit".into());
                }
            } else if message.is_empty() {
                return Err("'message' is required".into());
            }
            if !message.is_empty() {
                args.push("-m".into());
                args.push(message);
            }
            go(args, 120)
        }
        "git_restore" => {
            let f = files()?;
            if f.is_empty() {
                return Err("say which 'paths' to restore".into());
            }
            let mut args = v(&["restore"]);
            if let Some(from) = name(a, "from")? {
                args.push(format!("--source={from}"));
            }
            go(with(args, f), 60).map(|o| if o == "(nothing)" { "Restored.".into() } else { o })
        }
        "git_reset" => {
            let mode = match a["mode"].as_str().unwrap_or("mixed") {
                "soft" => "--soft",
                "hard" => "--hard",
                "mixed" => "--mixed",
                m => return Err(format!("unknown reset mode '{m}'")),
            };
            go(vec!["reset".into(), mode.into(), need(a, "to")?], 60)
        }
        "git_merge" => {
            if flag("abort") {
                go(v(&["merge", "--abort"]), 60)
            } else {
                go(vec!["merge".into(), "--no-edit".into(), need(a, "branch")?], 120)
            }
        }
        "git_rebase" => {
            if flag("abort") {
                go(v(&["rebase", "--abort"]), 60)
            } else if flag("continue") {
                go(v(&["rebase", "--continue"]), 120)
            } else {
                go(vec!["rebase".into(), need(a, "onto")?], 180)
            }
        }
        "git_revert" => {
            if flag("abort") {
                go(v(&["revert", "--abort"]), 60)
            } else {
                go(vec!["revert".into(), "--no-edit".into(), need(a, "commit")?], 120)
            }
        }
        "git_cherry_pick" => {
            if flag("abort") {
                go(v(&["cherry-pick", "--abort"]), 60)
            } else {
                go(vec!["cherry-pick".into(), need(a, "commit")?], 120)
            }
        }
        "git_stash" => {
            let at = format!("stash@{{{}}}", a["index"].as_u64().unwrap_or(0));
            match a["action"].as_str().unwrap_or("push") {
                "push" => {
                    let mut args = v(&["stash", "push", "--include-untracked"]);
                    if let Some(m) = a["message"].as_str().filter(|s| !s.is_empty()) {
                        args.push("-m".into());
                        args.push(m.into());
                    }
                    go(args, 120)
                }
                "list" => go(v(&["stash", "list"]), 30),
                "show" => go(vec!["stash".into(), "show".into(), "--patch".into(), "--no-ext-diff".into(), at], 30),
                x @ ("pop" | "apply" | "drop") => go(vec!["stash".into(), x.into(), at], 120),
                other => Err(format!("unknown stash action '{other}'")),
            }
        }
        "git_tag" => match action.as_str() {
            "list" => go(v(&["tag", "--list", "-n1", "--sort=-creatordate"]), 30),
            "create" => {
                may_change()?;
                let mut args = v(&["tag"]);
                if let Some(m) = a["message"].as_str().filter(|s| !s.is_empty()) {
                    args.extend(["-a".into(), "-m".into(), m.into()]);
                }
                args.push(need(a, "name")?);
                args.extend(name(a, "commit")?);
                go(args, 30).map(|o| if o == "(nothing)" { "Tagged.".into() } else { o })
            }
            "delete" => {
                may_change()?;
                go(vec!["tag".into(), "-d".into(), need(a, "name")?], 30)
            }
            other => Err(format!("unknown tag action '{other}'")),
        },
        "git_remote" => {
            // "ext::" and similar remote helpers run programs
            let url = || need(a, "url").and_then(safe_url);
            match action.as_str() {
                "list" => go(v(&["remote", "-v"]), 30),
                "add" => go(vec!["remote".into(), "add".into(), need(a, "name")?, url()?], 30),
                "set_url" | "set-url" => go(vec!["remote".into(), "set-url".into(), need(a, "name")?, url()?], 30),
                "remove" => go(vec!["remote".into(), "remove".into(), need(a, "name")?], 30),
                other => Err(format!("unknown remote action '{other}'")),
            }
        }
        "git_fetch" => {
            let mut args = v(&["fetch"]);
            if flag("prune") {
                args.push("--prune".into());
            }
            args.extend(remote(a)?);
            go(args, 180)
        }
        "git_pull" => {
            let mut args = v(&["pull", "--no-edit"]);
            args.push(if flag("rebase") { "--rebase".into() } else { "--no-rebase".into() });
            if let Some(r) = remote(a)? {
                args.push(r);
                args.extend(name(a, "branch")?);
            }
            go(args, 180)
        }
        "git_push" => {
            let mut args = v(&["push"]);
            // never a blind overwrite: refused if the remote has moved since it was last seen
            if flag("force") {
                args.push("--force-with-lease".into());
            }
            if flag("set_upstream") {
                args.push("--set-upstream".into());
            }
            if flag("tags") {
                args.push("--tags".into());
            }
            let (remote, branch) = (remote(a)?, name(a, "branch")?);
            if remote.is_some() || branch.is_some() || flag("set_upstream") {
                args.push(remote.unwrap_or_else(|| "origin".into()));
                // HEAD stands for whichever branch is checked out
                args.push(branch.unwrap_or_else(|| "HEAD".into()));
            }
            go(args, 180)
        }
        "git_init" => {
            let branch = name(a, "branch")?.unwrap_or_else(|| "main".into());
            let out = go(vec!["init".into(), format!("--initial-branch={branch}")], 30)?;
            set_repo(true);
            Ok(out)
        }
        "git_clone" => {
            let url = safe_url(need(a, "url")?)?;
            let folder = name(a, "folder")?.unwrap_or_else(|| {
                url.trim_end_matches('/')
                    .trim_end_matches(".git")
                    .rsplit(['/', '\\', ':'])
                    .next()
                    .unwrap_or("repo")
                    .to_string()
            });
            crate::tools::resolve(root, &folder)?;
            go(vec!["clone".into(), "--".into(), url, folder], 600)
        }
        other => Err(format!("unknown git tool '{other}'")),
    }
}

fn safe_url(url: String) -> Result<String, String> {
    if url.starts_with('-') || url.contains("::") {
        Err(format!("that address is not allowed: {url}"))
    } else {
        Ok(url)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_sign_in_answers_only_its_own_host() {
        use std::io::Write;
        if !available() {
            return;
        }
        assert!(sign_in("git@github.com:a/b.git").is_err());
        let ask = |host: &str| {
            let mut c = signed("", "tok-123");
            c.args(sign_in("https://example.invalid/a/b.git").unwrap()).args(["credential", "fill"]);
            let mut child = c
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap();
            child.stdin.take().unwrap().write_all(format!("protocol=https\nhost={host}\n\n").as_bytes()).unwrap();
            String::from_utf8_lossy(&child.wait_with_output().unwrap().stdout).into_owned()
        };
        assert!(ask("example.invalid").contains("password=tok-123"));
        assert!(!ask("elsewhere.invalid").contains("tok-123"));
    }

    #[test]
    fn a_clone_brings_the_history() {
        if !available() {
            return;
        }
        let base = std::env::temp_dir().join(format!("np-clone-{}", crate::data::new_id()));
        let from = base.join("from");
        std::fs::create_dir_all(&from).unwrap();
        git(&from, &["init", "-q"], 20, false).unwrap();
        git(
            &from,
            &[
                "-c",
                "user.name=T",
                "-c",
                "user.email=t@example.invalid",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "start",
            ],
            20,
            false,
        )
        .unwrap();
        let to = base.join("to");
        clone_into(&from.to_string_lossy(), &to, None).unwrap();
        assert_eq!(log(&to, 5)[0].subject, "start");
        assert!(clone_into(&from.to_string_lossy(), &to, None).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_repository_from_nothing_to_history() {
        if !available() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("np-git-{}", crate::data::new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = Perms::workspace_default();
        let call = |tool: &str, a: Value| run(tool, &a, &dir, &p);
        call("git_init", json!({})).unwrap();
        git(&dir, &["config", "user.name", "Test"], 10, false).unwrap();
        git(&dir, &["config", "user.email", "test@example.invalid"], 10, false).unwrap();
        std::fs::write(dir.join("a.txt"), "one\n").unwrap();
        assert_eq!(info(&dir).unwrap().changed, vec![("??".to_string(), "a.txt".to_string())]);
        call("git_add", json!({"paths": ["a.txt"]})).unwrap();
        call("git_commit", json!({"message": "first; $(nothing) happens"})).unwrap();
        std::fs::write(dir.join("a.txt"), "one\ntwo\n").unwrap();
        assert!(call("git_diff", json!({})).unwrap().contains("+two"));
        assert_eq!(info(&dir).unwrap().changed, vec![(" M".to_string(), "a.txt".to_string())]);
        assert!(file_diff(&dir, "a.txt", false).contains("+two"));
        call("git_stash", json!({"action": "push"})).unwrap();
        call("git_stash", json!({"action": "pop"})).unwrap();
        call("git_restore", json!({"paths": ["a.txt"]})).unwrap();
        call("git_branch", json!({"action": "create", "name": "side"})).unwrap();
        assert_eq!(info(&dir).unwrap().branch, "side");
        std::fs::write(dir.join("b.txt"), "b\n").unwrap();
        call("git_add", json!({"all": true})).unwrap();
        call("git_commit", json!({"message": "second"})).unwrap();
        call("git_branch", json!({"action": "switch", "name": "main"})).unwrap();
        call("git_merge", json!({"branch": "side"})).unwrap();
        call("git_tag", json!({"action": "create", "name": "v1", "message": "tag"})).unwrap();
        let history = log(&dir, 10);
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].subject, "second");
        assert!(commit_diff(&dir, &history[0].hash).contains("b.txt"));
        assert!(call("git_blame", json!({"path": "a.txt"})).unwrap().contains("one"));
        // nothing the model names can become an option, leave the folder, or run a helper
        assert!(call("git_show", json!({"commit": "--output=x"})).is_err());
        assert!(call("git_add", json!({"paths": ["../outside.txt"]})).is_err());
        assert!(call("git_remote", json!({"action": "add", "name": "x", "url": "ext::calc"})).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
