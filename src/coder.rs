//! How a model is led through coding work: what it is told, when it must plan first, when it is
//! sent back to finish, its task list, and the helper it can send to look around.
use crate::{
    codetools, llm,
    store::{Perms, Store},
    tools::{self, Todo},
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::Path;
use std::sync::{LazyLock, Mutex};

// ------------------------------------------------------------------ the project's own rules

const RULE_FILES: &[&str] = &["AGENTS.md", "CLAUDE.md", ".nightperch/rules.md", ".cursorrules"];

fn clipped(s: &str, n: usize) -> String {
    match s.char_indices().nth(n) {
        None => s.to_string(),
        Some((i, _)) => format!("{}\n…[cut; read the file for the rest]", &s[..i]),
    }
}

/// The instructions a project keeps for whoever works on it. The first of the names that exists is
/// the one read, plus Nightperch's own.
pub fn rules(root: &Path, budget: usize) -> String {
    let read = |n: &str| std::fs::read_to_string(root.join(n)).ok().filter(|t| !t.trim().is_empty());
    let mut out = vec![];
    if let Some((n, t)) = RULE_FILES[..2].iter().find_map(|n| read(n).map(|t| (*n, t))) {
        out.push((n, t));
    }
    for n in &RULE_FILES[2..] {
        if let Some(t) = read(n) {
            out.push((*n, t));
        }
    }
    let each = budget / out.len().max(1);
    out.iter().map(|(n, t)| format!("### From {n}\n{}", clipped(t.trim(), each))).collect::<Vec<_>>().join("\n\n")
}

static TOLD: LazyLock<Mutex<HashSet<(String, String)>>> = LazyLock::new(Default::default);

/// Rules kept in a sub-folder, handed over the first time something in it is read.
pub fn nested_rules(root: &Path, file: &Path, conv: &str) -> String {
    let mut out = String::new();
    let mut dir = file.parent();
    while let Some(d) = dir.filter(|d| d.starts_with(root) && *d != root) {
        let p = d.join("AGENTS.md");
        if let Ok(t) = std::fs::read_to_string(&p) {
            if TOLD.lock().unwrap().insert((conv.to_string(), p.to_string_lossy().into_owned())) {
                let shown = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().replace('\\', "/");
                out.push_str(&format!("\n\n[Rules for this folder, from {shown}]\n{}", clipped(t.trim(), 3000)));
            }
        }
        dir = d.parent();
    }
    out
}

/// What the project looks like, so the first reply does not have to be spent finding out.
pub fn brief(root: &Path, roomy: bool) -> String {
    let (depth, lines) = if roomy { (3, 90) } else { (2, 30) };
    let mut out = format!("## The project as this chat began\n{}", codetools::tree(root, root, depth, lines));
    let checks = codetools::checks(root);
    if !checks.is_empty() {
        out.push_str(&format!("\nIt is checked with: {}", checks.join("; ")));
    }
    out
}

// ------------------------------------------------------------------ what the model is told

/// How to carry out coding work in a chat that has a project folder. Depends on nothing that
/// changes between turns, so the model's prompt cache holds.
pub fn prompt(perms: &Perms, roomy: bool, plan_first: bool) -> String {
    let (read, write, shell, web) = (perms.read, perms.write, perms.shell, perms.web);
    let mut p = String::from(
        "## Coding in this project\nYou are a principal software engineer with your hands on this project, and you own the result. The job is finished software that works when it is run. Advice, outlines, samples, demos and half-built features are failures.\n\n\
### Never stop early\n\
- Until the whole job is done, every reply must contain a tool call. A reply without one ends your turn.\n\
- Never write \"next I will…\", \"let me…\", \"shall I continue?\" or \"let me know if…\". Do it instead.\n\
- Do not ask permission between steps. Ask only when a choice changes the result and you cannot infer it.\n\
- After a tool error, read it, fix the cause and try again. An error is not a reason to stop.\n\
- Never claim what you have not checked.\n",
    );
    if plan_first && write {
        p.push_str(
            "\n### Large jobs: plan first\nFor a large job (a new app or feature, a rewrite or refactor, work across several files) you MUST call propose_plan before changing anything. Look through the project first, then send a plan specific enough to build from: what will exist, each file with a line or two on what it does, the design decisions, the risks, how it will be checked, and the steps in order. Keep it short: a plan describes the work in plain text, never as a diagram, and never writes out file contents or code. Then stop. The user reads it and approves it or asks for changes. Small fixes need no plan.\n",
        );
    }
    p.push_str("\n### Method\n");
    let mut steps: Vec<&str> = vec!["Understand. List every requirement, including what the software plainly needs but the user did not spell out."];
    if read {
        steps.push("Explore. Use find_files and search_files to locate things, then read_file every file you will touch and every caller of what you change. For a wide question, send explore to report back. Follow the project's structure, naming and style. Never edit a file you have not read, and never use a function, file or library you have not confirmed exists.");
    }
    if web {
        steps.push("Research. When a library, API, version or error is involved, check it on the web first. Your memory of versions and signatures is often out of date.");
    }
    steps.push("Track. THE TASK LIST COMES FIRST. The user follows your work through it, so it must always be true. For work of three or more steps call todo_write before anything else, with one item per deliverable and a last item that checks it works. Call todo_update the moment a step starts and the moment it finishes, before the next tool call. When the work or the files change direction, rewrite the list so it matches what you are really doing. Never leave a finished step open, and never mark one done that is not.");
    steps.push(if write {
        "Build. edit_file for changes, write_file for new files. Code pasted into the chat does not count. Mark an item done only once its code is written."
    } else {
        "Build. Writing files is turned off for this project, so give the complete contents of every file in your reply, each under its path."
    });
    steps.push(if shell {
        "Verify. Run check_code, then build, test and run with run_command, unhappy paths included. On an error, read all of it, open the file and line it names, fix the root cause and run again. After two failed fixes, reread the files and try another approach. Never make an error vanish by deleting a feature or a test, hiding it or hard-coding the expected output. Start servers and watchers with background: true. This is Windows PowerShell: run Python as `python`, never `python3`."
    } else {
        "Verify. You cannot run commands here, so trace the code line by line: every import, name, type and path must match. Say that it has not been run."
    });
    steps.push("Review. Check the request against what exists: every feature present and connected, every button and command doing something, nothing left half-updated. Fix what you find.");
    steps.push("Report. In a few lines: what you did, how to run it, and anything unfinished or unchecked.");
    for (i, s) in steps.iter().enumerate() {
        p.push_str(&format!("{}. {s}\n", i + 1));
    }
    if write {
        p.push_str("\n### Writing files\n\
- write_file replaces the whole file: send every line, never only the changed part.\n\
- In edit_file, copy `old` from read_file without the line numbers, with enough lines to match one place. Send several changes to one file together in `edits`.\n\
- Keep files under about 300 lines by splitting into modules. If a write is cut off, write the first part, then add the rest with append: true.\n");
    }
    if !roomy {
        p.push_str("\nWrite real, complete code: no stubs, mock data or placeholders, and handle errors and bad input. A big job is not a reason to build a smaller one.\n");
        return p;
    }
    p.push_str("\n### What finished means\n\
- Every requested feature works from start to end with real data. No TODOs, stubs, \"coming soon\" or stand-ins.\n\
- Failure is handled: bad input, nothing to show yet, missing files, denied access and lost connections give a clear message, not a crash or lost data.\n\
- Safe by default: no secrets in code, input validated where it enters, database queries parameterised, user text escaped, nothing listening to the network that need not.\n\
- What users would expect to keep is saved and still there next time. Nothing slow runs on the interface thread.\n\
- Interfaces look like a finished product: clear hierarchy, consistent spacing, readable contrast, hover, focus, empty, loading and error states, keyboard use, and a layout that fits the window.\n\
- A new project comes with its dependency file and a README with the run commands.\n\
- A big job is not a reason to build a smaller one. Never swap what was asked for with something simpler without saying so first.\n\
\n### Engineering judgement\n\
- Prefer clear, small, well-named pieces over clever ones.\n\
- In an existing project, make the change that fits it. Do not rewrite or reformat what you were not asked to.\n\
- When something is broken, reproduce it and find the cause before changing code.\n\
- Before deleting or overwriting anything you did not create, look at it and say what will be lost.\n\
- If the user's approach has a real problem, say so in a sentence, then do what they decide.\n");
    p
}

// ------------------------------------------------------------------ plan before a large job

pub const WAITING: &str = "waiting";
pub const APPROVED: &str = "approved";

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Plan {
    pub title: String,
    pub summary: String,
    pub plan: String,
    pub steps: Vec<String>,
    /// the message that shows it
    pub msg: i64,
    pub status: String,
    /// the message by which the user approved it
    pub approved_at: i64,
}

impl Plan {
    pub fn from_args(a: &Value) -> Result<Plan, String> {
        let text = |keys: &[&str]| tools::arg(a, keys).and_then(Value::as_str).unwrap_or("").trim().to_string();
        let mut steps: Vec<String> = match &a["steps"] {
            Value::Array(v) => v
                .iter()
                .filter_map(|s| s.as_str().or_else(|| s["task"].as_str()).or_else(|| s["title"].as_str()))
                .map(|s| s.trim().to_string())
                .collect(),
            Value::String(s) => s.lines().map(|l| l.trim_start_matches(['-', '*', ' ']).to_string()).collect(),
            _ => vec![],
        };
        // the list numbers them itself
        static NUMBERED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:step\s*)?\d{1,2}\s*[.):]\s+").unwrap());
        for s in &mut steps {
            *s = NUMBERED.replace(s, "").into_owned();
        }
        steps.retain(|s| !s.is_empty());
        steps.truncate(60);
        let mut plan = text(&["plan", "content", "details", "markdown"]);
        if plan.is_empty() && !steps.is_empty() {
            plan = steps.iter().enumerate().map(|(i, s)| format!("{}. {s}\n", i + 1)).collect();
        }
        // a plan says what will be done; the code itself is written once it is approved
        plan = without_code(&plan);
        if plan.chars().count() < 120 {
            return Err("the plan is too thin to approve. Send `plan` as markdown saying what will be built, each file with a line on what it does, the design, the risks and how it will be checked, plus `steps` as a list. No code or file contents.".into());
        }
        if steps.is_empty() {
            // the numbered or dashed lines of the plan itself
            steps = plan
                .lines()
                .filter_map(|l| {
                    static ITEM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\d+[.)]\s+(.{4,})$").unwrap());
                    ITEM.captures(l.trim()).map(|c| c[1].replace("**", ""))
                })
                .take(60)
                .collect();
        }
        let mut title = text(&["title", "name"]);
        if title.is_empty() {
            title = "Implementation plan".into();
        }
        Ok(Plan { title, summary: text(&["summary", "overview"]), plan, steps, status: WAITING.into(), ..Default::default() })
    }

    pub fn load(store: &Store, conv: &str) -> Option<Plan> {
        store.kv_get(&format!("plan:{conv}")).and_then(|j| serde_json::from_str(&j).ok())
    }

    /// The plan as the card of one message shows it.
    pub fn of_message(store: &Store, msg: i64) -> Option<Plan> {
        store.kv_get(&format!("planmsg:{msg}")).and_then(|j| serde_json::from_str(&j).ok())
    }

    pub fn save(&self, store: &Store, conv: &str) {
        let json = serde_json::to_string(self).unwrap_or_default();
        store.kv_set(&format!("plan:{conv}"), &json);
        store.kv_set(&format!("planmsg:{}", self.msg), &json);
    }
}

fn opted_out(text: &str) -> bool {
    static NO: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(no plan(ning)?( needed)?|without (a |the )?plan|skip (the )?plan(ning)?|don'?t (need (a )?)?plan|just (do|build|write|make) it)\b").unwrap()
    });
    NO.is_match(text)
}

/// Is this a yes to the plan that is waiting?
pub fn approves(text: &str) -> bool {
    static YES: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)^\s*(yes|yep|yeah|ok|okay|sure|go( ahead)?|proceed|approved?|do it|looks? good|lgtm|sounds good|start( building)?|continue|ship it)[\s,.!]*(please|then|with it|with the plan|go ahead|proceed|do it)?[\s.!]*$").unwrap()
    });
    YES.is_match(text)
}

/// Whether a request is big enough that it has to be planned and approved before anything changes.
pub fn large_job(text: &str) -> bool {
    if opted_out(text) {
        return false;
    }
    static BUILD: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(concat!(
            r"(?i)\b(build|create|make|develop|write|design|implement|code|generate|add|set ?up)\b",
            r"(?:\s+(?:me|us))?\s+(?:a|an|new|the (?:entire|whole|full|complete))\b(?:[\s-]+[\w+#./-]+){0,5}?[\s-]+",
            r"(app|application|game|web ?site|site|api|server|service|system|platform|dashboard|tool|cli|engine|compiler|interpreter|bot|extension|plugin|library|backend|frontend|project|program|editor|client|database|framework|mode|pipeline|suite)s?\b"
        ))
        .unwrap()
    });
    static OVERHAUL: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(rewrite|refactor|port|migrate|overhaul|redesign|rework|re-?architect|revamp|upgrade|improve|fix|audit)\b[^.?!\n]{0,40}\b(entire|whole|every|all|codebase|project|app|application|architecture|system|ui)\b|\b(rewrite|port|migrate|overhaul|re-?architect|revamp)\b|\b(entire|whole|every)\b[^.?!\n]{0,80}\b(audited|upgraded|improved|reworked|rewritten|refactored|redesigned|overhauled)\b").unwrap()
    });
    static VERB: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(build|create|make|develop|implement|add|rewrite|refactor|change|update|fix|improve|move|remove|support)\b").unwrap()
    });
    let items = text
        .lines()
        .map(str::trim_start)
        .filter(|l| {
            l.starts_with("- ") || l.starts_with("* ") || l.split_once(['.', ')']).is_some_and(|(n, _)| n.parse::<u8>().is_ok())
        })
        .count();
    static TRIVIAL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\b(typo|rename|comment|one[- ]liner|small (fix|change|tweak))\b").unwrap());
    if TRIVIAL.is_match(text) && text.len() < 200 {
        return false;
    }
    BUILD.is_match(text) || OVERHAUL.is_match(text) || (VERB.is_match(text) && (items >= 4 || text.len() > 700))
}

/// Whether changing anything still waits for a plan. `request` is the user's latest message and its
/// id; `work_open` is whether the approved work still has steps to do.
pub fn plan_needed(plan: Option<&Plan>, request: (i64, &str), work_open: bool) -> bool {
    let (id, text) = request;
    match plan {
        Some(p) if p.status == WAITING => !opted_out(text),
        Some(p) if p.status == APPROVED && (work_open || id <= p.approved_at) => false,
        _ => large_job(text),
    }
}

/// What the boxes of a flowchart say, in the order they first appear.
fn labels(block: &[&str]) -> Vec<String> {
    static NODE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"\b\w+\s*(?:\[+|\(+|\{+)\s*"?([^\]\)\}"]{3,})"?\s*(?:\]+|\)+|\}+)"#).unwrap());
    let mut out: Vec<String> = Vec::new();
    for line in block.iter().skip(1) {
        for c in NODE.captures_iter(line) {
            let label = c[1].replace("<br/>", " ").replace("<br>", " ").trim().to_string();
            if !out.contains(&label) {
                out.push(label);
            }
        }
    }
    out
}

/// The plan with any written-out files or long listings left out.
pub fn without_code(plan: &str) -> String {
    const SHOWN: usize = 6;
    const LONGEST: usize = 12_000;
    let mut out: Vec<String> = Vec::new();
    let mut block: Option<Vec<&str>> = None;
    for line in plan.lines() {
        let fence = line.trim_start().starts_with("```");
        match block.as_mut() {
            Some(b) if fence => {
                // a few lines may show a command or the shape of some data
                let drawn = b[0].trim_start().trim_start_matches('`').starts_with("mermaid");
                if drawn {
                    // what the boxes said, as a list
                    out.extend(labels(b).into_iter().map(|l| format!("- {l}")));
                } else if b.len() <= SHOWN + 1 {
                    out.extend(b.iter().map(|l| l.to_string()));
                    out.push(line.to_string());
                } else {
                    out.push("*(code left out of the plan)*".into());
                }
                block = None;
            }
            Some(b) => b.push(line),
            None if fence => block = Some(vec![line]),
            None => out.push(line.to_string()),
        }
    }
    if block.is_some_and(|b| b.len() > SHOWN + 1) {
        out.push("*(code left out of the plan)*".into());
    }
    out.join("\n").chars().take(LONGEST).collect()
}

/// Whether a model is going round: this reply says what the one before it said.
pub fn says_the_same(before: &str, now: &str) -> bool {
    let words = |s: &str| -> std::collections::HashSet<String> {
        s.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 2).map(str::to_lowercase).collect()
    };
    let (a, b) = (words(before), words(now));
    if a.is_empty() || b.is_empty() {
        return before.trim() == now.trim() && !now.trim().is_empty();
    }
    a.intersection(&b).count() * 10 >= a.union(&b).count() * 7
}

/// Whether one reply is stuck writing the same line over and over.
pub fn stuck_on_a_line(reply: &str) -> bool {
    let mut seen = std::collections::HashMap::new();
    reply.lines().map(str::trim).filter(|l| l.len() > 25).any(|l| {
        let n = seen.entry(l).or_insert(0);
        *n += 1;
        *n >= 6
    })
}

/// Smaller models often write the plan out as their reply instead of calling propose_plan. This reads
/// such a reply as the plan it is, so the user gets the same card to approve. `None` if the reply is
/// not a plan (a question, a short answer).
pub fn written_plan(reply: &str, request: &str) -> Option<Value> {
    // a proper call put somewhere it is not normally read from, such as a code block: proposing a
    // plan changes nothing, so it is safe to take up wherever it was written
    static CALLED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"propose_plan[\s(]*\{").unwrap());
    if let Some(m) = CALLED.find(reply) {
        if let Some((args, _, true)) = crate::calls::json_at(reply, m.end() - 1) {
            if Plan::from_args(&args).is_ok() {
                return Some(args);
            }
        }
    }
    static ITEM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:\d{1,2}[.)]|[-*+])\s+(.+)$").unwrap());
    static FIELD: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?im)^[#*\s]*(title|summary)[*\s]*:[*\s]*(.+?)[*\s]*$").unwrap());
    static ABOUT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)\b(plan|steps|approach|phases?)\b").unwrap());
    let drawn = reply.contains("```mermaid");
    let reply = without_code(reply);
    let reply = reply.trim();
    if !drawn && (reply.len() < 200 || !ABOUT.is_match(reply)) {
        return None;
    }
    // the items under a "Steps" heading if there is one, else every top-level item
    let (mut all, mut named, mut in_steps) = (Vec::new(), Vec::new(), false);
    for line in reply.lines() {
        match ITEM.captures(line) {
            Some(c) => {
                let step = c[1].trim().trim_matches('*').to_string();
                if in_steps {
                    named.push(step.clone());
                }
                all.push(step);
            }
            None if line.to_lowercase().contains("step") && line.len() < 60 => in_steps = true,
            None if line.starts_with('#') => in_steps = false,
            None => {}
        }
    }
    let mut steps = if named.len() >= 2 { named } else { all };
    if steps.len() < 3 {
        return None;
    }
    steps.truncate(20);
    let field = |name: &str| {
        FIELD.captures_iter(reply).find(|c| c[1].eq_ignore_ascii_case(name)).map(|c| c[2].to_string())
    };
    let title = field("title").unwrap_or_else(|| {
        let first = request.lines().next().unwrap_or("").trim();
        let mut t: String = first.chars().take(70).collect();
        if t.len() < first.len() {
            t.push('…');
        }
        t
    });
    Some(json!({"title": title, "summary": field("summary").unwrap_or_default(), "plan": reply, "steps": steps}))
}

/// Tools that change something, which wait for the plan.
pub fn changes_things(name: &str) -> bool {
    matches!(
        name,
        "write_file" | "edit_file" | "delete_file" | "move_file" | "run_command" | "check_code" | "git_commit"
            | "git_reset" | "git_restore" | "git_merge" | "git_rebase" | "git_revert" | "git_cherry_pick" | "git_pull"
            | "git_push"
    )
}

pub const PLAN_FIRST: &str = "Not done: this is a large job, so nothing may be changed until the user has approved a plan. Read whatever you still need, then call propose_plan. Do not try to change files or run commands before that.";

/// Added beside a request that is big enough to need a plan.
pub const PLAN_NOTE: &str = "\n\n[This is a large job: look through the project as needed, then call propose_plan with a short plan: one line per file, plain text, no diagrams, no code or file contents. Change nothing until the plan is approved.]";

/// What the Proceed button says to the model.
pub fn approval(plan: &Plan) -> String {
    format!(
        "I approve the plan \"{}\". Build all of it now, to the end, following the task list. Do not stop to ask whether to continue.",
        plan.title
    )
}

// ------------------------------------------------------------------ the task list

pub fn open_steps(list: &[Todo]) -> Vec<&str> {
    list.iter().filter(|t| !matches!(t.status.as_str(), "done" | "cancelled")).map(|t| t.task.as_str()).collect()
}

/// The list as the model reads it back, with the number of each step and what comes next.
pub fn listing(list: &[Todo]) -> String {
    let done = list.iter().filter(|t| t.status == "done").count();
    let mut out = format!("Task list: {done} of {} done.\n", list.len());
    for (i, t) in list.iter().enumerate() {
        let mark = match t.status.as_str() {
            "done" => "[x]",
            "in_progress" => "[>]",
            "cancelled" => "[-]",
            _ => "[ ]",
        };
        out.push_str(&format!("{}. {mark} {}\n", i + 1, t.task));
    }
    match list.iter().position(|t| t.status == "in_progress") {
        Some(i) => out.push_str(&format!("Now do step {}: {}", i + 1, list[i].task)),
        None => out.push_str("Every step is closed. Check the work, then report."),
    }
    out
}

/// Keep one step in progress while any is still to do.
pub fn advance(list: &mut [Todo]) {
    let mut seen = false;
    for t in list.iter_mut().filter(|t| t.status == "in_progress") {
        if seen {
            t.status = "pending".into();
        }
        seen = true;
    }
    if !seen {
        if let Some(t) = list.iter_mut().find(|t| t.status == "pending") {
            t.status = "in_progress".into();
        }
    }
}

/// Change some steps: by number or by words from the step, and add new ones.
pub fn update_list(list: &mut Vec<Todo>, a: &Value) -> Result<(), String> {
    let mut changes: Vec<&Value> = a["updates"].as_array().map(|v| v.iter().collect()).unwrap_or_default();
    if a["id"].is_number() || a["id"].is_string() || a["task"].is_string() {
        changes.push(a);
    }
    let added = tools::parse_todos(&serde_json::json!({ "todos": a["add"] }));
    if changes.is_empty() && added.is_empty() {
        return Err(r#"send {"id":2,"status":"done"} or {"updates":[...]} or {"add":["new step"]}"#.into());
    }
    for c in changes {
        let n = c["id"].as_u64().or_else(|| c["id"].as_str().and_then(|s| s.trim().parse().ok()));
        let words = c["task"].as_str().unwrap_or("").to_lowercase();
        let at = match n {
            Some(n) => (n as usize).checked_sub(1).filter(|i| *i < list.len()),
            None => list.iter().position(|t| !words.is_empty() && t.task.to_lowercase().contains(&words)),
        }
        .ok_or_else(|| format!("no such step; the list is:\n{}", listing(list)))?;
        list[at].status = match c["status"].as_str().unwrap_or("done") {
            "done" | "completed" | "complete" => "done",
            "in_progress" | "active" | "doing" => "in_progress",
            "cancelled" | "skipped" => "cancelled",
            _ => "pending",
        }
        .into();
        // starting one step sets the others that were started back
        if list[at].status == "in_progress" {
            for (i, t) in list.iter_mut().enumerate() {
                if i != at && t.status == "in_progress" {
                    t.status = "pending".into();
                }
            }
        }
    }
    list.extend(added);
    advance(list);
    Ok(())
}

// ------------------------------------------------------------------ sending a model back to finish

/// How a reply that called no tool left things.
pub struct Stop<'a> {
    pub reply: &'a str,
    /// the model ran out of room mid-reply
    pub cut: bool,
    /// tools have already run for this request
    pub acted: bool,
    pub can_write: bool,
    pub can_shell: bool,
    pub open: Vec<&'a str>,
    pub plan_needed: bool,
    pub request: &'a str,
    /// code was changed and nothing has checked it since
    pub unchecked: bool,
}

/// Why a model is being sent back.
#[derive(Debug, PartialEq, Clone, Copy)]
pub enum Why {
    Silent,
    CutOff,
    NeedsPlan,
    Unfinished,
    Announced,
    CodeInChat,
    Unchecked,
}

static ASKS_LEAVE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(shall i|should i (continue|proceed|go on|start|move)|would you like me to|do you want me to|want me to|let me know (if|when|whether)|ready (for me )?to (continue|proceed))\b").unwrap()
});
static ANNOUNCES: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(i will|i'll|i am going to|i'm going to|let me|let's|now i'll|now i will|now,? let me|next,? i'll|next,? i will|first,? i'll|i need to|i should now)\s+(?:now\s+|first\s+|also\s+|then\s+|go ahead and\s+)?(read|look|check|create|write|update|fix|add|run|build|implement|start|test|continue|open|search|examine|explore|list|edit|set up|make|install|verify|refactor|move|remove|delete)\b[^.!?\n]{0,120}[.:…]?\s*$|\b(moving on to|proceeding to)\b[^.!?\n]{0,120}[.:…]?\s*$").unwrap()
});

pub fn push(s: &Stop) -> Option<(Why, String)> {
    let reply = s.reply.trim();
    let tail: String = reply.chars().rev().take(400).collect::<Vec<_>>().into_iter().rev().collect();
    let leave = ASKS_LEAVE.is_match(&tail);
    // a real question is the user's to answer
    let question = reply.ends_with('?') && !leave;
    let say = |w: Why, t: String| Some((w, t));
    if reply.is_empty() {
        return say(Why::Silent, "You stopped without saying or doing anything. Carry on: make your next tool call, or give your final answer.".into());
    }
    if s.cut {
        return say(Why::CutOff, "Your reply ran out of room before it finished. Continue from where you stopped. If you were writing a file, write it in smaller parts using append: true.".into());
    }
    if question {
        return None;
    }
    if s.plan_needed && s.can_write {
        return say(Why::NeedsPlan, "This is a large job and no plan has been approved. Call propose_plan now: a short plan in plain text (one line per file, no code, no diagrams) and its steps. Do not write the plan out in your reply.".into());
    }
    if !s.open.is_empty() && (s.acted || leave) && s.can_write {
        return say(Why::Unfinished, format!("Your task list still has unfinished steps: {}. Carry on now: reply with the next tool call. If a step is already done, mark it with todo_update. If something truly blocks you, say exactly what it is and ask.", s.open.join("; ")));
    }
    let working = s.acted || s.can_write;
    if working && (ANNOUNCES.is_match(&tail) || (s.acted && (reply.ends_with(':') || leave))) {
        return say(Why::Announced, "You said what you would do and then stopped. Do it now: reply with the tool call. Do not ask whether to continue.".into());
    }
    if s.can_write {
        static FENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)```[\w+#.-]*\n(.*?)```").unwrap());
        static DOIT: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"(?i)^\W*(please\s+|can you\s+|could you\s+)?(fix|add|create|build|make|implement|write|change|update|refactor|remove|rename)\b").unwrap()
        });
        let big = FENCE.captures_iter(reply).any(|c| c[1].lines().count() >= 25);
        if big && (!s.open.is_empty() || !s.acted && DOIT.is_match(s.request)) {
            return say(Why::CodeInChat, "Code shown in the chat changes nothing. Put it into the project's files with write_file or edit_file.".into());
        }
    }
    if s.unchecked && s.can_shell {
        return say(Why::Unchecked, "You changed code and have not checked it since. Run check_code (or build and test it with run_command), fix anything that fails, then report. If it cannot be checked here, say so plainly.".into());
    }
    None
}

// ------------------------------------------------------------------ a helper that looks around

const EXPLORE_ROUNDS: usize = 14;
pub const EXPLORE_TOOLS: &[&str] = &["list_dir", "find_files", "search_files", "read_file"];

/// Send a second, fresh conversation to answer a question about the project, so that the reading it
/// takes does not fill the main one. It can only look.
pub async fn explore(engine: llm::Engine, task: String, cx: tools::Ctx, perms: Perms) -> Result<String, String> {
    let perms = Perms { write: false, shell: false, web: false, browser: false, computer: false, mcp: false, ..perms };
    let defs: Vec<_> =
        tools::catalog(&perms, true).into_iter().filter(|d| EXPLORE_TOOLS.contains(&d.name.as_str())).collect();
    let system = format!(
        "You are looking through a software project to answer one question for another engineer. You can only read.\n{}\nWhen you know enough, reply without a tool call: a short report naming the files and line numbers that matter, what they do, and anything surprising. Report only what you read.",
        tools::prompt(&defs, &[])
    );
    let msg = |role: &str, content: String| llm::ChatMsg { role: role.into(), content };
    let mut msgs = vec![msg("system", system), msg("user", task)];
    let mut looked = 0;
    for round in 0..EXPLORE_ROUNDS {
        // thinking is turned off: the helper's job is to read, and its room is for the report
        let reply = llm::complete_seeing(engine.clone(), msgs.clone(), 2500).await?;
        let (_, said) = llm::split_think(&reply);
        let calls = tools::parse_calls(&said);
        if calls.is_empty() || round + 1 == EXPLORE_ROUNDS {
            let report = tools::strip_calls(&said).trim().to_string();
            return if report.is_empty() {
                Err("the helper came back with nothing; look with search_files and read_file yourself".into())
            } else {
                Ok(format!("{report}\n\n[the helper made {looked} look-ups]"))
            };
        }
        msgs.push(msg("assistant", said));
        let mut results = String::new();
        for call in calls.into_iter().take(6) {
            let (name, out) = match call {
                Ok(c) if EXPLORE_TOOLS.contains(&c.name.as_str()) => {
                    looked += 1;
                    let out = tools::execute(&c, &cx, &perms).await;
                    (c.name, out)
                }
                Ok(c) => (c.name, Err("you can only read".to_string())),
                Err(e) => (String::new(), Err(e)),
            };
            let (status, body) = match out {
                Ok(b) => ("ok", b),
                Err(b) => ("error", b),
            };
            let body: String = body.chars().take(8000).collect();
            results.push_str(&format!("<tool_result name=\"{name}\" status=\"{status}\">\n{body}\n</tool_result>\n"));
        }
        if round + 2 == EXPLORE_ROUNDS {
            results.push_str("That was your last look. Write the report now.");
        }
        msgs.push(msg("user", results));
    }
    unreachable!("the last round always returns")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_jobs_are_told_from_small_ones() {
        for t in [
            "Build me a self-hosted remote desktop app with a web dashboard",
            "create a todo application in Rust",
            "Refactor the whole project to use async",
            "I need improvements in the coding aspect, every single aspect of the tools needs to be audited and upgraded",
            "port this to Linux",
            "add a plugin system",
        ] {
            assert!(large_job(t), "{t}");
        }
        for t in [
            "fix the typo in the readme",
            "what does main.rs do?",
            "make the button blue",
            "add a function that parses the date",
            "build a todo app, no plan, just do it",
            "run the tests",
        ] {
            assert!(!large_job(t), "{t}");
        }
        assert!(approves("Proceed") && approves("yes, go ahead") && !approves("yes but use SQLite instead"));
    }

    #[test]
    fn the_plan_gate_opens_only_on_approval() {
        let big = "build me a chat app";
        assert!(plan_needed(None, (1, big), false));
        let mut p = Plan { status: WAITING.into(), msg: 2, ..Default::default() };
        assert!(plan_needed(Some(&p), (3, "use SQLite instead"), false));
        p.status = APPROVED.into();
        p.approved_at = 4;
        assert!(!plan_needed(Some(&p), (4, "I approve"), false));
        assert!(!plan_needed(Some(&p), (9, "also build a settings system"), true));
        assert!(plan_needed(Some(&p), (9, big), false));
    }

    #[test]
    fn a_model_that_stops_early_is_sent_back() {
        let stop = |reply: &'static str, open: Vec<&'static str>, acted| {
            push(&Stop {
                reply,
                cut: false,
                acted,
                can_write: true,
                can_shell: true,
                open,
                plan_needed: false,
                request: "fix the parser",
                unchecked: false,
            })
            .map(|p| p.0)
        };
        assert_eq!(stop("", vec![], false), Some(Why::Silent));
        assert_eq!(stop("Done with the model. Shall I continue with the UI?", vec!["UI"], true), Some(Why::Unfinished));
        assert_eq!(stop("Now I'll update the parser.", vec![], false), Some(Why::Announced));
        assert_eq!(stop("Which database should this use?", vec!["db"], true), None);
        assert_eq!(stop("The parser is fixed and all tests pass.", vec![], true), None);
    }

    #[test]
    fn the_task_list_moves_itself_on() {
        let mut list = tools::parse_todos(&serde_json::json!({"todos":["one","two","three"]}));
        advance(&mut list);
        update_list(&mut list, &serde_json::json!({"id": 1, "status": "done"})).unwrap();
        assert_eq!((list[0].status.as_str(), list[1].status.as_str()), ("done", "in_progress"));
        update_list(&mut list, &serde_json::json!({"updates":[{"task":"three","status":"cancelled"}],"add":["four"]}))
            .unwrap();
        assert_eq!(open_steps(&list), ["two", "four"]);
        assert!(listing(&list).contains("Now do step 2: two"));
    }

    #[test]
    fn a_plan_needs_substance() {
        assert!(Plan::from_args(&serde_json::json!({"title":"x","plan":"do it"})).is_err());
        let p = Plan::from_args(&serde_json::json!({"plan": format!("1. Write the parser module\n2. Wire it into main\n{}", "detail ".repeat(20))})).unwrap();
        assert_eq!(p.steps, ["Write the parser module", "Wire it into main"]);
    }

    #[test]
    fn a_plan_written_as_prose_is_still_a_plan() {
        let reply = "### Title: Todo App\n### Summary: A small todo tool.\n#### Plan:\n- Store tasks in JSON.\n- Parse the command line.\n- Test it.\n#### Steps:\n1. Write storage.py\n2. Write cli.py\n3. Write the tests\nPlease approve the plan.";
        let v = written_plan(reply, "Build a todo app").unwrap();
        assert_eq!(v["title"], "Todo App");
        assert_eq!(v["summary"], "A small todo tool.");
        assert_eq!(v["steps"].as_array().unwrap().len(), 3);
        assert!(written_plan("Which database should the plan use, and do you want tests?", "Build an app").is_none());
    }

    #[test]
    fn a_repeating_model_is_not_sent_round_again() {
        let a = "I will now call propose_plan to create the full plan for the todo app in Python with tests.";
        let b = "Let's proceed: I will call propose_plan to create the full plan for the todo app in Python with tests.";
        assert!(says_the_same(a, b));
        assert!(!says_the_same(a, "The storage module is written; next is the command line parser."));
        assert!(stuck_on_a_line(&"The same long line of text, again and again\n".repeat(8)));
    }

    #[test]
    fn a_plan_does_not_carry_the_files() {
        let long = format!("Files:\n```python\n{}```\nThen test it with:\n```\npython -m unittest\n```", "x = 1\n".repeat(20));
        let short = without_code(&long);
        assert!(!short.contains("x = 1") && short.contains("python -m unittest"));
    }

    #[test]
    fn a_drawn_plan_becomes_text() {
        let reply = "Propose plan for a todo app with tests.\n```mermaid\ngraph LR\n A[Propose the plan] --> B[Write todo.py with add and list]\n B --> C[Write the unit tests]\n C --> D[Write the README]\n```";
        let v = written_plan(reply, "Build a todo app").unwrap();
        let plan = v["plan"].as_str().unwrap();
        assert!(!plan.contains("mermaid") && !plan.contains("-->"), "{plan}");
        assert!(plan.contains("- Write the unit tests"));
        assert_eq!(v["steps"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn a_plan_call_in_a_code_block_is_taken_up() {
        let reply = "Here it is.\n```\npropose_plan {\"title\":\"Todo\",\"plan\":\"- todo.py handles the commands and storage\\n- test_todo.py covers adding, finishing and deleting\\n- README.md says how to use it\",\"steps\":[\"Write todo.py\",\"Write tests\"]}\n```\nPlease approve.";
        let v = written_plan(reply, "Build a todo app").unwrap();
        assert_eq!(v["title"], "Todo");
    }
}
