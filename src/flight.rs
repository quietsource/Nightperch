//! Flight path: the inside look at every request. What the model was sent, what it thought and
//! said, what it ran and got back, how long each took and who approved it. Everything here is a
//! record made as it happened; nothing is asked of the model afterwards, so nothing is invented.
use crate::store::{Msg, Store};
use crate::tools::ToolCall;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One request to the model, as it left and as it came back.
#[derive(Serialize, Deserialize, Clone, Default, Debug)]
pub struct Call {
    pub at: i64,
    pub model: String,
    pub sampling: Value,
    /// (role, key of the text): a chat repeats most of its messages, so each text is kept once
    pub sent: Vec<(String, String)>,
    pub budget: usize,
    pub used: usize,
    pub facts: Vec<String>,
    pub recent: usize,
    pub total: usize,
    pub retrieved: usize,
    pub prompt: u32,
    pub cached: u32,
    pub out: u32,
    pub tok_s: f32,
    pub think_secs: f32,
    pub first_secs: f32,
    pub secs: f32,
    pub error: Option<String>,
    /// further work the model was given afterwards, such as summarising: (what, result)
    pub after: Vec<(String, String)>,
}

#[derive(Serialize, Deserialize, Clone, Default, Debug)]
pub struct Tool {
    pub ms: u64,
    pub approval: String,
}

pub fn key(text: &str) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut h);
    format!("{:016x}{:x}", h.finish(), text.len())
}

/// A piece of text shown under a step.
#[derive(Clone, Debug)]
pub struct Section {
    pub label: String,
    pub body: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tone {
    Plain,
    Good,
    Warn,
    Bad,
}

#[derive(Clone, Debug)]
pub struct Step {
    pub icon: &'static str,
    pub title: String,
    pub line: String,
    pub note: String,
    pub tone: Tone,
    pub sections: Vec<Section>,
}

/// Everything about one request, in the order it happened.
#[derive(Clone, Debug, Default)]
pub struct Turn {
    pub id: i64,
    pub ask: String,
    pub at: i64,
    pub steps: Vec<Step>,
    pub calls: usize,
    pub tools: usize,
    pub failed: usize,
    pub secs: f32,
    pub prompt: u32,
    pub out: u32,
    pub looked: Vec<String>,
    pub changed: Vec<String>,
    pub ran: Vec<String>,
    pub used: Vec<String>,
    /// replies made before recording began have no record of what was sent
    pub unrecorded: bool,
}

/// What a request is called in the list.
pub fn title(content: &str) -> String {
    let shown = crate::a2ui::action_label(content)
        .unwrap_or_else(|| crate::slash::visible(content).to_string());
    let flat = shown.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.is_empty() {
        "(attachment)".into()
    } else {
        flat
    }
}

fn note_once(list: &mut Vec<String>, item: String) {
    if !item.is_empty() && !list.contains(&item) {
        list.push(item);
    }
}

fn clip(s: &str, n: usize) -> String {
    let flat = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() > n {
        format!("{}…", flat.chars().take(n).collect::<String>())
    } else {
        flat
    }
}

fn arg<'a>(c: &'a ToolCall, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| c.args[*k].as_str().filter(|v| !v.is_empty()))
}

fn target(c: &ToolCall) -> String {
    arg(c, &["path", "file_path", "url", "query", "command", "pattern", "name", "target", "keys", "prompt", "action"])
        .unwrap_or_default()
        .to_string()
}

fn icon(name: &str) -> &'static str {
    match name {
        "write_file" | "edit_file" | "read_file" | "move_file" | "delete_file" => "file",
        "run_command" | "check_code" | "process_output" | "process_stop" => "terminal",
        "search_files" | "find_files" | "explore" => "search",
        n if n.starts_with("git_") => "terminal",
        "web_search" => "search",
        n if n.starts_with("web_") || n.starts_with("browser_") => "globe",
        _ => "wrench",
    }
}

/// Sort what a tool touched into what was looked at, changed and run.
fn tally(t: &mut Turn, c: &ToolCall) {
    let what = clip(&target(c), 110);
    match c.name.as_str() {
        "write_file" | "edit_file" | "delete_file" => note_once(&mut t.changed, what),
        "move_file" => note_once(&mut t.changed, format!("moved {}", c.args["from"].as_str().unwrap_or(""))),
        "run_command" => note_once(&mut t.ran, what),
        "check_code" => note_once(&mut t.ran, "checked the code".into()),
        n if n.starts_with("git_") => note_once(&mut t.ran, format!("{} {what}", n.replace('_', " "))),
        "web_search" => note_once(&mut t.looked, format!("searched “{what}”")),
        "todo_write" | "todo_update" | "propose_plan" => {}
        n => note_once(&mut t.looked, if what.is_empty() { n.replace('_', " ") } else { what }),
    }
}

fn tokens(n: u32) -> String {
    if n >= 10_000 {
        format!("{:.1}k", n as f32 / 1000.0)
    } else {
        n.to_string()
    }
}

/// The step for what the model was sent.
fn given(call: &Call, n: usize, text: &dyn Fn(&str) -> String, used: &mut Vec<String>) -> Step {
    let mut sections = vec![];
    for (i, (role, k)) in call.sent.iter().enumerate() {
        let body = text(k);
        for skill in body.split("## Skill that applies to this request: ").skip(1) {
            if role == "system" {
                note_once(used, format!("skill: {}", skill.lines().next().unwrap_or("")));
            }
        }
        sections.push(Section {
            label: format!("{} of {} · {role} · about {} tokens", i + 1, call.sent.len(), tokens(crate::memory::tok(&body) as u32)),
            body,
        });
    }
    for f in &call.facts {
        note_once(used, format!("memory: {}", clip(f, 110)));
    }
    sections.push(Section {
        label: "settings".into(),
        body: format!("model: {}\n{}", call.model, serde_json::to_string_pretty(&call.sampling).unwrap_or_default()),
    });
    let mut line = format!("{} messages, {} of {} in the conversation", call.sent.len(), call.recent, call.total);
    if call.retrieved > 0 {
        line.push_str(&format!(", {} brought back from earlier", call.retrieved));
    }
    if !call.facts.is_empty() {
        line.push_str(&format!(", {} remembered facts", call.facts.len()));
    }
    Step {
        icon: "layers",
        title: format!("Sent to the model (request {n})"),
        line,
        note: format!("about {} of {} tokens", tokens(call.used as u32), tokens(call.budget as u32)),
        tone: Tone::Plain,
        sections,
    }
}

/// Build the account of the request that starts at `messages[0]`.
pub fn turn(
    messages: &[Msg],
    call: &dyn Fn(i64) -> Option<Call>,
    tool: &dyn Fn(i64) -> Option<Tool>,
    text: &dyn Fn(&str) -> String,
) -> Turn {
    let mut t = Turn::default();
    let Some(first) = messages.first() else { return t };
    (t.id, t.ask, t.at) = (first.id, title(&first.content), first.created);
    t.steps.push(Step {
        icon: "at",
        title: "You asked".into(),
        line: clip(&t.ask, 140),
        note: String::new(),
        tone: Tone::Plain,
        sections: vec![Section { label: "your message, with what was attached to it".into(), body: first.content.clone() }],
    });
    let mut asked: std::collections::VecDeque<ToolCall> = Default::default();
    let mut n = 0;
    // a request that failed before anything came back is kept under the question itself
    let mut lost = call(-first.id);
    for m in &messages[1..] {
        match m.role.as_str() {
            "assistant" => {
                let rec = call(m.id);
                match &rec {
                    Some(c) => {
                        n += 1;
                        let step = given(c, n, text, &mut t.used);
                        t.steps.push(step);
                        t.calls += 1;
                        t.secs += c.secs;
                        t.prompt += c.prompt;
                        t.out += c.out;
                    }
                    None => t.unrecorded = true,
                }
                let (think, visible) = crate::llm::split_think(&m.content);
                if !think.trim().is_empty() {
                    t.steps.push(Step {
                        icon: "brain",
                        title: "Thought".into(),
                        line: clip(&think, 140),
                        note: rec.as_ref().filter(|c| c.think_secs > 0.0).map(|c| format!("{:.1} s", c.think_secs)).unwrap_or_default(),
                        tone: Tone::Plain,
                        sections: vec![Section { label: "reasoning".into(), body: think.trim().to_string() }],
                    });
                }
                let calls: Vec<ToolCall> = crate::tools::parse_calls(&visible).into_iter().flatten().collect();
                let said = crate::tools::strip_calls(&visible);
                let speed = rec.as_ref().map(|c| {
                    format!("{} tokens · {:.0} tok/s · {:.1} s", tokens(c.out), c.tok_s, c.secs)
                });
                if !said.trim().is_empty() || !calls.is_empty() {
                    let line = if said.trim().is_empty() {
                        format!("asked for {}", calls.iter().map(|c| c.name.replace('_', " ")).collect::<Vec<_>>().join(", "))
                    } else {
                        clip(&said, 140)
                    };
                    let mut sections = vec![];
                    if let Some(c) = &rec {
                        if c.prompt > 0 {
                            sections.push(Section {
                                label: "as measured".into(),
                                body: format!(
                                    "prompt tokens: {} ({} reused from cache)\ntokens written: {}\nfirst word after: {:.1} s\ntotal: {:.1} s",
                                    c.prompt, c.cached, c.out, c.first_secs, c.secs
                                ),
                            });
                        }
                    }
                    sections.push(Section { label: "the reply exactly as written".into(), body: visible.trim().to_string() });
                    t.steps.push(Step {
                        icon: "cpu",
                        title: if calls.is_empty() { "Answered".into() } else { "Replied".into() },
                        line,
                        note: speed.unwrap_or_default(),
                        tone: Tone::Plain,
                        sections,
                    });
                }
                for (what, result) in rec.iter().flat_map(|c| &c.after) {
                    t.steps.push(Step {
                        icon: "layers",
                        title: what.clone(),
                        line: clip(result, 140),
                        note: "after the reply".into(),
                        tone: Tone::Plain,
                        sections: vec![Section { label: "result".into(), body: result.clone() }],
                    });
                }
                asked = calls.into_iter().collect();
            }
            "tool" => {
                let head = m.content.lines().next().unwrap_or("");
                let name = head.split("name=\"").nth(1).and_then(|s| s.split('"').next()).unwrap_or("tool").to_string();
                let body = m
                    .content
                    .strip_prefix(head)
                    .unwrap_or("")
                    .trim()
                    .trim_end_matches("</tool_result>")
                    .trim()
                    .to_string();
                let failed = head.contains("status=\"error\"");
                let denied = head.contains("status=\"denied\"");
                if name.ends_with("_check") {
                    t.steps.push(Step {
                        icon: "shield",
                        title: format!("Nightperch checked: {}", name.replace("_check", "")),
                        line: clip(&body, 140),
                        note: "sent back to the model".into(),
                        tone: Tone::Warn,
                        sections: vec![Section { label: "what it was told".into(), body }],
                    });
                    continue;
                }
                let found = asked.iter().position(|c| c.name == name);
                let c = found.and_then(|i| asked.remove(i)).or_else(|| asked.pop_front());
                let rec = tool(m.id);
                t.tools += 1;
                if failed || denied {
                    t.failed += 1;
                }
                let mut sections = vec![];
                if let Some(c) = &c {
                    if !denied && !failed {
                        tally(&mut t, c);
                    }
                    sections.push(Section {
                        label: "asked with".into(),
                        body: serde_json::to_string_pretty(&c.args).unwrap_or_default(),
                    });
                }
                sections.push(Section { label: "what came back to the model".into(), body });
                let mut note = vec![];
                if denied {
                    note.push("not allowed".to_string());
                } else if failed {
                    note.push("failed".to_string());
                }
                if let Some(r) = &rec {
                    if !r.approval.is_empty() {
                        note.push(r.approval.clone());
                    }
                    if !denied {
                        t.secs += r.ms as f32 / 1000.0;
                        note.push(if r.ms < 1000 { format!("{} ms", r.ms) } else { format!("{:.1} s", r.ms as f32 / 1000.0) });
                    }
                }
                t.steps.push(Step {
                    icon: icon(&name),
                    title: name.replace("mcp__", "").replace('_', " "),
                    line: c.as_ref().map(|c| clip(&target(c), 140)).unwrap_or_default(),
                    note: note.join(" · "),
                    tone: if failed { Tone::Bad } else if denied { Tone::Warn } else { Tone::Good },
                    sections,
                });
            }
            // the next request
            _ => break,
        }
    }
    if let Some(c) = lost.take() {
        n += 1;
        let why = c.error.clone().unwrap_or_default();
        let step = given(&c, n, text, &mut t.used);
        t.steps.push(step);
        t.calls += 1;
        t.steps.push(Step {
            icon: "x",
            title: "No reply".into(),
            line: clip(&why, 140),
            note: String::new(),
            tone: Tone::Bad,
            sections: vec![Section { label: "error".into(), body: why }],
        });
    }
    t
}

/// The whole account as Markdown, to keep or to share.
pub fn markdown(t: &Turn) -> String {
    let mut out = format!("# Flight path: {}\n", t.ask);
    for (i, s) in t.steps.iter().enumerate() {
        out.push_str(&format!("\n## {}. {}{}\n", i + 1, s.title, if s.note.is_empty() { String::new() } else { format!(" ({})", s.note) }));
        for x in &s.sections {
            // a fence longer than any inside the text
            let mut fence = "```".to_string();
            while x.body.contains(&fence) {
                fence.push('`');
            }
            out.push_str(&format!("\n**{}**\n\n{fence}\n{}\n{fence}\n", x.label, x.body));
        }
    }
    out
}

/// Read the records of a request from the database and build its account.
pub fn load(store: &Store, conv: &str, messages: &[Msg]) -> Turn {
    turn(
        messages,
        &|id| store.trace(id).and_then(|j| serde_json::from_str(&j).ok()),
        &|id| store.trace(id).and_then(|j| serde_json::from_str(&j).ok()),
        &|k| store.trace_text(conv, k).unwrap_or_else(|| "(no longer stored)".into()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accounts_for_a_request() {
        let m = |id, role: &str, content: &str| Msg { id, conv_id: "c".into(), role: role.into(), content: content.into(), created: 0 };
        let msgs = [
            m(1, "user", "fix the bug"),
            m(2, "assistant", "<think>look first</think><tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>"),
            m(3, "tool", "<tool_result name=\"read_file\" status=\"ok\">\nfn main(){}\n</tool_result>"),
            m(4, "assistant", "Done."),
            m(5, "user", "thanks"),
        ];
        let sent = Call { sent: vec![("system".into(), "k".into())], facts: vec!["likes tabs".into()], ..Default::default() };
        let t = turn(&msgs, &|id| (id == 2).then(|| sent.clone()), &|_| None, &|_| "be helpful".into());
        let titles: Vec<&str> = t.steps.iter().map(|s| s.title.as_str()).collect();
        assert_eq!(titles, ["You asked", "Sent to the model (request 1)", "Thought", "Replied", "read file", "Answered"]);
        assert_eq!(t.looked, ["a.rs"]);
        assert_eq!(t.used, ["memory: likes tabs"]);
        assert!(t.unrecorded && t.tools == 1 && t.failed == 0);
        assert!(markdown(&t).contains("fn main(){}") && markdown(&t).contains("be helpful"));
    }
}
