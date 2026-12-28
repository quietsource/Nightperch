//! Flight path: what the agent actually did in a chat, drawn as a diagram from the record of its
//! tool calls. Nothing is asked of the model, so it cannot leave things out.
use crate::tools::ToolCall;

const MAX_STEPS: usize = 70;

pub struct Message<'a> {
    pub role: &'a str,
    pub content: &'a str,
}

/// Text that is safe inside a quoted Mermaid label.
fn label(s: &str, n: usize) -> String {
    let flat: String = s
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .map(|c| match c {
            '"' | '`' => '\'',
            '<' | '[' | '{' => '(',
            '>' | ']' | '}' => ')',
            '#' | '|' | ';' => ' ',
            c => c,
        })
        .collect();
    if flat.chars().count() > n {
        format!("{}…", flat.chars().take(n).collect::<String>())
    } else {
        flat
    }
}

fn target(c: &ToolCall) -> String {
    ["path", "file_path", "url", "query", "command", "pattern", "name", "target", "keys", "prompt", "action"]
        .iter()
        .find_map(|k| c.args[*k].as_str().filter(|v| !v.is_empty()))
        .map(|v| label(v, 44))
        .unwrap_or_default()
}

fn kind(name: &str) -> &'static str {
    match name {
        "write_file" | "edit_file" => "change",
        "run_command" => "shell",
        n if n.starts_with("git_") => "shell",
        n if n.starts_with("web_") || n.starts_with("browser_") => "web",
        _ => "step",
    }
}

struct Step {
    name: String,
    target: String,
    failed: bool,
    times: usize,
}

/// The Mermaid source, or `None` if nothing was done with tools.
pub fn diagram(messages: &[Message]) -> Option<String> {
    let mut turns: Vec<(String, Vec<Step>)> = vec![];
    let mut calls: std::collections::VecDeque<ToolCall> = Default::default();
    for m in messages {
        match m.role {
            "user" => {
                turns.push((
                    label(
                        crate::a2ui::action_label(m.content).as_deref().unwrap_or(crate::slash::visible(m.content)),
                        60,
                    ),
                    vec![],
                ));
                calls.clear();
            }
            "assistant" => {
                let (_, vis) = crate::llm::split_think(m.content);
                calls = crate::tools::parse_calls(&vis).into_iter().flatten().collect();
            }
            "tool" => {
                let Some(name) = m.content.split("name=\"").nth(1).and_then(|s| s.split('"').next()) else { continue };
                // the checks Nightperch runs on itself are not the agent's steps
                if name.ends_with("_check") {
                    continue;
                }
                let found = calls.iter().position(|c| c.name == name);
                let call = found.and_then(|i| calls.remove(i)).or_else(|| calls.pop_front());
                let (target, first) =
                    (call.as_ref().map(target).unwrap_or_default(), m.content.lines().next().unwrap_or(""));
                let failed = first.contains("status=\"error\"") || first.contains("status=\"denied\"");
                let Some((_, steps)) = turns.last_mut() else { continue };
                match steps.last_mut() {
                    Some(s) if s.name == name && s.target == target && s.failed == failed => s.times += 1,
                    _ => steps.push(Step { name: name.to_string(), target, failed, times: 1 }),
                }
            }
            _ => {}
        }
    }
    turns.retain(|(_, s)| !s.is_empty());
    let total: usize = turns.iter().map(|(_, s)| s.len()).sum();
    if total == 0 {
        return None;
    }
    let mut skip = total.saturating_sub(MAX_STEPS);
    let mut out = String::from("flowchart TD\n");
    let mut last: Option<String> = None;
    let mut n = 0;
    if skip > 0 {
        out.push_str(&format!(" early([\"{skip} earlier steps\"])\n"));
        last = Some("early".into());
    }
    for (t, (asked, steps)) in turns.iter().enumerate() {
        if skip >= steps.len() {
            skip -= steps.len();
            continue;
        }
        let q = format!("q{t}");
        out.push_str(&format!(" {q}([\"{}\"]):::ask\n", if asked.is_empty() { "(attachment)" } else { asked }));
        if let Some(p) = &last {
            out.push_str(&format!(" {p} --> {q}\n"));
        }
        let mut prev = q;
        for s in steps.iter().skip(std::mem::take(&mut skip)) {
            n += 1;
            let id = format!("s{n}");
            let mut text = s.name.replace("mcp__", "").replace('_', " ");
            if !s.target.is_empty() {
                text.push_str(&format!("<br/>{}", s.target));
            }
            if s.times > 1 {
                text.push_str(&format!(" ×{}", s.times));
            }
            out.push_str(&format!(
                " {id}[\"{text}\"]:::{}\n {prev} --> {id}\n",
                if s.failed { "failed" } else { kind(&s.name) }
            ));
            prev = id;
        }
        last = Some(prev);
    }
    out.push_str(" classDef ask fill:#343d63,stroke:#9db0ff,color:#eef1fa\n classDef step fill:#262b36,stroke:#5a657f\n classDef change fill:#1f3a35,stroke:#4fb3a3\n classDef shell fill:#35301f,stroke:#c9a86a\n classDef web fill:#22303f,stroke:#5f9ecb\n classDef failed fill:#3d2329,stroke:#d0737f\n");
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_the_steps_taken() {
        let m = |role, content| Message { role, content };
        let d = diagram(&[
            m("user", "fix the \"bug\" [now]"),
            m("assistant", "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>"),
            m("tool", "<tool_result name=\"read_file\" status=\"ok\">\nx\n</tool_result>"),
            m("assistant", "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>"),
            m("tool", "<tool_result name=\"edit_file\" status=\"error\">\nno\n</tool_result>"),
        ])
        .unwrap();
        assert!(
            d.contains("read file<br/>a.rs") && d.contains(":::failed") && d.contains("fix the 'bug' (now)"),
            "{d}"
        );
        assert!(crate::mermaid::render_blocking(&d).is_ok(), "{d}");
        assert!(diagram(&[m("user", "hi"), m("assistant", "hello")]).is_none());
    }
}
