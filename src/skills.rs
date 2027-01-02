//! Native skills: reusable procedures the AI (or the user) saves and the AI reuses on the fly.
use crate::memory;
use crate::store::{Skill, Store};
use regex::Regex;
use serde_json::Value;

pub fn normalize_name(n: &str) -> String {
    let s: String = n.trim().to_lowercase().chars().map(|c| if c.is_alphanumeric() { c } else { '-' }).collect();
    let s = Regex::new(r"-+").unwrap().replace_all(&s, "-").trim_matches('-').to_string();
    s.chars().take(48).collect()
}

/// Skills whose name is mentioned, or whose description/instructions are close to the request.
pub fn relevant(skills: &[Skill], query: &str) -> Vec<Skill> {
    let q = query.to_lowercase();
    let qv = memory::embed(query);
    let mut scored: Vec<(f32, &Skill)> = skills
        .iter()
        .filter(|s| s.enabled)
        .map(|s| {
            let named = q.contains(&s.name.to_lowercase()) || q.contains(&s.name.replace('-', " "));
            let sim = memory::cosine(&qv, &memory::embed(&format!("{} {}", s.name.replace('-', " "), s.description)));
            (if named { 1.0 } else { sim }, s)
        })
        .filter(|(sc, _)| *sc > 0.30)
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    scored.into_iter().take(2).map(|(_, s)| s.clone()).collect()
}

static OUTSIDE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether skills kept by other coding agents are offered too.
pub fn set_outside(on: bool) {
    OUTSIDE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The SKILL.md folders other coding agents keep in the user's home, read in place and never changed.
pub fn outside() -> Vec<Skill> {
    if !OUTSIDE.load(std::sync::atomic::Ordering::Relaxed) {
        return vec![];
    }
    let Some(home) = dirs::home_dir() else { return vec![] };
    let mut found: Vec<Skill> = [".claude", ".codex", ".agents", ".config/opencode"]
        .iter()
        .filter_map(|app| std::fs::read_dir(home.join(app).join("skills")).ok().map(|d| (app, d)))
        .flat_map(|(app, dir)| {
            dir.flatten().filter_map(move |e| {
                let text = std::fs::read_to_string(e.path().join("SKILL.md")).ok()?;
                let mut k = parse_skill_file(&text, &e.file_name().to_string_lossy())?;
                k.source = app.trim_start_matches('.').to_string();
                Some(k)
            })
        })
        .collect();
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found.dedup_by(|a, b| a.name.eq_ignore_ascii_case(&b.name));
    found
}

fn parse_skill_file(text: &str, folder: &str) -> Option<Skill> {
    let text = text.replace("\r\n", "\n");
    let (head, body) = match text.strip_prefix("---\n").and_then(|r| r.split_once("\n---")) {
        Some((h, b)) => (h, b),
        None => ("", text.as_str()),
    };
    let field = |name: &str| {
        head.lines()
            .find_map(|l| l.strip_prefix(name).and_then(|r| r.strip_prefix(':')))
            .map(|v| v.trim().trim_matches(['"', '\'']).to_string())
            .filter(|v| !v.is_empty() && v != ">" && v != "|")
    };
    let name = field("name").unwrap_or_else(|| folder.to_string());
    let body = body.trim();
    if body.is_empty() {
        return None;
    }
    let description = field("description")
        .unwrap_or_else(|| body.lines().find(|l| !l.starts_with('#') && !l.trim().is_empty()).unwrap_or("").into());
    Some(Skill {
        id: format!("outside:{name}"),
        name,
        description: description.chars().take(300).collect(),
        instructions: body.chars().take(12_000).collect(),
        scope: "global".into(),
        source: String::new(),
        uses: 0,
        enabled: true,
    })
}

pub fn wants_skill(msg: &str) -> bool {
    let m = msg.to_lowercase();
    Regex::new(r"(turn|make|save|convert|create|capture|store|remember).{0,40}\bskill\b|\bskill\b.{0,20}(from|of) (this|that|it|what)").unwrap().is_match(&m)
}

/// Compact trail of what happened lately, so even a small model can distill a skill faithfully.
pub fn trail(msgs: &[crate::store::Msg]) -> String {
    let mut out = String::new();
    let recent: Vec<_> = msgs.iter().rev().take(24).collect::<Vec<_>>().into_iter().rev().collect();
    for m in recent {
        let t: String = m.content.chars().take(if m.role == "tool" { 280 } else { 700 }).collect();
        out.push_str(&format!("[{}] {}\n", m.role, t));
    }
    out
}

pub fn creation_directive(trail: &str) -> String {
    format!("\n\n## SKILL CREATION MODE (the user asked to save what just worked as a reusable skill)\nBelow is the recent transcript. Distil it into ONE reusable skill and call the skill_create tool NOW (do not ask questions first).\n- name: short kebab-case\n- description: one line saying WHEN to use it\n- instructions: markdown with sections 'When to use', 'Steps' (numbered; exact commands/tool calls; use <placeholders> for task-specific values), 'Verify', 'Pitfalls' (include anything that failed or needed correcting in the transcript)\nAfter the tool result, confirm in one short sentence.\n\nTranscript:\n{trail}")
}

pub fn extraction_prompt(trail: &str) -> String {
    format!("Distil the transcript into a reusable skill. Reply with ONLY a JSON object: {{\"name\":\"kebab-case\",\"description\":\"one line: when to use\",\"instructions\":\"markdown: When to use / Steps (numbered, exact commands, <placeholders>) / Verify / Pitfalls\"}}\n\nTranscript:\n{trail}")
}

pub fn parse_json_skill(text: &str) -> Option<(String, String, String)> {
    let a = text.find('{')?;
    let b = text.rfind('}')?;
    let v: Value = serde_json::from_str(&text[a..=b]).ok()?;
    let (n, d, i) = (
        normalize_name(v["name"].as_str()?),
        v["description"].as_str()?.to_string(),
        v["instructions"].as_str()?.to_string(),
    );
    (!n.is_empty() && d.len() > 7 && i.len() > 29).then_some((n, d, i))
}

/// Import a SKILL.md style file: optional `---` frontmatter with name/description.
pub fn parse_markdown(text: &str, fallback_name: &str) -> (String, String, String) {
    let (mut name, mut desc, mut body) = (fallback_name.to_string(), String::new(), text.to_string());
    if let Some(rest) = text.strip_prefix("---") {
        if let Some(end) = rest.find("\n---") {
            for l in rest[..end].lines() {
                if let Some((k, v)) = l.split_once(':') {
                    match k.trim() {
                        "name" => name = v.trim().trim_matches('"').into(),
                        "description" => desc = v.trim().trim_matches('"').into(),
                        _ => {}
                    }
                }
            }
            body = rest[end + 4..].trim().to_string();
        }
    }
    if desc.is_empty() {
        desc = body
            .lines()
            .find(|l| !l.trim().is_empty() && !l.starts_with('#'))
            .unwrap_or("Imported skill")
            .chars()
            .take(140)
            .collect();
    }
    (normalize_name(&name), desc, body)
}

pub fn save_ai(store: &Store, ws: Option<&str>, n: &str, d: &str, i: &str) -> bool {
    store.upsert_skill(n, d, i, ws.unwrap_or("global"), "ai")
}
