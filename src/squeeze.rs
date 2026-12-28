//! Context squeezing: shrink older messages by age so a small context window holds 2-3x more history.
//!
//! Research basis: for agent transcripts, masking old tool observations matches LLM summarisation at a
//! fraction of the cost (Lindenbauer et al., "The Complexity Trap", 2025), while token-level pruning
//! (LLMLingua-style) breaks code and commands. So this works on whole lines and blocks, never on tokens:
//!   0. normalise: strip ANSI/progress noise, fold repeated lines, collapse blank runs, dedupe repeats
//!   1. mask old tool output down to its head and tail
//!   2. fold big code blocks in old assistant turns to a few lines
//!   3. squeeze old prose to the sentences that carry facts (numbers, paths, identifiers, decisions)
//!
//! The most recent messages are never touched, user messages are squeezed last and least, and every
//! original stays in the memory database (the omitted-marker says so), so recall can bring it back.

/// How hard a message is squeezed: 0 = verbatim (normalised), 3 = oldest/densest.
pub type Level = u8;

/// Age thresholds (in messages from the newest) at which messages step up to levels 1, 2 and 3.
/// Ordered from lightest to heaviest; the builder picks the lightest that fits.
pub const SCHEDULES: [(usize, usize, usize); 6] = [
    (usize::MAX, usize::MAX, usize::MAX), // nothing
    (12, usize::MAX, usize::MAX),
    (8, 24, usize::MAX),
    (6, 14, 36),
    (4, 9, 20),
    (3, 6, 12),
];

pub fn level_for(age: usize, sched: (usize, usize, usize)) -> Level {
    if age >= sched.2 {
        3
    } else if age >= sched.1 {
        2
    } else if age >= sched.0 {
        1
    } else {
        0
    }
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\u{1b}' {
            if it.peek() == Some(&'[') {
                it.next();
                for d in it.by_ref() {
                    if d.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

/// Lossless-ish clean-up applied at every level.
pub fn normalise(s: &str) -> String {
    let s = strip_ansi(s).replace("\r\n", "\n");
    // carriage-return progress bars: keep only the final state of each line
    let mut lines: Vec<String> = vec![];
    for l in s.split('\n') {
        let l = l.rsplit('\r').next().unwrap_or(l).trim_end();
        lines.push(l.to_string());
    }
    // fold runs of identical lines, collapse blank runs
    let mut out: Vec<String> = vec![];
    let mut i = 0;
    while i < lines.len() {
        let mut j = i + 1;
        while j < lines.len() && lines[j] == lines[i] {
            j += 1;
        }
        let n = j - i;
        if lines[i].trim().is_empty() {
            if out.last().map(|l: &String| !l.is_empty()).unwrap_or(false) {
                out.push(String::new());
            }
        } else if n >= 3 {
            out.push(format!("{}  (×{n})", lines[i]));
        } else {
            for _ in 0..n {
                out.push(lines[i].clone());
            }
        }
        i = j;
    }
    while out.last().map(|l| l.is_empty()).unwrap_or(false) {
        out.pop();
    }
    out.join("\n")
}

fn chars(s: &str) -> usize {
    s.chars().count()
}

/// Keep the first and last lines of `s` within roughly `max` chars, noting what was left out.
pub fn mask(s: &str, max: usize) -> String {
    if chars(s) <= max {
        return s.to_string();
    }
    let lines: Vec<&str> = s.lines().collect();
    if lines.len() <= 3 {
        // one huge line: cut by characters
        let head: String = s.chars().take(max * 2 / 3).collect();
        let tail: String = s.chars().rev().take(max / 3).collect::<Vec<_>>().into_iter().rev().collect();
        return format!("{head} …[{} chars omitted; full text in memory]… {tail}", chars(s) - max);
    }
    let (mut head, mut tail): (Vec<&str>, Vec<&str>) = (vec![], vec![]);
    let (mut hu, mut tu) = (0usize, 0usize);
    let (hb, tb) = (max * 60 / 100, max * 40 / 100);
    let (mut hi, mut ti) = (0usize, lines.len());
    while hi < ti {
        let l = lines[hi];
        if hu + chars(l) + 1 > hb && !head.is_empty() {
            break;
        }
        hu += chars(l) + 1;
        head.push(l);
        hi += 1;
    }
    while ti > hi {
        let l = lines[ti - 1];
        if tu + chars(l) + 1 > tb && !tail.is_empty() {
            break;
        }
        tu += chars(l) + 1;
        tail.push(l);
        ti -= 1;
    }
    tail.reverse();
    let omitted = ti - hi;
    if omitted == 0 {
        return s.to_string();
    }
    // errors and warnings in the omitted middle are what a reader needs most: keep a few
    let key = |l: &str| {
        let low = l.to_lowercase();
        ["error", "fail", "panic", "exception", "traceback", "warning", "fatal", "denied", "not found", "assert"]
            .iter()
            .any(|k| low.contains(k))
    };
    let mut keep_mid: Vec<&str> = lines[hi..ti].iter().copied().filter(|l| key(l)).take(6).collect();
    keep_mid.iter_mut().for_each(|l| {
        if chars(l) > 200 {
            *l = &l[..l.char_indices().nth(200).map(|(i, _)| i).unwrap_or(l.len())];
        }
    });
    if keep_mid.is_empty() {
        format!("{}\n… [{omitted} lines omitted; full output in memory] …\n{}", head.join("\n"), tail.join("\n"))
    } else {
        format!(
            "{}\n… [{} lines omitted; kept the error/warning lines below] …\n{}\n…\n{}",
            head.join("\n"),
            omitted,
            keep_mid.join("\n"),
            tail.join("\n")
        )
    }
}

/// Fold fenced code blocks longer than `keep_head + keep_tail + 2` lines.
fn fold_code(s: &str, keep_head: usize, keep_tail: usize) -> String {
    let mut out = String::new();
    let mut in_block = false;
    let mut block: Vec<&str> = vec![];
    for l in s.split('\n') {
        if l.trim_start().starts_with("```") {
            if in_block {
                if block.len() > keep_head + keep_tail + 2 {
                    for b in &block[..keep_head] {
                        out.push_str(b);
                        out.push('\n');
                    }
                    out.push_str(&format!("… [{} lines of code omitted] …\n", block.len() - keep_head - keep_tail));
                    for b in &block[block.len() - keep_tail..] {
                        out.push_str(b);
                        out.push('\n');
                    }
                } else {
                    for b in &block {
                        out.push_str(b);
                        out.push('\n');
                    }
                }
                block.clear();
                in_block = false;
                out.push_str(l);
                out.push('\n');
            } else {
                in_block = true;
                out.push_str(l);
                out.push('\n');
            }
        } else if in_block {
            block.push(l);
        } else {
            out.push_str(l);
            out.push('\n');
        }
    }
    if in_block {
        for b in &block {
            out.push_str(b);
            out.push('\n');
        }
    }
    out.trim_end().to_string()
}

/// How "factual" a line is: numbers, paths, identifiers, decisions and instructions score high.
pub fn fact_score(l: &str) -> f32 {
    let t = l.trim();
    if t.is_empty() {
        return 0.0;
    }
    let mut s = 0.0;
    let digits = t.chars().filter(|c| c.is_ascii_digit()).count();
    if digits > 0 {
        s += 1.0 + (digits.min(6) as f32) * 0.1;
    }
    if t.contains('/')
        || t.contains('\\')
        || t.contains("::")
        || t.contains('.') && t.split_whitespace().any(|w| w.contains('.') && w.len() > 3 && !w.ends_with('.'))
    {
        s += 1.0;
    }
    if t.contains('`') || t.contains('=') || t.contains("()") || t.contains('_') {
        s += 0.8;
    }
    let low = t.to_lowercase();
    for k in [
        "must",
        "never",
        "always",
        "don't",
        "do not",
        "should",
        "need",
        "decid",
        "chose",
        "because",
        "error",
        "fail",
        "fixed",
        "todo",
        "next",
        "port",
        "version",
        "name",
        "password",
        "path",
        "important",
        "remember",
        "prefer",
        "use ",
    ] {
        if low.contains(k) {
            s += 0.9;
            break;
        }
    }
    if t.starts_with("- ")
        || t.starts_with("* ")
        || t.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) && t.contains(". ")
    {
        s += 0.4;
    }
    s
}

/// Keep the first line and the highest-value lines of prose within `max` chars, in original order.
pub fn distil(s: &str, max: usize) -> String {
    if chars(s) <= max {
        return s.to_string();
    }
    let lines: Vec<&str> = s.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() <= 1 {
        return mask(s, max);
    }
    let mut idx: Vec<usize> = (0..lines.len()).collect();
    // the first line always stays; the last line too (it usually holds the conclusion / question)
    let mut scored: Vec<(usize, f32)> = idx
        .drain(..)
        .map(|i| {
            (
                i,
                fact_score(lines[i])
                    + if i == 0 {
                        100.0
                    } else if i == lines.len() - 1 {
                        50.0
                    } else {
                        0.0
                    },
            )
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep: Vec<usize> = vec![];
    let mut used = 0usize;
    for (i, _) in scored {
        let c = chars(lines[i]).min(max / 2) + 1;
        if used + c > max {
            continue;
        }
        used += c;
        keep.push(i);
    }
    keep.sort();
    let mut out = String::new();
    let mut prev: Option<usize> = None;
    for i in keep {
        if let Some(p) = prev {
            if i > p + 1 {
                out.push_str("…\n");
            }
        }
        let l = lines[i];
        if chars(l) > max / 2 {
            let cut: String = l.chars().take(max / 2).collect();
            out.push_str(&cut);
            out.push('…');
        } else {
            out.push_str(l);
        }
        out.push('\n');
        prev = Some(i);
    }
    let omitted = lines.len() - out.lines().filter(|l| *l != "…").count();
    format!("{}\n[{omitted} lines condensed; original in memory]", out.trim_end())
}

/// Drop pleasantries that carry no information (opening filler, closing offers).
pub fn strip_filler(s: &str) -> String {
    let opens = [
        "sure!",
        "sure,",
        "sure thing",
        "certainly!",
        "certainly,",
        "of course!",
        "of course,",
        "absolutely!",
        "great question",
        "great!",
        "got it!",
        "got it.",
        "okay,",
        "ok,",
        "alright,",
    ];
    let ends =
        ["let me know", "hope this helps", "feel free to", "is there anything else", "happy to help", "don't hesitate"];
    let mut lines: Vec<&str> = s.lines().collect();
    if let Some(f) = lines.first() {
        let low = f.trim().to_lowercase();
        if f.chars().count() < 70 && opens.iter().any(|o| low.starts_with(o)) && lines.len() > 1 {
            lines.remove(0);
        }
    }
    if let Some(l) = lines.last() {
        let low = l.trim().to_lowercase();
        if l.chars().count() < 140 && ends.iter().any(|e| low.contains(e)) && lines.len() > 1 {
            lines.pop();
        }
    }
    lines.join("\n").trim().to_string()
}

/// Squeeze one message. `role` is "user" | "assistant" | "tool".
pub fn message(role: &str, content: &str, level: Level) -> String {
    let n = normalise(content);
    match (role, level) {
        // a fresh file read must reach the model exactly as it is on disk, or edits cannot match
        ("tool", 0) if content.starts_with("<tool_result name=\"read_file\"") => mask(content, 32_000),
        ("tool", 0) => mask(&n, 8000),
        ("tool", 1) => mask(&n, 900),
        ("tool", 2) => mask(&n, 320),
        ("tool", _) => {
            let first = n.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
            let total = n.lines().count();
            let f: String = first.chars().take(110).collect();
            format!("{f} [tool output, {total} lines, original in memory]")
        }
        ("assistant", 0) => n,
        ("assistant", 1) => distil(&fold_code(&strip_filler(&n), 14, 4), 2000),
        ("assistant", 2) => distil(&fold_code(&strip_filler(&n), 5, 2), 450),
        ("assistant", _) => distil(&fold_code(&strip_filler(&n), 2, 1), 220),
        // the user's words carry the constraints: squeeze them last and least
        (_, 0) | (_, 1) => {
            if chars(&n) > 6000 {
                mask(&n, 6000)
            } else {
                n
            }
        }
        (_, 2) => distil(&n, 900),
        (_, _) => distil(&n, 320),
    }
}

/// Level of message `i` when ages are measured from a frozen `anchor` (the message count when the schedule was chosen).
/// Messages added after the anchor stay verbatim, so already-sent history never changes between turns (prompt-cache friendly).
pub fn level_at(i: usize, anchor: usize, sched: (usize, usize, usize)) -> Level {
    if i >= anchor {
        0
    } else {
        level_for(anchor - 1 - i, sched)
    }
}

/// Like `transcript`, but ages are relative to a frozen anchor. `first` is the index of `msgs[0]` in the full history.
pub fn transcript_anchored(
    msgs: &[(String, String)],
    first: usize,
    anchor: usize,
    sched: (usize, usize, usize),
) -> Vec<String> {
    let mut seen: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for (j, (r, c)) in msgs.iter().enumerate() {
        if r == "tool" && c.len() > 200 {
            seen.insert(normalise(c), j);
        }
    }
    msgs.iter()
        .enumerate()
        .map(|(j, (r, c))| {
            let lvl = level_at(first + j, anchor, sched);
            if r == "tool" && c.len() > 200 && lvl > 0 && seen.get(&normalise(c)).map(|&k| k != j).unwrap_or(false) {
                return "[identical to a later tool output; omitted]".to_string();
            }
            message(r, c, lvl)
        })
        .collect()
}
