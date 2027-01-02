//! Nightperch memory engine.
//!
//! Design goals: *lossless* and *budget-exact*.
//!  * Every message is stored forever in an append-only log (SQLite), with a
//!    full-text index (FTS5/BM25) and a hashed n-gram vector for semantic-ish recall.
//!  * Every turn, the context window is assembled from tiers, in priority order:
//!      1. system prompt + tool contract
//!      2. durable facts (global / workspace / conversation)
//!      3. rolling summary of everything that scrolled out of the window
//!      4. the newest messages, verbatim, as many as fit
//!      5. hybrid-retrieved older snippets (BM25 + cosine, fused with RRF),
//!         including sibling chats of the same workspace
//!  * Old turns are compacted into the rolling summary in the background, but
//!    never deleted – recall can always pull the exact original text back.
use crate::llm::ChatMsg;
use crate::store::{Conversation, Msg, Store, Workspace};
use regex::Regex;
use std::collections::HashMap;

pub const DIM: usize = 512;

pub fn tok(s: &str) -> usize {
    (s.chars().count() as f32 / 3.4).ceil() as usize + 4
}

fn fnv(s: &str, seed: u64) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ seed;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
fn words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}
const STOP: &[&str] = &[
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "it", "this", "that", "with", "as", "at", "by",
    "be", "are", "was", "i", "you", "we", "my", "me", "do", "does", "what", "how", "can", "could", "please",
];

/// Signed feature-hashing embedding of unigrams, bigrams and char trigrams.
pub fn embed(text: &str) -> Vec<f32> {
    let mut v = vec![0f32; DIM];
    let ws = words(text);
    let add = |f: &str, w: f32, v: &mut Vec<f32>| {
        let h = fnv(f, 7);
        let i = (h % DIM as u64) as usize;
        let sign = if (h >> 40) & 1 == 0 { 1.0 } else { -1.0 };
        v[i] += sign * w;
    };
    for (i, w) in ws.iter().enumerate() {
        if STOP.contains(&w.as_str()) {
            continue;
        }
        add(w, 1.0, &mut v);
        if i + 1 < ws.len() {
            add(&format!("{w} {}", ws[i + 1]), 0.6, &mut v);
        }
        let cs: Vec<char> = w.chars().collect();
        if cs.len() >= 5 {
            for k in 0..cs.len() - 2 {
                let g: String = cs[k..k + 3].iter().collect();
                add(&format!("#{g}"), 0.25, &mut v);
            }
        }
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
    v
}
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
pub fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}
pub fn from_blob(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

pub fn fts_query(q: &str) -> String {
    let mut seen = std::collections::HashSet::new();
    let ws: Vec<String> = words(q)
        .into_iter()
        .filter(|w| w.len() > 1 && !STOP.contains(&w.as_str()) && seen.insert(w.clone()))
        .take(24)
        .collect();
    ws.iter().map(|w| format!("\"{w}\"")).collect::<Vec<_>>().join(" OR ")
}

#[derive(Clone, Debug)]
pub struct Compaction {
    pub prev_summary: String,
    pub chunk: String,
    pub upto: i64,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub budget: usize,
    pub sys_tok: usize,
    pub facts: Vec<String>,
    pub facts_tok: usize,
    pub summary_tok: usize,
    pub recent_tok: usize,
    pub recent_count: usize,
    pub total_msgs: usize,
    /// how many older messages were brought back
    pub retrieved: usize,
    pub retrieved_tok: usize,
    pub compaction: Option<Compaction>,
    /// which squeeze schedule was needed (0 = none) and the verbatim size of the whole conversation, for the "effective context" readout
    pub squeeze: usize,
    pub orig_tok: usize,
    /// verbatim size of the messages that are in the live window (before squeezing)
    pub window_orig_tok: usize,
}
impl Report {
    pub fn used(&self) -> usize {
        self.sys_tok + self.facts_tok + self.summary_tok + self.recent_tok + self.retrieved_tok
    }
}

fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max * 2 / 3).collect();
    let tail: String = s.chars().rev().take(max / 3).collect::<Vec<_>>().into_iter().rev().collect();
    format!("{head}\n…[trimmed {} chars; full text remains in memory]…\n{tail}", s.chars().count() - max)
}

const RECALL_HEAD: &str = "[Recalled from earlier memory, may be relevant]";

pub fn build(
    store: &Store,
    conv: &Conversation,
    ws: Option<&Workspace>,
    base_system: &str,
    ctx: usize,
    gen: usize,
    siblings: &[Conversation],
) -> (Vec<ChatMsg>, Report) {
    let msgs = store.messages(&conv.id);
    let mut rep = Report { budget: ctx.saturating_sub(gen), total_msgs: msgs.len(), ..Default::default() };
    rep.sys_tok = tok(base_system);

    // tier 2: durable facts
    let facts = store.facts_for(ws.map(|w| w.id.as_str()), &conv.id);
    let mut facts_txt = String::new();
    for f in facts.iter().rev() {
        let line = format!("- {}\n", f.text);
        if tok(&facts_txt) + tok(&line) > rep.budget / 5 {
            break;
        }
        facts_txt.insert_str(0, &line);
        rep.facts.insert(0, f.text.clone());
    }
    rep.facts_tok = if facts_txt.is_empty() { 0 } else { tok(&facts_txt) };

    // tier 3: rolling summary
    let summary_txt = conv.summary.trim().to_string();
    rep.summary_tok = if summary_txt.is_empty() { 0 } else { tok(&summary_txt) };

    let avail = rep.budget.saturating_sub(rep.sys_tok + rep.facts_tok + rep.summary_tok + 64);
    // ---- stable epochs: squeeze levels and the window start only change when the prompt would overflow, so
    // consecutive prompts share a long identical prefix and the model server's KV (prompt) cache keeps hitting.
    let n = msgs.len();
    // older than this cannot fit the window anyway; a bigger window reaches further back
    let base = n.saturating_sub((rep.budget / 100).max(600));
    let raw: Vec<(String, String)> = msgs[base..].iter().map(|m| (m.role.clone(), m.content.clone())).collect();
    rep.orig_tok = msgs.iter().map(|m| tok(&m.content)).sum();
    // recalled memory rides only on the newest real user message; older ones drop it (the divergence stays at the tail, so the cached prefix survives)
    let newest_user = (0..n).rev().find(|&i| msgs[i].role == "user");
    let rcs: Vec<Option<String>> = (0..n)
        .map(|i| if Some(i) == newest_user && i >= base { store.kv_get(&format!("rc:{}", msgs[i].id)) } else { None })
        .collect();
    let render = |k: usize, anchor: usize| -> (Vec<String>, Vec<usize>) {
        let sched = crate::squeeze::SCHEDULES[k];
        let texts = crate::squeeze::transcript_anchored(&raw, base, anchor, sched);
        let costs = (0..n)
            .map(|i| {
                if i < base {
                    1_000_000
                } else {
                    let mut c = tok(&texts[i - base]);
                    if let Some(r) = &rcs[i] {
                        c += tok(r) + 8;
                    }
                    c
                }
            })
            .collect();
        (texts, costs)
    };
    let ek = format!("ep:{}", conv.id);
    let stored: Option<(usize, usize, i64)> = store
        .kv_get(&ek)
        .and_then(|v| {
            let p: Vec<&str> = v.split(',').collect();
            Some((p.first()?.parse().ok()?, p.get(1)?.parse().ok()?, p.get(2)?.parse().ok()?))
        })
        .filter(|(k, a, _)| *k < crate::squeeze::SCHEDULES.len() && *a <= n);
    // trimming chosen for a smaller window (another model, say) is dropped once everything fits with
    // room to spare: otherwise old results stay cut down in a window that is nearly empty
    let stored = stored.filter(|(k, _, sid)| {
        let trimmed = *k > 0 || msgs.first().is_some_and(|m| m.id < *sid);
        !(trimmed && base == 0 && rep.orig_tok <= avail / 2)
    });
    let recent_cap = (avail as f32 * 0.84) as usize;
    let mut chosen: Option<(usize, Vec<String>, Vec<usize>, usize)> = None;
    if let Some((k, a, sid)) = stored {
        let start = msgs.iter().position(|m| m.id >= sid).unwrap_or(n);
        if start < n {
            let (t, c) = render(k, a);
            let u: usize = c[start..].iter().sum();
            if u <= if start == 0 { avail } else { (avail as f32 * 0.92) as usize } {
                chosen = Some((k, t, c, start));
            }
        }
    }
    let (k, texts, costs, start) = match chosen {
        Some(x) => x,
        None => {
            // a new epoch: lightest squeeze that leaves ~20% headroom, so the next several turns reuse it unchanged
            let mut found = None;
            for k in 0..crate::squeeze::SCHEDULES.len() {
                let (t, c) = render(k, n);
                if c.iter().sum::<usize>() as f32 <= avail as f32 * 0.72 {
                    found = Some((k, t, c));
                    break;
                }
            }
            let (k, t, c) = found.unwrap_or_else(|| {
                let last = crate::squeeze::SCHEDULES.len() - 1;
                let (t, c) = render(last, n);
                (last, t, c)
            });
            let cap = if c.iter().sum::<usize>() as f32 <= avail as f32 * 0.72 {
                usize::MAX
            } else {
                (recent_cap as f32 * 0.74) as usize
            };
            let mut start = n;
            let mut used = 0;
            while start > 0 {
                let cc = c[start - 1];
                if used + cc > cap && start < n {
                    break;
                }
                used += cc;
                start -= 1;
            }
            // never begin the window on an orphaned assistant/tool reply if we can help it
            let cut = start;
            while start < n.saturating_sub(1) && msgs[start].role != "user" {
                start += 1;
            }
            // in the middle of a tool loop there is no later request: keep the recent steps instead
            if msgs.get(start).is_some_and(|m| m.role != "user") {
                start = cut;
            }
            if n > 0 {
                store.kv_set(&ek, &format!("{k},{n},{}", msgs[start.min(n - 1)].id));
            }
            (k, t, c, start)
        }
    };
    rep.squeeze = k;
    let anchor = stored.filter(|_| true).map(|s| s.1).unwrap_or(n);
    let _ = anchor;
    let used: usize = costs[start..].iter().sum();
    rep.recent_tok = used;
    rep.window_orig_tok = msgs[start..].iter().map(|m| tok(&m.content)).sum();
    rep.recent_count = n - start;
    let oldest_recent = msgs.get(start).map(|m| m.id).unwrap_or(i64::MAX);
    // the final real user message is where recalled memory is attached (stable position; stored so later turns repeat it exactly)
    let last_user = (start..n).rev().find(|&i| msgs[i].role == "user");
    let mut chat: Vec<ChatMsg> = vec![ChatMsg { role: "user".into(), content: String::new() }; base];
    let (_epoch_k, _epoch_anchor) = store
        .kv_get(&ek)
        .and_then(|v| {
            let p: Vec<&str> = v.split(',').collect();
            Some((p.first()?.parse::<usize>().ok()?, p.get(1)?.parse::<usize>().ok()?))
        })
        .unwrap_or((k, n));
    for (j, (m, t)) in msgs[base..].iter().zip(texts).enumerate() {
        let i = base + j;
        let mut content = t;
        if let Some(r) = &rcs[i] {
            content.push_str(&format!("\n\n{RECALL_HEAD}\n{r}"));
        }
        chat.push(ChatMsg { role: if m.role == "tool" { "user".into() } else { m.role.clone() }, content });
    }

    // tier 5: hybrid retrieval over what scrolled out + sibling chats in the workspace
    let mut retrieved_txt = String::new();
    let ret_budget = avail.saturating_sub(used).min((avail as f32 * 0.22).min(420.0) as usize);
    let has_older = start > 0 || ws.is_some();
    let already = last_user.map(|i| rcs[i].is_some()).unwrap_or(true);
    if has_older && ret_budget > 80 && !already {
        let last_user = msgs.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone()).unwrap_or_default();
        let prev_user =
            msgs.iter().rev().filter(|m| m.role == "user").nth(1).map(|m| m.content.clone()).unwrap_or_default();
        let last_user_raw = last_user.clone();
        let query = if last_user.chars().count() < 60 { format!("{prev_user} {last_user}") } else { last_user };
        let mut scope = vec![conv.id.clone()];
        if let Some(w) = ws {
            for s in siblings {
                if s.ws_id.as_deref() == Some(&w.id) && s.id != conv.id {
                    scope.push(s.id.clone());
                }
            }
        }
        let own = conv.id.clone();
        let ok = |id: i64, store: &Store| -> Option<Msg> {
            let m = store.message_by_id(id)?;
            if m.conv_id == own && m.id >= oldest_recent {
                return None;
            }
            Some(m)
        };
        let mut score: HashMap<i64, f32> = HashMap::new();
        for (rank, (id, _)) in store.fts_search(&query, &scope, i64::MAX, 40).into_iter().enumerate() {
            *score.entry(id).or_default() += 1.0 / (60.0 + rank as f32);
        }
        let qv = embed(&query);
        let sims: Vec<(i64, f32)> = store
            .embeddings(&scope, i64::MAX)
            .into_iter()
            .map(|(id, e)| (id, cosine(&qv, &e)))
            .filter(|(_, s)| *s > 0.12)
            .collect();
        let sims = dedup_top(store, sims, 40);
        for (rank, (id, _)) in sims.into_iter().enumerate() {
            *score.entry(id).or_default() += 1.0 / (60.0 + rank as f32);
        }
        // semantic ranking from the neural index (weighted higher: it bridges paraphrases)
        let nq = if last_user_raw.chars().count() >= 12 { last_user_raw.clone() } else { query.clone() };
        if let Some(qn) = crate::neural::embed_query(&nq) {
            let ns: Vec<(i64, f32)> = store
                .nvecs(&scope)
                .into_iter()
                .map(|(id, e)| (id, cosine(&qn, &e)))
                .filter(|(_, s)| *s > 0.40)
                .collect();
            let ns = dedup_top(store, ns, 48);
            for (rank, (id, _)) in ns.into_iter().enumerate() {
                *score.entry(id).or_default() += 2.0 / (60.0 + rank as f32);
            }
        }
        let mut seen_sig: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut ranked: Vec<(i64, f32)> = score.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for (id, _) in ranked {
            let Some(m) = ok(id, store) else { continue };
            if m.role == "tool" && m.content.len() > 1500 {
                continue;
            }
            let from_chat = if m.conv_id != conv.id {
                siblings.iter().find(|s| s.id == m.conv_id).map(|s| s.title.clone())
            } else {
                None
            };
            // near-duplicate turns (same template, different numbers) take one slot, not ten
            let sig: String = m
                .content
                .chars()
                .filter(|c| !c.is_ascii_digit() && !c.is_whitespace() && *c != '#' && *c != '(' && *c != ')')
                .take(70)
                .collect::<String>()
                .to_lowercase();
            if sig.len() >= 40 && !seen_sig.insert(sig) {
                continue;
            }
            let text = clip(crate::attach::typed(&m.content), 420);
            let line = match &from_chat {
                Some(t) => format!("• [{} in “{}”] {}\n", m.role, t, text),
                None => format!("• [earlier {} #{}] {}\n", m.role, m.id, text),
            };
            if tok(&retrieved_txt) + tok(&line) > ret_budget {
                continue;
            }
            retrieved_txt.push_str(&line);
            rep.retrieved += 1;
        }
        rep.retrieved_tok = if retrieved_txt.is_empty() { 0 } else { tok(&retrieved_txt) };
    }

    // compaction plan: out-of-window, not-yet-summarized messages
    let pending: Vec<&Msg> = msgs[..start].iter().filter(|m| m.id > conv.summarized_upto).collect();
    let pending_tok: usize = pending.iter().map(|m| tok(&m.content).min(400)).sum();
    if pending.len() >= 4 && pending_tok > 500 {
        let chunk = pending
            .iter()
            .map(|m| format!("{}: {}", m.role, crate::squeeze::message(&m.role, &m.content, 2)))
            .collect::<Vec<_>>()
            .join("\n");
        rep.compaction =
            Some(Compaction { prev_summary: conv.summary.clone(), chunk, upto: pending.last().unwrap().id });
    }

    // assemble
    let mut sys = base_system.to_string();
    if !facts_txt.is_empty() {
        sys.push_str(&format!("\n\n## Things you durably know (user/workspace memory)\n{facts_txt}"));
    }
    if !summary_txt.is_empty() {
        sys.push_str(&format!("\n\n## Summary of the earlier part of this conversation\n{summary_txt}"));
    }
    let mut out = vec![ChatMsg { role: "system".into(), content: sys }];
    if !retrieved_txt.is_empty() {
        if let Some(i) = last_user {
            let id = msgs[i].id;
            store.kv_set(&format!("rc:{id}"), &retrieved_txt);
            chat[i].content.push_str(&format!("\n\n{RECALL_HEAD}\n{retrieved_txt}"));
        }
    }
    let mut window: Vec<ChatMsg> = chat.into_iter().skip(start).collect();
    // the model must always see what it was asked, even when its own tool work fills the window
    if !msgs[start..].iter().any(|m| m.role == "user") {
        if let Some(m) = msgs[..start].iter().rev().find(|m| m.role == "user") {
            window.insert(0, ChatMsg { role: "user".into(), content: clip(&m.content, 4000) });
        }
    }
    // and it must fit: shorten the longest messages until it does
    let room = avail.saturating_sub(rep.retrieved_tok);
    let mut total: usize = window.iter().map(|m| tok(&m.content)).sum();
    for _ in 0..64 {
        if total <= room {
            break;
        }
        let Some(m) = window
            .iter_mut()
            .filter(|m| !m.content.contains('\u{E000}') && m.content.len() > 1200)
            .max_by_key(|m| m.content.len())
        else {
            break;
        };
        let before = tok(&m.content);
        m.content = crate::squeeze::mask(&m.content, (m.content.chars().count() / 2).max(600));
        let after = tok(&m.content);
        if after >= before {
            break;
        }
        total -= before - after;
        rep.recent_tok = rep.recent_tok.saturating_sub(before - after);
    }
    out.extend(window);
    // merge consecutive same-role messages (some chat templates reject them)
    let mut merged: Vec<ChatMsg> = vec![];
    for m in out {
        if let Some(l) = merged.last_mut() {
            if l.role == m.role && m.role != "system" {
                l.content.push_str("\n\n");
                l.content.push_str(&m.content);
                continue;
            }
        }
        merged.push(m);
    }
    (merged, rep)
}

/// Model-free fallback summary used when no LLM is available for compaction: keeps the lines that carry facts.
/// What the user asked for (instructions, constraints, values) is pinned and never trimmed; repetitive lines collapse.
pub fn extractive_summary(prev: &str, chunk: &str) -> String {
    let mut pinned: Vec<String> = vec![];
    let mut rest: Vec<String> = vec![];
    let (mut in_pin, mut in_rest) = (false, false);
    for l in prev.lines().filter(|l| !l.trim().is_empty()) {
        if l.starts_with("## Pinned") {
            in_pin = true;
            in_rest = false;
            continue;
        }
        if l.starts_with("## Timeline") {
            in_rest = true;
            in_pin = false;
            continue;
        }
        if in_pin {
            pinned.push(l.to_string());
        } else {
            rest.push(l.to_string());
        }
        let _ = in_rest;
    }
    for l in chunk.lines() {
        let l = l.trim();
        if l.len() < 12 {
            continue;
        }
        let (who, body) = l.split_once(": ").unwrap_or(("", l));
        if who != "user" && who != "assistant" {
            continue;
        }
        let d = crate::squeeze::distil(body, if who == "user" { 260 } else { 200 }).replace('\n', " ");
        let line = format!("- {who}: {d}");
        if who == "user" && crate::squeeze::fact_score(body) >= 1.8 {
            if !pinned.contains(&line) {
                pinned.push(line);
            }
        } else {
            rest.push(line);
        }
    }
    // collapse same-template lines (only the numbers differ): keep the newest
    let sig = |l: &str| -> String {
        l.chars().filter(|c| !c.is_ascii_digit() && !c.is_whitespace()).take(60).collect::<String>().to_lowercase()
    };
    let mut seen = std::collections::HashSet::new();
    let mut dedup: Vec<String> = rest.into_iter().rev().filter(|l| seen.insert(sig(l))).collect();
    dedup.reverse();
    while pinned.iter().map(|l| l.len()).sum::<usize>() > 1800 && pinned.len() > 4 {
        pinned.remove(pinned.len() / 2);
    }
    while dedup.iter().map(|l| l.len()).sum::<usize>() > 2600 && dedup.len() > 6 {
        dedup.remove(0);
    }
    let mut out = String::new();
    if !pinned.is_empty() {
        out.push_str("## Pinned (what the user asked for)\n");
        out.push_str(&pinned.join("\n"));
        out.push('\n');
    }
    out.push_str("## Timeline\n");
    out.push_str(&dedup.join("\n"));
    out
}

/// Pull obviously durable statements out of a user message.
pub fn extract_facts(text: &str) -> Vec<String> {
    let mut out = vec![];
    let pats: &[(&str, &str)] = &[
        (r"(?i)\bremember(?: that)?[:,]?\s+(.{4,240})", ""),
        (r"(?i)\bmy name is\s+([A-Za-z][A-Za-z' -]{1,40})", "The user's name is "),
        (r"(?i)\bcall me\s+([A-Za-z][A-Za-z' -]{1,30})", "The user wants to be called "),
        (r"(?i)\bi (?:really )?(prefer|always use|never use|don't like|do not like|hate)\s+(.{3,160})", ""),
        (r"(?i)\bi(?:'m| am) (?:a|an)\s+(.{3,80})", "The user is a "),
        (r"(?i)\bi work (?:at|for|on)\s+(.{3,80})", "The user works on/at "),
    ];
    for s in text.split(['\n', '.', '!']) {
        for (p, prefix) in pats {
            if let Some(c) = Regex::new(p).unwrap().captures(s) {
                let f = if p.contains("prefer") {
                    format!("The user {} {}", c[1].to_lowercase(), c[2].trim())
                } else {
                    format!("{prefix}{}", c[1].trim())
                };
                let f = f.trim_end_matches([',', ';']).to_string();
                if !out.contains(&f) {
                    out.push(f);
                }
            }
        }
    }
    out
}

/// Hybrid (BM25 + cosine, RRF-fused) search across a scope; used by the Memory screen.
fn dsig(t: &str) -> String {
    t.chars()
        .filter(|c| !c.is_ascii_digit() && !c.is_whitespace() && *c != '#' && *c != '(' && *c != ')')
        .take(70)
        .collect::<String>()
        .to_lowercase()
}

/// Keep only the best-scoring member of each near-duplicate family, then cut to `n`.
fn dedup_top(store: &Store, mut v: Vec<(i64, f32)>, n: usize) -> Vec<(i64, f32)> {
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut seen = std::collections::HashSet::new();
    let mut out = vec![];
    for (id, sc) in v {
        if out.len() >= n {
            break;
        }
        let sig = store.message_by_id(id).map(|m| dsig(&m.content)).unwrap_or_default();
        if sig.len() >= 40 && !seen.insert(sig) {
            continue;
        }
        out.push((id, sc));
    }
    out
}

pub fn hybrid(store: &Store, query: &str, scope: &[String], limit: usize) -> Vec<i64> {
    let mut score: HashMap<i64, f32> = HashMap::new();
    for (rank, (id, _)) in store.fts_search(query, scope, i64::MAX, 50).into_iter().enumerate() {
        *score.entry(id).or_default() += 1.0 / (60.0 + rank as f32);
    }
    let qv = embed(query);
    let mut sims: Vec<(i64, f32)> = store
        .embeddings(scope, i64::MAX)
        .into_iter()
        .map(|(id, e)| (id, cosine(&qv, &e)))
        .filter(|(_, s)| *s > 0.15)
        .collect();
    sims.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (rank, (id, _)) in sims.into_iter().take(50).enumerate() {
        *score.entry(id).or_default() += 1.0 / (60.0 + rank as f32);
    }
    if let Some(qn) = crate::neural::embed_query(query) {
        let ns: Vec<(i64, f32)> =
            store.nvecs(scope).into_iter().map(|(id, e)| (id, cosine(&qn, &e))).filter(|(_, s)| *s > 0.40).collect();
        let ns = dedup_top(store, ns, 50);
        for (rank, (id, _)) in ns.into_iter().enumerate() {
            *score.entry(id).or_default() += 2.0 / (60.0 + rank as f32);
        }
    }
    let mut r: Vec<(i64, f32)> = score.into_iter().collect();
    r.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    r.into_iter().take(limit).map(|x| x.0).collect()
}

#[cfg(test)]
mod window_tests {
    use super::*;

    #[test]
    fn trimming_for_a_small_window_is_dropped_in_a_large_one() {
        let db = std::env::temp_dir().join(format!("np-window-{}.db", crate::data::new_id()));
        let store = Store::open_at(&db).unwrap();
        let conv = store.new_conversation(None);
        for i in 0..40 {
            store.add_message(&conv.id, "user", &format!("step {i}"));
            let output: String = (0..200).map(|j| format!("file{i}_{j}.rs: value {} of run {i}\n", i * 977 + j * 31)).collect();
            store.add_message(&conv.id, "tool", &output);
        }
        let (_, small) = build(&store, &conv, None, "system", 12_000, 1_000, &[]);
        assert!(small.squeeze > 0 || small.recent_count < 80);
        let (_, large) = build(&store, &conv, None, "system", 1_000_000, 8_000, &[]);
        assert_eq!((large.squeeze, large.recent_count, large.facts_tok), (0, 80, 0));
        drop(store);
        for end in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{}{end}", db.display()));
        }
    }
}
