//! Tool calls in whatever syntax a model was trained on. Small and large models alike tend to
//! answer in their own format, whatever the prompt asks for, so every common one is read here.
//! The plain `<tool_call>{"name":..}</tool_call>` form is left to `tools::parse_calls`.
use crate::tools::{repair_args, KNOWN};
use regex::Regex;
use serde_json::{json, Map, Value};
use std::ops::Range;
use std::sync::LazyLock;

/// A call, and where it sits in the cleaned reply.
pub struct Found { pub name: String, pub args: Value, /// the model finished writing it
    pub closed: bool, pub span: Range<usize> }

macro_rules! re { ($name:ident, $pat:expr) => { static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap()); }; }

/// Where tool syntax can begin. Text from the first of these on is not prose.
const MARKERS: &[&str] = &["<tool_call", "<tool_calls", "<|", "<｜", "[TOOL_CALLS]", "<invoke ", "<calls>", "<function=", "<function_calls>",
    "<minimax:", "]<]", "<seed:tool_call", "<zyphra_tool_call", "<start_function_call>", "functools[", "```tool_code", "```tool_call"];

/// Vendor prefixes that only rename otherwise ordinary tags (DeepSeek's DSML, MiniMax, Step),
/// and anything the model went on to make up as a tool's reply.
pub fn clean(text: &str) -> String {
    re!(DSML, r"<(/?)[｜|]DSML[｜|]\s*");
    let text = text.split("<|tool_response>").next().unwrap_or(text);
    let text = text.replace("]<]minimax[>[", "").replace("<steptml:", "<").replace("</steptml:", "</");
    DSML.replace_all(&text, "<$1").into_owned()
}

/// Where the prose of a reply ends and tool syntax begins (its length if it never does).
pub fn prose_end(text: &str) -> usize {
    let mut end = MARKERS.iter().filter_map(|m| text.find(m)).min().unwrap_or(text.len());
    // the marker may still be arriving, a few letters at a time
    for m in MARKERS {
        for n in (2..m.len()).rev() {
            if m.is_char_boundary(n) && text.ends_with(&m[..n]) { end = end.min(text.len() - n); break; }
        }
    }
    end
}

/// Wrapper tokens left over once the calls inside them are gone.
pub fn strip_wrappers(text: &str) -> String {
    re!(JUNK, r"(?s)</?(?:tool_call|tool_calls|toolcalls|calls|function_calls|minimax:tool_call|seed:tool_call|zyphra_tool_call)(?::\w+)?>|<start_function_call>|<end_function_call>|<｜tool[▁_][^｜>]*｜>|<\|(?:tool_calls_section_begin|tool_calls_section_end|tool_call_end|tool_call|/tool_call|python_start|python_end|python_tag|call|action_end|END_ACTION|start|eom_id|eot_id)\|>|<tool_call\|>|<\|(?:open|close)\|>(?:tools|response)<\|sep\|>|\[/?TOOL_CALLS\]|<\|channel\|>commentary|```tool_code\s*```");
    JUNK.replace_all(text, "").into_owned()
}

fn known(name: &str) -> bool { KNOWN.contains(&name) || name.starts_with("mcp__") }

fn plain_name(name: &str) -> String { name.trim().trim_start_matches("functions.").trim_start_matches("default_api.").to_string() }

/// The end of the object or list that starts at `at`, if it is finished.
fn balanced(text: &str, at: usize) -> Option<usize> {
    let (mut depth, mut quoted, mut esc) = (0i32, false, false);
    for (i, c) in text[at..].char_indices() {
        if esc { esc = false; continue; }
        match c {
            '\\' if quoted => esc = true,
            '"' => quoted = !quoted,
            '{' | '[' if !quoted => depth += 1,
            '}' | ']' if !quoted => { depth -= 1; if depth == 0 { return Some(at + i + 1); } }
            _ => {}
        }
    }
    None
}

fn skip_space(text: &str, at: usize) -> usize { text.len() - text[at..].trim_start().len() }

/// The JSON at `at`: its value, where it ends, and whether it was finished.
fn json_at(text: &str, at: usize) -> Option<(Value, usize, bool)> {
    let at = skip_space(text, at);
    if !text[at..].starts_with(['{', '[']) { return None; }
    if let Some(end) = balanced(text, at) {
        let raw = &text[at..end];
        if let Ok(v) = crate::tools::parse_json(raw) { return Some((v, end, true)); }
        if let Some(v) = repair_args(raw) { return Some((v, end, true)); }
    }
    // unescaped quotes throw the brace count off; try the rest of the line-up as it is
    let tail = text[at..].trim_end();
    if tail.ends_with("\"}") { if let Some(v) = repair_args(tail) { return Some((v, text.len(), true)); } }
    Some((crate::livecall::partial_json(&text[at..]).0, text.len(), false))
}

/// A value written as bare text between tags. Text stays text; numbers, lists and switches are
/// read as such unless the field is one that holds prose or code.
fn typed(key: &str, raw: &str, is_string: Option<bool>) -> Value {
    let v = raw.strip_prefix('\n').unwrap_or(raw);
    let v = v.strip_suffix('\n').unwrap_or(v);
    let textual = matches!(key, "content" | "contents" | "text" | "command" | "old" | "old_string" | "new" | "new_string" | "path" | "file_path" | "query" | "url" | "name" | "code" | "js" | "instructions" | "description" | "fact" | "pattern" | "keys" | "title" | "note");
    let parse = match is_string { Some(s) => !s, None => !textual };
    if parse { if let Ok(x) = serde_json::from_str::<Value>(v.trim()) { return x; } }
    Value::String(v.to_string())
}

/// The `{"name":..,"arguments":..}` objects of the JSON-bodied formats.
fn from_object(v: &Value, closed: bool, span: Range<usize>, out: &mut Vec<Found>) {
    if let Some(list) = v.as_array() { for x in list { from_object(x, closed, span.clone(), out); } return; }
    let Some(name) = ["name", "tool_name", "tool"].iter().find_map(|k| v[*k].as_str()) else { return };
    let mut args = ["arguments", "parameters", "args"].iter().map(|k| v[*k].clone()).find(|a| !a.is_null()).unwrap_or_else(|| {
        let mut flat = v.as_object().cloned().unwrap_or_default();
        for k in ["name", "tool_name", "tool", "type", "id"] { flat.remove(k); }
        Value::Object(flat)
    });
    if let Some(o) = args.as_str().and_then(|s| crate::tools::parse_json(s).ok()).filter(Value::is_object) { args = o; }
    out.push(Found { name: plain_name(name), args, closed, span });
}

/// `<open>value</close>` pairs inside a block; an unfinished last one runs to the end.
fn until<'a>(body: &'a str, close: &str, next: &Regex) -> &'a str {
    match body.find(close) { Some(i) => &body[..i], None => &body[..next.find(body).map(|m| m.start()).unwrap_or(body.len())] }
}

/// `<invoke name=..>` blocks: DeepSeek (DSML), MiniMax, Step, and the Anthropic-style XML.
fn invoke(text: &str, out: &mut Vec<Found>) {
    re!(HEAD, r#"<invoke\s+name\s*=\s*["']?([\w.\-:]+)["']?\s*>"#);
    re!(PARAM, r#"<parameter\s+name\s*=\s*["']?([\w\-]+)["']?(?:\s+string\s*=\s*["'](true|false)["'])?\s*>"#);
    re!(CHILD, r"<([A-Za-z_][\w\-]*)>");
    let heads: Vec<_> = HEAD.captures_iter(text).collect();
    for (i, c) in heads.iter().enumerate() {
        let head = c.get(0).unwrap();
        let limit = heads.get(i + 1).map(|n| n.get(0).unwrap().start()).unwrap_or(text.len());
        let block = &text[head.end()..limit];
        let (body, closed, end) = match block.find("</invoke>") { Some(j) => (&block[..j], true, head.end() + j + 9), None => (block, false, limit) };
        let mut args = Map::new();
        for p in PARAM.captures_iter(body) {
            let v = until(&body[p.get(0).unwrap().end()..], "</parameter>", &PARAM);
            args.insert(p[1].to_string(), typed(&p[1], v, p.get(2).map(|s| s.as_str() == "true")));
        }
        // MiniMax M3 names each argument's tag after the argument
        if args.is_empty() {
            let mut at = 0;
            while let Some(p) = CHILD.captures_at(body, at) {
                let (tag, key) = (p.get(0).unwrap(), p[1].to_string());
                let close = format!("</{key}>");
                let Some(j) = body[tag.end()..].find(&close) else { args.insert(key.clone(), typed(&key, &body[tag.end()..], None)); break };
                args.insert(key.clone(), typed(&key, &body[tag.end()..tag.end() + j], None));
                at = tag.end() + j + close.len();
            }
        }
        out.push(Found { name: plain_name(&c[1]), args: Value::Object(args), closed, span: head.start()..end });
    }
}

/// `<function=name><parameter=k>v</parameter></function>`: Qwen3 and 4, Granite, Seed, Nemotron.
fn function_tags(text: &str, out: &mut Vec<Found>) {
    re!(HEAD, r"<function=([\w.\-:]+)>");
    re!(PARAM, r"<parameter=([\w.\-]+)>");
    let heads: Vec<_> = HEAD.captures_iter(text).collect();
    for (i, c) in heads.iter().enumerate() {
        let head = c.get(0).unwrap();
        let name = plain_name(&c[1]);
        // bare, outside a wrapper, only a real tool counts: it may just be an example
        if !known(&name) && !text[..head.start()].contains("tool_call>") { continue; }
        let limit = heads.get(i + 1).map(|n| n.get(0).unwrap().start()).unwrap_or(text.len());
        let block = &text[head.end()..limit];
        let (body, closed, end) = match block.rfind("</function>") { Some(j) => (&block[..j], true, head.end() + j + 11), None => (block, false, limit) };
        let mut args = Map::new();
        for p in PARAM.captures_iter(body) {
            let v = until(&body[p.get(0).unwrap().end()..], "</parameter>", &PARAM);
            args.insert(p[1].to_string(), typed(&p[1], v, None));
        }
        out.push(Found { name, args: Value::Object(args), closed, span: head.start()..end });
    }
}

/// `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`: GLM and Hunyuan.
fn arg_pairs(text: &str, out: &mut Vec<Found>) {
    re!(HEAD, r"<tool_call(?::\w+)?>\s*([A-Za-z_][\w.\-]*)\s*(?:<arg_key(?::\w+)?>|</tool_call(?::\w+)?>)");
    re!(PAIR, r"(?s)<arg_key(?::\w+)?>(.*?)</arg_key(?::\w+)?>\s*<arg_value(?::\w+)?>(.*?)(?:</arg_value(?::\w+)?>|$)");
    re!(END, r"</tool_call(?::\w+)?>");
    for c in HEAD.captures_iter(text) {
        let (head, name) = (c.get(0).unwrap(), c.get(1).unwrap());
        let (end, closed) = match END.find_at(text, name.end()) { Some(m) => (m.end(), true), None => (text.len(), false) };
        let mut args = Map::new();
        for p in PAIR.captures_iter(&text[name.end()..end]) { let k = p[1].trim().to_string(); args.insert(k.clone(), typed(&k, &p[2], None)); }
        out.push(Found { name: plain_name(name.as_str()), args: Value::Object(args), closed, span: head.start()..end });
    }
}

/// `[TOOL_CALLS]name[ARGS]{..}` and the older `[TOOL_CALLS][{..}]`: Mistral.
fn mistral(text: &str, out: &mut Vec<Found>) {
    re!(NAME, r"^\s*([\w.\-]+)\s*(?:\[CALL_ID\]\s*[\w\-]*\s*)?(?:\[ARGS\]\s*)?");
    for (start, mark) in text.match_indices("[TOOL_CALLS]") {
        let at = start + mark.len();
        if let Some((v, end, closed)) = json_at(text, at) { from_object(&v, closed, start..end, out); continue; }
        let Some(c) = NAME.captures(&text[at..]) else { continue };
        let after = at + c.get(0).unwrap().end();
        let name = plain_name(&c[1]);
        match json_at(text, after) {
            Some((args, end, closed)) => out.push(Found { name, args, closed, span: start..end }),
            None => out.push(Found { name, args: json!({}), closed: false, span: start..text.len() }),
        }
    }
}

/// Formats that write a marker, the tool's name, another marker and then JSON.
fn marked(text: &str, out: &mut Vec<Found>) {
    // DeepSeek V3 and R1; Kimi K2; OpenAI's gpt-oss
    re!(DEEPSEEK, r"<｜tool▁call▁begin｜>\s*(?:function\s*<｜tool▁sep｜>\s*)?([\w.\-]+)\s*(?:<｜tool▁sep｜>)?\s*(?:```(?:json)?\s*)?");
    re!(KIMI, r"<\|tool_call_begin\|>\s*([\w.\-]+?)(?::\d+)?\s*<\|tool_call_argument_begin\|>");
    re!(HARMONY, r"to=((?:functions\.)?[\w.\-]+)(?:\s*<\|channel\|>\s*\w+)?(?:\s*(?:<\|constrain\|>)?\s*\w+)?\s*<\|message\|>");
    for (pattern, ends) in [(&*DEEPSEEK, "<｜tool▁call▁end｜>"), (&*KIMI, "<|tool_call_end|>"), (&*HARMONY, "<|call|>")] {
        for c in pattern.captures_iter(text) {
            let head = c.get(0).unwrap();
            let (args, mut end, closed) = json_at(text, head.end()).unwrap_or((json!({}), text.len(), false));
            if let Some(j) = text[end..].find(ends) { if text[end..end + j].trim().trim_matches('`').trim().is_empty() { end += j + ends.len(); } }
            out.push(Found { name: plain_name(&c[1]), args, closed, span: head.start()..end });
        }
    }
    // the same two when a server drops their marker tokens and only the words are left
    re!(BARE, r"(?:to=functions\.([\w\-]+)[^{\n<]{0,40}?|\bfunctions\.([\w\-]+):\d+[ \t]*)\{");
    for c in BARE.captures_iter(text) {
        let head = c.get(0).unwrap();
        let Some(name) = c.get(1).or_else(|| c.get(2)).map(|m| m.as_str()).filter(|n| known(n)) else { continue };
        if out.iter().any(|f: &Found| f.span.contains(&head.start())) { continue; }
        let Some((args, end, closed)) = json_at(text, head.end() - 1) else { continue };
        out.push(Found { name: name.to_string(), args, closed, span: head.start()..end });
    }
}

/// Kimi K3: `<|open|>call tool="x"<|sep|><|open|>argument key="k" type="string"<|sep|>v<|close|>…`
fn kimi_k3(text: &str, out: &mut Vec<Found>) {
    re!(HEAD, r#"<\|open\|>call tool="([\w.\-]+)"[^<]*<\|sep\|>"#);
    re!(ARG, r#"<\|open\|>argument key="([\w.\-]+)" type="(\w+)"<\|sep\|>"#);
    for c in HEAD.captures_iter(text) {
        let head = c.get(0).unwrap();
        let close = "<|close|>call<|sep|>";
        let (body, closed, end) = match text[head.end()..].find(close) { Some(j) => (&text[head.end()..head.end() + j], true, head.end() + j + close.len()), None => (&text[head.end()..], false, text.len()) };
        let mut args = Map::new();
        for a in ARG.captures_iter(body) {
            let v = until(&body[a.get(0).unwrap().end()..], "<|close|>argument<|sep|>", &ARG);
            args.insert(a[1].to_string(), typed(&a[1], v, Some(&a[2] == "string")));
        }
        out.push(Found { name: plain_name(&c[1]), args: Value::Object(args), closed, span: head.start()..end });
    }
}

/// A marker followed by JSON objects: Llama 3, Phi, Granite, Hunyuan, InternLM, Cohere, and
/// xLAM's bare list.
fn json_lists(text: &str, out: &mut Vec<Found>) {
    re!(OPEN, r"<\|tool_call\|>|functools|<\|python_tag\|>|<\|action_start\|>\s*<\|plugin\|>|<\|START_ACTION\|>|<tool_calls>|<tool_call>");
    for m in OPEN.find_iter(text) {
        let mut at = skip_space(text, m.end());
        // a single object in <tool_call> is the ordinary form, read elsewhere
        if m.as_str() == "<tool_call>" && !text[at..].starts_with('[') { continue; }
        let mut start = m.start();
        while let Some((v, end, closed)) = json_at(text, at) {
            from_object(&v, closed, start..end, out);
            let rest = skip_space(text, end);
            if !text[rest..].starts_with([';', ',']) { break; }
            start = rest;
            at = rest + 1;
        }
    }
    let lead = skip_space(text, 0);
    if text[lead..].starts_with('[') && text[lead + 1..].trim_start().starts_with('{') {
        if let Some((v, end, true)) = json_at(text, lead) {
            let mut list = vec![];
            from_object(&v, true, lead..end, &mut list);
            if !list.is_empty() && list.iter().all(|f| known(&f.name)) { out.append(&mut list); }
        }
    }
}

/// Gemma's `call:name{key:<|"|>value<|"|>}` (quotes are often plain ones).
fn gemma(text: &str, out: &mut Vec<Found>) {
    static HEAD: LazyLock<Regex> = LazyLock::new(|| Regex::new(&format!(r"(?:(?:<\|tool_call>|<start_function_call>)\s*call:(?:\w+:)?([\w.\-]+)|(?m:^)[ \t]*call:({}|mcp__\w+))\s*\{{", KNOWN.join("|"))).unwrap());
    let mut from = 0;
    while let Some(c) = HEAD.captures_at(text, from) {
        let head = c.get(0).unwrap();
        let name = c.get(1).or_else(|| c.get(2)).map(|m| plain_name(m.as_str())).unwrap_or_default();
        let mut p = Loose { s: text, i: head.end() - 1 };
        let (args, closed) = p.value(0);
        let mut end = if closed { p.i } else { text.len() };
        for close in ["<tool_call|>", "<end_function_call>"] {
            let after = text[end..].trim_start();
            if after.starts_with(close) { end = text.len() - after.len() + close.len(); }
        }
        out.push(Found { name, args, closed, span: head.start()..end });
        from = end.max(head.end());
        if from >= text.len() { break; }
    }
}

/// `[name(key='value'), …]`: Llama 3.2 and 4, Olmo, and Gemma 3's `tool_code` blocks.
fn pythonic(text: &str, out: &mut Vec<Found>) {
    static HEAD: LazyLock<Regex> = LazyLock::new(|| Regex::new(&format!(r"(?:(?m:^)\s*\[|<\|python_start\|>\s*\[?|```tool_code\s*|<function_calls>\s*\[?)\s*(?:print\(\s*)?(?:default_api\.)?((?:{})|mcp__\w+)\(", KNOWN.join("|"))).unwrap());
    re!(NEXT, r"^\)?\s*[,\n]?\s*(?:print\(\s*)?(?:default_api\.)?([A-Za-z_]\w*)\(");
    let mut from = 0;
    while let Some(c) = HEAD.captures_at(text, from) {
        let start = c.get(0).unwrap().start();
        let (mut name, mut at) = (c[1].to_string(), c.get(0).unwrap().end());
        loop {
            let mut p = Loose { s: text, i: at };
            let mut args = Map::new();
            let closed = loop {
                p.space();
                if p.eat(",") { continue; }
                if p.eat(")") { break true; }
                let key = p.rest().split(['=', ')', ',']).next().unwrap_or("").to_string();
                p.i += key.len();
                if !p.eat("=") { break false; }
                let (v, done) = p.value(0);
                args.insert(key.trim().to_string(), match v.as_str() { Some("True") => true.into(), Some("False") => false.into(), Some("None") => Value::Null, _ => v });
                if !done { break false; }
            };
            let mut end = if closed { p.i } else { text.len() };
            let next = NEXT.captures(&text[end..]).map(|n| (n[1].to_string(), end + n.get(0).unwrap().end())).filter(|n| known(&n.0));
            if next.is_none() {
                for close in [")", "]", "<|python_end|>", "```"] { let after = text[end..].trim_start(); if after.starts_with(close) { end = text.len() - after.len() + close.len(); } }
            }
            out.push(Found { name: name.clone(), args: Value::Object(args), closed, span: start.min(end)..end });
            from = end.max(at);
            match next { Some((n, a)) => { name = n; at = a; } None => break }
        }
        if from >= text.len() { break; }
    }
}

/// Every call written in a model's own syntax, in order. `text` is a cleaned reply.
pub fn find(text: &str) -> Vec<Found> {
    let mut all = vec![];
    for read in [gemma, invoke, function_tags, arg_pairs, mistral, marked, kimi_k3, json_lists, pythonic] {
        let mut some = vec![];
        read(text, &mut some);
        // the same stretch of text is only read by the first format that claims it
        let taken: Vec<Range<usize>> = all.iter().map(|f: &Found| f.span.clone()).collect();
        all.extend(some.into_iter().filter(|f| !taken.iter().any(|t| f.span.start < t.end && t.start < f.span.end)));
    }
    all.sort_by_key(|f| f.span.start);
    all
}

// ---- loose values: unquoted keys, either kind of quotes, unfinished input ----------

struct Loose<'a> { s: &'a str, i: usize }
impl Loose<'_> {
    fn rest(&self) -> &str { &self.s[self.i..] }
    fn peek(&self) -> Option<char> { self.rest().chars().next() }
    fn space(&mut self) { self.i = self.s.len() - self.rest().trim_start().len(); }
    fn eat(&mut self, t: &str) -> bool { let ok = self.rest().starts_with(t); if ok { self.i += t.len(); } ok }

    /// A string in any kind of quotes; the text so far if it has not been closed.
    fn quoted(&mut self) -> Option<(String, bool)> {
        for mark in ["<|\"|>", "<escape>"] {
            if self.eat(mark) {
                let end = self.rest().find(mark);
                let out = self.rest()[..end.unwrap_or(self.rest().len())].to_string();
                self.i += out.len() + if end.is_some() { mark.len() } else { 0 };
                return Some((out, end.is_some()));
            }
        }
        let q = self.peek().filter(|c| matches!(c, '"' | '\''))?;
        self.i += 1;
        let mut out = String::new();
        while let Some(c) = self.peek() {
            self.i += c.len_utf8();
            match c {
                // as elsewhere, a quote only ends the string when what follows can follow one
                c if c == q => {
                    if matches!(self.rest().trim_start().chars().next(), None | Some(',' | '}' | ']' | ':' | ')' | '=')) { return Some((out, true)); }
                    out.push(q);
                }
                '\\' => {
                    let Some(e) = self.peek() else { break };
                    self.i += e.len_utf8();
                    match e { 'n' => out.push('\n'), 't' => out.push('\t'), 'r' => {} '"' | '\'' | '\\' | '/' => out.push(e), other => { out.push('\\'); out.push(other); } }
                }
                c => out.push(c),
            }
        }
        Some((out, false))
    }

    /// The next value, and whether it was finished.
    fn value(&mut self, depth: u8) -> (Value, bool) {
        self.space();
        match self.peek() {
            None => (Value::Null, false),
            Some(open @ ('{' | '[')) if depth < 12 => {
                self.i += 1;
                let (mut map, mut list) = (Map::new(), vec![]);
                let closed = loop {
                    self.space();
                    if self.eat(",") { continue; }
                    if self.eat(if open == '{' { "}" } else { "]" }) { break true; }
                    if self.peek().is_none() { break false; }
                    let at = self.i;
                    if open == '{' {
                        let key = self.quoted().map(|q| q.0).unwrap_or_else(|| {
                            let k = self.rest().split([':', ',', '}']).next().unwrap_or("").to_string();
                            self.i += k.len();
                            k.trim().to_string()
                        });
                        self.space();
                        if !self.eat(":") { break false; }
                        let (v, done) = self.value(depth + 1);
                        map.insert(key, v);
                        if !done { break false; }
                    } else {
                        let (v, done) = self.value(depth + 1);
                        list.push(v);
                        if !done { break false; }
                    }
                    if self.i == at { break false; }
                };
                (if open == '{' { Value::Object(map) } else { Value::Array(list) }, closed)
            }
            _ => {
                if let Some((t, done)) = self.quoted() { return (Value::String(t), done); }
                let word = self.rest().split([',', '}', ']', ')', '\n']).next().unwrap_or("").to_string();
                self.i += word.len();
                let word = word.trim();
                (serde_json::from_str(word).unwrap_or_else(|_| Value::String(word.to_string())), self.peek().is_some())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::tools::{parse_calls, strip_calls};
    use serde_json::{json, Value};

    fn one(reply: &str) -> (String, Value) {
        let mut got = parse_calls(reply);
        assert_eq!(got.len(), 1, "{reply}");
        let mut c = got.remove(0).unwrap_or_else(|e| panic!("{e}: {reply}"));
        crate::tools::canonical(&mut c);
        (c.name, c.args)
    }

    #[test]
    fn every_family_is_read() {
        let samples = [
            // Mistral 5 / NemoChonk, and the older list form
            r#"I'll plan it.[TOOL_CALLS]web_search[ARGS]{"query": "Tokyo"}"#,
            r#"[TOOL_CALLS]web_search{"query": "Tokyo"}"#,
            r#"[TOOL_CALLS][{"name": "web_search", "arguments": {"query": "Tokyo"}}]"#,
            r#"[TOOL_CALLS]web_search[CALL_ID]a1b2[ARGS]{"query": "Tokyo"}"#,
            // Qwen3 / Qwen4 / Granite / Nemotron, and Hermes
            "<tool_call>\n<function=web_search>\n<parameter=query>\nTokyo\n</parameter>\n</function>\n</tool_call>",
            r#"<tool_call>{"name": "web_search", "arguments": {"query": "Tokyo"}}</tool_call>"#,
            // DeepSeek: V4.1, V4, V3.1 and V3
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"web_search\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">Tokyo</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"web_search\">\n<｜DSML｜parameter name=\"query\" string=\"true\">Tokyo</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>web_search<｜tool▁sep｜>{\"query\":\"Tokyo\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>web_search\n```json\n{\"query\":\"Tokyo\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            // Gemma 4, FunctionGemma, Gemma 3
            "<|tool_call>call:web_search{query:<|\"|>Tokyo<|\"|>}<tool_call|>",
            "<start_function_call>call:web_search{query:<escape>Tokyo<escape>}<end_function_call>",
            "```tool_code\nprint(default_api.web_search(query=\"Tokyo\"))\n```",
            // GLM, Hunyuan
            "<tool_call>web_search<arg_key>query</arg_key><arg_value>Tokyo</arg_value></tool_call>",
            "<tool_calls:6124><tool_call:6124>web_search<arg_key:6124>query</arg_key:6124><arg_value:6124>Tokyo</arg_value:6124></tool_call:6124></tool_calls:6124>",
            // Kimi K2 and K3
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.web_search:0<|tool_call_argument_begin|>{\"query\": \"Tokyo\"}<|tool_call_end|><|tool_calls_section_end|>",
            "<|open|>tools<|sep|><|open|>call tool=\"web_search\" index=\"1\"<|sep|><|open|>argument key=\"query\" type=\"string\"<|sep|>Tokyo<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>",
            // MiniMax M2 and M3, Step
            "<minimax:tool_call><invoke name=\"web_search\">\n<parameter name=\"query\">Tokyo</parameter>\n</invoke></minimax:tool_call>",
            "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"web_search\">\n]<]minimax[>[<query>Tokyo]<]minimax[>[</query>\n]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            "<｜tool_calls_begin｜><｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name=\"web_search\"><steptml:parameter name=\"query\">Tokyo</steptml:parameter></steptml:invoke><｜tool_call_end｜><｜tool_calls_end｜>",
            // gpt-oss
            "<|channel|>commentary to=functions.web_search <|constrain|>json<|message|>{\"query\":\"Tokyo\"}<|call|>",
            // gpt-oss and Kimi with their marker tokens dropped
            "commentary to=functions.web_search json{\"query\":\"Tokyo\"}",
            "functions.web_search:0{\"query\":\"Tokyo\"}",
            // Llama 3 and 4
            r#"<|python_tag|>{"name": "web_search", "parameters": {"query": "Tokyo"}}"#,
            "<|python_start|>[web_search(query='Tokyo')]<|python_end|>",
            "[web_search(query=\"Tokyo\")]",
            // Phi, Hunyuan A13B, InternLM, Cohere, xLAM, Seed
            r#"functools[{"name": "web_search", "arguments": {"query": "Tokyo"}}]"#,
            r#"<|tool_call|>[{"name": "web_search", "arguments": {"query": "Tokyo"}}]<|/tool_call|>"#,
            r#"<tool_calls>[{"name": "web_search", "arguments": {"query": "Tokyo"}}]</tool_calls>"#,
            r#"<|action_start|><|plugin|>{"name": "web_search", "parameters": {"query": "Tokyo"}}<|action_end|>"#,
            r#"<|START_ACTION|>[{"tool_name": "web_search", "parameters": {"query": "Tokyo"}}]<|END_ACTION|>"#,
            r#"[{"name": "web_search", "arguments": {"query": "Tokyo"}}]"#,
            "<seed:tool_call>\n<function=web_search>\n<parameter=query>Tokyo</parameter>\n</function>\n</seed:tool_call>",
        ];
        for s in samples {
            let (name, args) = one(s);
            assert_eq!((name.as_str(), args["query"].as_str()), ("web_search", Some("Tokyo")), "{s}");
            let shown = strip_calls(s);
            assert!(!shown.contains("Tokyo") && !shown.contains('<') && !shown.contains("TOOL") && !shown.contains("functions."), "left on screen: {shown:?} from {s}");
        }
    }

    #[test]
    fn several_calls_and_typed_values() {
        let two = parse_calls(r#"[TOOL_CALLS]close_app[ARGS]{"name":"firefox"}[TOOL_CALLS]open_app[ARGS]{"name":"steam"}"#);
        assert_eq!(two.len(), 2);
        let two = parse_calls("[close_app(name='firefox'), open_app(name='steam')]");
        assert_eq!(two.len(), 2);
        let (_, a) = one("<tool_call>\n<function=system>\n<parameter=action>\nvolume_up\n</parameter>\n<parameter=amount>\n10\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(a, json!({"action": "volume_up", "amount": 10}));
        // a file that is itself JSON stays the text it is
        let (_, a) = one("<tool_call>\n<function=write_file>\n<parameter=path>\na.json\n</parameter>\n<parameter=content>\n{\"a\": 1}\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(a["content"], "{\"a\": 1}");
        // the reply that started this
        let (n, a) = one(r#"I'll first inspect.[TOOL_CALLS]todo_write[ARGS]{"todos": [{"task": "Inspect", "status": "in_progress"}]}"#);
        assert_eq!((n.as_str(), a["todos"][0]["task"].as_str()), ("todo_write", Some("Inspect")));
    }

    #[test]
    fn cut_off_calls_are_not_run() {
        for s in [
            r#"[TOOL_CALLS]write_file[ARGS]{"path":"a.txt","content":"half"#,
            "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nhalf",
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write_file\">\n<｜DSML｜ parameter name=\"content\" string=\"true\">half",
            "<|tool_call>call:write_file{path:<|\"|>a.txt<|\"|>,content:<|\"|>half",
        ] {
            let got = parse_calls(s);
            assert!(!got.is_empty() && got.iter().all(Result::is_err), "{s}");
        }
    }

    #[test]
    fn prose_is_left_alone() {
        for s in ["Use [1] and [2] for the references.", "Call print(x) to see it.", "[see the docs](https://example.com)", "The list is [a, b, c].", "A <b>bold</b> idea."] {
            assert!(parse_calls(s).is_empty(), "{s}");
            assert_eq!(strip_calls(s), s);
        }
    }
}
