//! Tool calls in whatever syntax a model was trained on. Small and large models alike tend to
//! answer in their own format, whatever the prompt asks for, so every common one is read here.
//! The plain `<tool_call>{"name":..}</tool_call>` form is left to `tools::parse_calls`.
use regex::Regex;
use serde_json::{json, Map, Value};
use std::ops::Range;
use std::sync::LazyLock;

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub name: String,
    pub args: Value,
}

/// A call, and where it sits in the cleaned reply.
pub struct Found {
    pub name: String,
    pub args: Value,
    /// the model finished writing it
    pub closed: bool,
    pub span: Range<usize>,
}

macro_rules! re {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}

/// Where tool syntax can begin. Text from the first of these on is not prose.
const MARKERS: &[&str] = &[
    "<tool_call",
    "<tool_calls",
    "<|",
    "<｜",
    "[TOOL_CALLS]",
    "<invoke ",
    "<calls>",
    "<function=",
    "<function_calls>",
    "<minimax:",
    "]<]",
    "<seed:tool_call",
    "<zyphra_tool_call",
    "<start_function_call>",
    "functools[",
    "```tool_code",
    "```tool_call",
];

/// Vendor prefixes that only rename otherwise ordinary tags (DeepSeek's DSML, MiniMax, Step),
/// and anything the model went on to make up as a tool's reply.
pub fn clean(text: &str) -> String {
    re!(DSML, r"<(/?)[｜|]DSML[｜|]\s*");
    let text = text.split("<|tool_response>").next().unwrap_or(text);
    let text = text.replace("]<]minimax[>[", "").replace("<steptml:", "<").replace("</steptml:", "</");
    DSML.replace_all(&text, "<$1").into_owned()
}

/// Fences that are themselves a way of writing a call.
const CALL_FENCES: &[&str] = &["tool_code", "tool_call"];

/// Tells a call that was written from one that is only being shown: inside a fenced code block or
/// between backticks. Calls are asked about in the order they appear; what is inside an accepted
/// one (a file's content with its own fences, say) is skipped over.
#[derive(Default)]
pub struct Quoting {
    at: usize,
    /// the mark that closes the open block, and whether that block is code being shown
    fence: Option<(char, usize, bool)>,
    /// a backtick span is open on the current line
    inline: bool,
}

impl Quoting {
    pub fn shows(&mut self, text: &str, span: &Range<usize>) -> bool {
        let upto = span.start.max(self.at);
        let mut pos = self.at;
        for line in text[self.at..upto].split_inclusive('\n') {
            let start = pos == 0 || text[..pos].ends_with('\n');
            pos += line.len();
            let bare = line.trim_start();
            let mark = bare.chars().next().filter(|c| matches!(c, '`' | '~'));
            let run = mark.map_or(0, |m| bare.chars().take_while(|c| *c == m).count());
            if start && run >= 3 {
                let (m, info) = (mark.unwrap_or('`'), bare[run..].trim());
                match self.fence {
                    Some((open, len, _)) if m == open && run >= len && info.is_empty() => self.fence = None,
                    None => self.fence = Some((m, run, !CALL_FENCES.contains(&info))),
                    _ => {}
                }
            } else if self.fence.is_none() && line.matches('`').count() % 2 == 1 {
                self.inline = !self.inline;
            }
            if line.ends_with('\n') {
                self.inline = false;
            }
        }
        let shown = self.inline || self.fence.is_some_and(|f| f.2);
        self.at = if shown { upto } else { span.end.max(upto) };
        shown
    }
}

/// The stretches of a reply that are code being shown: fenced blocks, and backtick spans with a
/// tag in them. What is in them is kept as written.
pub fn shown_code(text: &str) -> Vec<Range<usize>> {
    re!(INLINE, r"`[^`\n]*<[^`\n]*`");
    let mut out: Vec<Range<usize>> = vec![];
    // the mark that closes the open block, where it began, and whether it is shown
    let mut fence: Option<(char, usize, usize, bool)> = None;
    let mut pos = 0;
    for line in text.split_inclusive('\n') {
        let bare = line.trim_start();
        let mark = bare.chars().next().filter(|c| matches!(c, '`' | '~'));
        let run = mark.map_or(0, |m| bare.chars().take_while(|c| *c == m).count());
        if run >= 3 {
            let (m, info) = (mark.unwrap_or('`'), bare[run..].trim());
            match fence {
                Some((open, len, from, shown)) if m == open && run >= len && info.is_empty() => {
                    if shown {
                        out.push(from..pos + line.trim_end().len());
                    }
                    fence = None;
                }
                None => fence = Some((m, run, pos, !CALL_FENCES.contains(&info))),
                _ => {}
            }
        } else if fence.is_none() {
            out.extend(INLINE.find_iter(line).map(|m| pos + m.start()..pos + m.end()));
        }
        pos += line.len();
    }
    if let Some((_, _, from, true)) = fence {
        out.push(from..text.len());
    }
    out
}

/// Where the prose of a reply ends and tool syntax begins (its length if it never does).
pub fn prose_end(text: &str) -> usize {
    let mut marks: Vec<(usize, usize)> =
        MARKERS.iter().flat_map(|m| text.match_indices(m).map(|(i, _)| (i, i + m.len()))).collect();
    marks.sort_unstable();
    let mut quoting = Quoting::default();
    let first = marks.into_iter().find(|&(a, b)| !quoting.shows(text, &(a..b)));
    let mut end = first.map_or(text.len(), |m| m.0);
    // the marker may still be arriving, a few letters at a time
    for m in MARKERS {
        for n in (2..m.len()).rev() {
            if m.is_char_boundary(n) && text.ends_with(&m[..n]) {
                end = end.min(text.len() - n);
                break;
            }
        }
    }
    end
}

/// Wrapper tokens left over once the calls inside them are gone.
pub fn strip_wrappers(text: &str) -> String {
    re!(
        JUNK,
        r"(?s)</?(?:tool_call|tool_calls|toolcalls|calls|function_calls|minimax:tool_call|seed:tool_call|zyphra_tool_call)(?::\w+)?>|<start_function_call>|<end_function_call>|<｜tool[▁_][^｜>]*｜>|<\|(?:tool_calls_section_begin|tool_calls_section_end|tool_call_end|tool_call|/tool_call|python_start|python_end|python_tag|call|action_end|END_ACTION|start|eom_id|eot_id)\|>|<tool_call\|>|<\|(?:open|close)\|>(?:tools|response)<\|sep\|>|\[/?TOOL_CALLS\]|<\|channel\|>commentary|```tool_code\s*```"
    );
    JUNK.replace_all(text, "").into_owned()
}

fn known(name: &str) -> bool {
    KNOWN.contains(&name) || name.starts_with("mcp__")
}

fn plain_name(name: &str) -> String {
    name.trim().trim_start_matches("functions.").trim_start_matches("default_api.").to_string()
}

/// The end of the object or list that starts at `at`, if it is finished.
fn balanced(text: &str, at: usize) -> Option<usize> {
    let (mut depth, mut quoted, mut esc) = (0i32, false, false);
    for (i, c) in text[at..].char_indices() {
        if esc {
            esc = false;
            continue;
        }
        match c {
            '\\' if quoted => esc = true,
            '"' => quoted = !quoted,
            '{' | '[' if !quoted => depth += 1,
            '}' | ']' if !quoted => {
                depth -= 1;
                if depth == 0 {
                    return Some(at + i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

fn skip_space(text: &str, at: usize) -> usize {
    text.len() - text[at..].trim_start().len()
}

/// The JSON at `at`: its value, where it ends, and whether it was finished.
pub(crate) fn json_at(text: &str, at: usize) -> Option<(Value, usize, bool)> {
    let at = skip_space(text, at);
    if !text[at..].starts_with(['{', '[']) {
        return None;
    }
    if let Some(end) = balanced(text, at) {
        let raw = &text[at..end];
        if let Ok(v) = parse_json(raw) {
            return Some((v, end, true));
        }
        if let Some(v) = repair_args(raw) {
            return Some((v, end, true));
        }
    }
    // unescaped quotes throw the brace count off; try the rest of the line-up as it is
    let tail = text[at..].trim_end();
    if tail.ends_with("\"}") {
        if let Some(v) = repair_args(tail) {
            return Some((v, text.len(), true));
        }
    }
    Some((partial_json(&text[at..]).0, text.len(), false))
}

/// A value written as bare text between tags. Text stays text; numbers, lists and switches are
/// read as such unless the field is one that holds prose or code.
fn typed(key: &str, raw: &str, is_string: Option<bool>) -> Value {
    let v = raw.strip_prefix('\n').unwrap_or(raw);
    let v = v.strip_suffix('\n').unwrap_or(v);
    let textual = matches!(
        key,
        "content"
            | "contents"
            | "text"
            | "command"
            | "plan"
            | "summary"
            | "task"
            | "include"
            | "from"
            | "to"
            | "old"
            | "old_string"
            | "new"
            | "new_string"
            | "path"
            | "file_path"
            | "query"
            | "url"
            | "name"
            | "code"
            | "js"
            | "instructions"
            | "description"
            | "fact"
            | "pattern"
            | "keys"
            | "title"
            | "note"
    );
    let parse = match is_string {
        Some(s) => !s,
        None => !textual,
    };
    if parse {
        if let Ok(x) = serde_json::from_str::<Value>(v.trim()) {
            return x;
        }
    }
    Value::String(v.to_string())
}

/// The `{"name":..,"arguments":..}` objects of the JSON-bodied formats.
fn from_object(v: &Value, closed: bool, span: Range<usize>, out: &mut Vec<Found>) {
    if let Some(list) = v.as_array() {
        for x in list {
            from_object(x, closed, span.clone(), out);
        }
        return;
    }
    let Some(name) = ["name", "tool_name", "tool"].iter().find_map(|k| v[*k].as_str()) else { return };
    let mut args =
        ["arguments", "parameters", "args"].iter().map(|k| v[*k].clone()).find(|a| !a.is_null()).unwrap_or_else(|| {
            let mut flat = v.as_object().cloned().unwrap_or_default();
            for k in ["name", "tool_name", "tool", "type", "id"] {
                flat.remove(k);
            }
            Value::Object(flat)
        });
    if let Some(o) = args.as_str().and_then(|s| parse_json(s).ok()).filter(Value::is_object) {
        args = o;
    }
    out.push(Found { name: plain_name(name), args, closed, span });
}

/// `<open>value</close>` pairs inside a block; an unfinished last one runs to the end.
fn until<'a>(body: &'a str, close: &str, next: &Regex) -> &'a str {
    match body.find(close) {
        Some(i) => &body[..i],
        None => &body[..next.find(body).map(|m| m.start()).unwrap_or(body.len())],
    }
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
        let (body, closed, end) = match block.find("</invoke>") {
            Some(j) => (&block[..j], true, head.end() + j + 9),
            None => (block, false, limit),
        };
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
                let Some(j) = body[tag.end()..].find(&close) else {
                    args.insert(key.clone(), typed(&key, &body[tag.end()..], None));
                    break;
                };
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
        if !known(&name) && !text[..head.start()].contains("tool_call>") {
            continue;
        }
        let limit = heads.get(i + 1).map(|n| n.get(0).unwrap().start()).unwrap_or(text.len());
        let block = &text[head.end()..limit];
        let (body, closed, end) = match block.rfind("</function>") {
            Some(j) => (&block[..j], true, head.end() + j + 11),
            None => (block, false, limit),
        };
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
        let (end, closed) = match END.find_at(text, name.end()) {
            Some(m) => (m.end(), true),
            None => (text.len(), false),
        };
        let mut args = Map::new();
        for p in PAIR.captures_iter(&text[name.end()..end]) {
            let k = p[1].trim().to_string();
            args.insert(k.clone(), typed(&k, &p[2], None));
        }
        out.push(Found { name: plain_name(name.as_str()), args: Value::Object(args), closed, span: head.start()..end });
    }
}

/// `[TOOL_CALLS]name[ARGS]{..}` and the older `[TOOL_CALLS][{..}]`: Mistral.
fn mistral(text: &str, out: &mut Vec<Found>) {
    re!(NAME, r"^\s*([\w.\-]+)\s*(?:\[CALL_ID\]\s*[\w\-]*\s*)?(?:\[ARGS\]\s*)?");
    for (start, mark) in text.match_indices("[TOOL_CALLS]") {
        let at = start + mark.len();
        if let Some((v, end, closed)) = json_at(text, at) {
            from_object(&v, closed, start..end, out);
            continue;
        }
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
    re!(
        DEEPSEEK,
        r"<｜tool▁call▁begin｜>\s*(?:function\s*<｜tool▁sep｜>\s*)?([\w.\-]+)\s*(?:<｜tool▁sep｜>)?\s*(?:```(?:json)?\s*)?"
    );
    re!(KIMI, r"<\|tool_call_begin\|>\s*([\w.\-]+?)(?::\d+)?\s*<\|tool_call_argument_begin\|>");
    re!(
        HARMONY,
        r"to=((?:functions\.)?[\w.\-]+)(?:\s*<\|channel\|>\s*\w+)?(?:\s*(?:<\|constrain\|>)?\s*\w+)?\s*<\|message\|>"
    );
    for (pattern, ends) in [(&*DEEPSEEK, "<｜tool▁call▁end｜>"), (&*KIMI, "<|tool_call_end|>"), (&*HARMONY, "<|call|>")]
    {
        for c in pattern.captures_iter(text) {
            let head = c.get(0).unwrap();
            let (args, mut end, closed) = json_at(text, head.end()).unwrap_or((json!({}), text.len(), false));
            if let Some(j) = text[end..].find(ends) {
                if text[end..end + j].trim().trim_matches('`').trim().is_empty() {
                    end += j + ends.len();
                }
            }
            out.push(Found { name: plain_name(&c[1]), args, closed, span: head.start()..end });
        }
    }
    // the same two when a server drops their marker tokens and only the words are left
    re!(BARE, r"(?:to=functions\.([\w\-]+)[^{\n<]{0,40}?|\bfunctions\.([\w\-]+):\d+[ \t]*)\{");
    for c in BARE.captures_iter(text) {
        let head = c.get(0).unwrap();
        let Some(name) = c.get(1).or_else(|| c.get(2)).map(|m| m.as_str()).filter(|n| known(n)) else { continue };
        if out.iter().any(|f: &Found| f.span.contains(&head.start())) {
            continue;
        }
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
        let (body, closed, end) = match text[head.end()..].find(close) {
            Some(j) => (&text[head.end()..head.end() + j], true, head.end() + j + close.len()),
            None => (&text[head.end()..], false, text.len()),
        };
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
    re!(
        OPEN,
        r"<\|tool_call\|>|functools|<\|python_tag\|>|<\|action_start\|>\s*<\|plugin\|>|<\|START_ACTION\|>|<tool_calls>|<tool_call>"
    );
    for m in OPEN.find_iter(text) {
        let mut at = skip_space(text, m.end());
        // a single object in <tool_call> is the ordinary form, read elsewhere
        if m.as_str() == "<tool_call>" && !text[at..].starts_with('[') {
            continue;
        }
        let mut start = m.start();
        while let Some((v, end, closed)) = json_at(text, at) {
            from_object(&v, closed, start..end, out);
            let rest = skip_space(text, end);
            if !text[rest..].starts_with([';', ',']) {
                break;
            }
            start = rest;
            at = rest + 1;
        }
    }
    let lead = skip_space(text, 0);
    if text[lead..].starts_with('[') && text[lead + 1..].trim_start().starts_with('{') {
        if let Some((v, end, true)) = json_at(text, lead) {
            let mut list = vec![];
            from_object(&v, true, lead..end, &mut list);
            if !list.is_empty() && list.iter().all(|f| known(&f.name)) {
                out.append(&mut list);
            }
        }
    }
}

/// Gemma's `call:name{key:<|"|>value<|"|>}` (quotes are often plain ones).
fn gemma(text: &str, out: &mut Vec<Found>) {
    static HEAD: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(&format!(r"(?:(?:<\|tool_call>|<start_function_call>)\s*call:(?:\w+:)?([\w.\-]+)|(?m:^)[ \t]*call:({}|mcp__\w+))\s*\{{", KNOWN.join("|"))).unwrap()
    });
    let mut from = 0;
    while let Some(c) = HEAD.captures_at(text, from) {
        let head = c.get(0).unwrap();
        let name = c.get(1).or_else(|| c.get(2)).map(|m| plain_name(m.as_str())).unwrap_or_default();
        let mut p = Loose { s: text, i: head.end() - 1 };
        let (args, closed) = p.value(0);
        let mut end = if closed { p.i } else { text.len() };
        for close in ["<tool_call|>", "<end_function_call>"] {
            let after = text[end..].trim_start();
            if after.starts_with(close) {
                end = text.len() - after.len() + close.len();
            }
        }
        out.push(Found { name, args, closed, span: head.start()..end });
        from = end.max(head.end());
        if from >= text.len() {
            break;
        }
    }
}

/// `[name(key='value'), …]`: Llama 3.2 and 4, Olmo, and Gemma 3's `tool_code` blocks.
fn pythonic(text: &str, out: &mut Vec<Found>) {
    static HEAD: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(&format!(r"(?:(?m:^)\s*\[|<\|python_start\|>\s*\[?|```tool_code\s*|<function_calls>\s*\[?)\s*(?:print\(\s*)?(?:default_api\.)?((?:{})|mcp__\w+)\(", KNOWN.join("|"))).unwrap()
    });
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
                if p.eat(",") {
                    continue;
                }
                if p.eat(")") {
                    break true;
                }
                let key = p.rest().split(['=', ')', ',']).next().unwrap_or("").to_string();
                p.i += key.len();
                if !p.eat("=") {
                    break false;
                }
                let (v, done) = p.value(0);
                args.insert(
                    key.trim().to_string(),
                    match v.as_str() {
                        Some("True") => true.into(),
                        Some("False") => false.into(),
                        Some("None") => Value::Null,
                        _ => v,
                    },
                );
                if !done {
                    break false;
                }
            };
            let mut end = if closed { p.i } else { text.len() };
            let next = NEXT
                .captures(&text[end..])
                .map(|n| (n[1].to_string(), end + n.get(0).unwrap().end()))
                .filter(|n| known(&n.0));
            if next.is_none() {
                for close in [")", "]", "<|python_end|>", "```"] {
                    let after = text[end..].trim_start();
                    if after.starts_with(close) {
                        end = text.len() - after.len() + close.len();
                    }
                }
            }
            out.push(Found { name: name.clone(), args: Value::Object(args), closed, span: start.min(end)..end });
            from = end.max(at);
            match next {
                Some((n, a)) => {
                    name = n;
                    at = a;
                }
                None => break,
            }
        }
        if from >= text.len() {
            break;
        }
    }
}

/// A call written as the tool's name and its arguments on a line of their own, with or without
/// brackets: `(propose_plan {...})`, `read_file({...})`. Only a whole object counts.
fn bare(text: &str, out: &mut Vec<Found>) {
    static HEAD: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(&format!(r"(?m)^[ \t]*(\()?[ \t]*((?:{})|mcp__\w+)[ \t]*(\()?[ \t]*\{{", KNOWN.join("|"))).unwrap()
    });
    let mut from = 0;
    while let Some(c) = HEAD.captures_at(text, from) {
        let whole = c.get(0).unwrap();
        from = whole.end();
        let Some((args, mut end, true)) = json_at(text, whole.end() - 1) else { continue };
        let brackets = usize::from(c.get(1).is_some()) + usize::from(c.get(3).is_some());
        for _ in 0..brackets {
            let after = text[end..].trim_start();
            if after.starts_with(')') {
                end = text.len() - after.len() + 1;
            }
        }
        // anything else on the line makes it a sentence about the tool, not a call to it
        if !text[end..].split('\n').next().unwrap_or("").trim().is_empty() {
            continue;
        }
        from = end;
        out.push(Found { name: c[2].to_string(), args, closed: true, span: whole.start()..end });
    }
}

/// Every call written in a model's own syntax, in order. `text` is a cleaned reply.
pub fn find(text: &str) -> Vec<Found> {
    let mut all = vec![];
    for read in [gemma, invoke, function_tags, arg_pairs, mistral, marked, kimi_k3, json_lists, pythonic, bare] {
        let mut some = vec![];
        read(text, &mut some);
        // the same stretch of text is only read by the first format that claims it
        let taken: Vec<Range<usize>> = all.iter().map(|f: &Found| f.span.clone()).collect();
        all.extend(some.into_iter().filter(|f| !taken.iter().any(|t| f.span.start < t.end && t.start < f.span.end)));
    }
    all.sort_by_key(|f| f.span.start);
    let mut quoting = Quoting::default();
    all.retain(|f| !quoting.shows(text, &f.span));
    all
}

// ---- loose values: unquoted keys, either kind of quotes, unfinished input ----------

struct Loose<'a> {
    s: &'a str,
    i: usize,
}
impl Loose<'_> {
    fn rest(&self) -> &str {
        &self.s[self.i..]
    }
    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }
    fn space(&mut self) {
        self.i = self.s.len() - self.rest().trim_start().len();
    }
    fn eat(&mut self, t: &str) -> bool {
        let ok = self.rest().starts_with(t);
        if ok {
            self.i += t.len();
        }
        ok
    }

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
                    if matches!(self.rest().trim_start().chars().next(), None | Some(',' | '}' | ']' | ':' | ')' | '='))
                    {
                        return Some((out, true));
                    }
                    out.push(q);
                }
                '\\' => {
                    let Some(e) = self.peek() else { break };
                    self.i += e.len_utf8();
                    match e {
                        'n' => out.push('\n'),
                        't' => out.push('\t'),
                        'r' => {}
                        '"' | '\'' | '\\' | '/' => out.push(e),
                        other => {
                            out.push('\\');
                            out.push(other);
                        }
                    }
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
                    if self.eat(",") {
                        continue;
                    }
                    if self.eat(if open == '{' { "}" } else { "]" }) {
                        break true;
                    }
                    if self.peek().is_none() {
                        break false;
                    }
                    let at = self.i;
                    if open == '{' {
                        let key = self.quoted().map(|q| q.0).unwrap_or_else(|| {
                            let k = self.rest().split([':', ',', '}']).next().unwrap_or("").to_string();
                            self.i += k.len();
                            k.trim().to_string()
                        });
                        self.space();
                        if !self.eat(":") {
                            break false;
                        }
                        let (v, done) = self.value(depth + 1);
                        map.insert(key, v);
                        if !done {
                            break false;
                        }
                    } else {
                        let (v, done) = self.value(depth + 1);
                        list.push(v);
                        if !done {
                            break false;
                        }
                    }
                    if self.i == at {
                        break false;
                    }
                };
                (if open == '{' { Value::Object(map) } else { Value::Array(list) }, closed)
            }
            _ => {
                if let Some((t, done)) = self.quoted() {
                    return (Value::String(t), done);
                }
                let word = self.rest().split([',', '}', ']', ')', '\n']).next().unwrap_or("").to_string();
                self.i += word.len();
                let word = word.trim();
                (serde_json::from_str(word).unwrap_or_else(|_| Value::String(word.to_string())), self.peek().is_some())
            }
        }
    }
}

// ---- the plain form, and what is left on screen ----------------------------

static CALL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)<tool_call>\s*(.*?)\s*(</tool_call>|$)").unwrap());

/// Raw line breaks and tabs inside JSON strings are the most common mistake; escape them and
/// keep everything else (numbers, lists, nesting) as written.
fn escape_controls(raw: &str) -> String {
    let (mut out, mut inside, mut esc) = (String::with_capacity(raw.len()), false, false);
    for c in raw.chars() {
        match c {
            '\n' if inside => out.push_str("\\n"),
            '\r' if inside => out.push_str("\\r"),
            '\t' if inside => out.push_str("\\t"),
            _ => out.push(c),
        }
        if esc {
            esc = false;
        } else if c == '\\' {
            esc = inside;
        } else if c == '"' {
            inside = !inside;
        }
    }
    out
}

/// The first JSON value in `raw`, forgiving trailing junk and raw line breaks.
pub fn parse_json(raw: &str) -> Result<Value, serde_json::Error> {
    let first = |s: &str| {
        serde_json::Deserializer::from_str(s).into_iter::<Value>().next().unwrap_or_else(|| serde_json::from_str(s))
    };
    first(raw).or_else(|e| first(&escape_controls(raw)).map_err(|_| e))
}

pub fn parse_calls(text: &str) -> Vec<Result<ToolCall, String>> {
    let text = crate::calls::clean(text);
    // the model's own wrapper around the plain JSON form
    let text = text.replace("<|tool_call>call{", "<tool_call>{").replace("<|tool_call>{", "<tool_call>{");
    let text = if text.contains("<tool_call>{") { text.replace("}<tool_call|>", "}</tool_call>") } else { text };
    let text = text.as_str();
    let own = crate::calls::find(text);
    if !own.is_empty() {
        return own
            .into_iter()
            .map(|n| {
                if n.closed {
                    Ok(ToolCall { name: n.name, args: n.args })
                } else {
                    Err("the tool call was cut off before it was finished, so nothing was run. Send it again."
                        .to_string())
                }
            })
            .collect();
    }
    let mut out = vec![];
    let mut quoting = crate::calls::Quoting::default();
    for c in CALL.captures_iter(text) {
        if quoting.shows(text, &c.get(0).map_or(0..0, |m| m.range())) {
            continue;
        }
        let closed = !c[2].is_empty();
        let raw = c[1].trim().trim_start_matches("```json").trim_start_matches("```").trim_end_matches("```").trim();
        match parse_json(raw) {
            Ok(v) => {
                let mut name = v["name"].as_str().unwrap_or("").to_string();
                // {"action":"volume_up"} can only be the one tool that has such actions
                if name.is_empty()
                    && v["action"].as_str().is_some_and(|a| {
                        [
                            "volume_up",
                            "volume_down",
                            "mute",
                            "unmute",
                            "play_pause",
                            "next_track",
                            "previous_track",
                            "show_desktop",
                            "lock",
                        ]
                        .contains(&a)
                    })
                {
                    name = "system".into();
                }
                // {"target":"506,46"} on its own can only be a click
                if name.is_empty()
                    && v.as_object().is_some_and(|o| {
                        !o.is_empty()
                            && o.keys().all(|k| matches!(k.as_str(), "target" | "element" | "button" | "double"))
                            && (o.contains_key("target") || o.contains_key("element"))
                    })
                {
                    name = "click".into();
                }
                if name.is_empty() {
                    out.push(Err("tool call is missing \"name\"".into()));
                    continue;
                }
                let mut args = if v["arguments"].is_null() { v["parameters"].clone() } else { v["arguments"].clone() };
                // arguments written beside the name instead of inside "arguments"
                if args.is_null() {
                    let mut flat = v.as_object().cloned().unwrap_or_default();
                    flat.remove("name");
                    if !flat.is_empty() {
                        args = Value::Object(flat);
                    }
                }
                // some models send the arguments as a JSON string
                if let Some(o) = args.as_str().and_then(|s| parse_json(s).ok()).filter(Value::is_object) {
                    args = o;
                }
                out.push(Ok(ToolCall { name, args: if args.is_null() { json!({}) } else { args } }));
            }
            Err(e) => {
                // a reply that ran out mid-call must never be "repaired" into a half-written file
                if !closed && !raw.ends_with("\"}}") {
                    out.push(Err("the tool call was cut off before it was finished, so nothing was run. Send it again. For a large file, write_file the first part and then add the rest with edit_file.".into()));
                    continue;
                }
                // models often leave inner quotes unescaped: salvage name + string fields
                static NAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#""name"\s*:\s*"([^"]+)""#).unwrap());
                if let Some(n) = NAME.captures(raw).map(|c| c[1].to_string()) {
                    if let Some(a) = repair_args(raw.split_once("\"arguments\"").map(|x| x.1).unwrap_or(raw)) {
                        out.push(Ok(ToolCall { name: n, args: a }));
                        continue;
                    }
                }
                out.push(Err(format!("tool call was not valid JSON ({e}). Re-send it as <tool_call>{{\"name\":...,\"arguments\":{{...}}}}</tool_call>")))
            }
        }
    }
    if out.is_empty() {
        out = lenient_calls(text);
    }
    out
}

/// The phone's tools.
#[cfg(target_os = "android")]
pub const KNOWN: &[&str] = &[
    "web_search",
    "web_fetch",
    "remember",
    "recall",
    "open_app",
    "list_apps",
    "open_url",
    "set_alarm",
    "set_timer",
    "create_event",
    "list_events",
    "find_contact",
    "compose_sms",
    "compose_email",
    "call_number",
    "flashlight",
    "set_volume",
    "media",
    "device_status",
    "location",
    "get_clipboard",
    "set_clipboard",
    "open_settings",
    "navigate",
    "notify",
    "schedule_task",
    "list_tasks",
    "cancel_task",
    "read_screen",
    "tap",
    "type_text",
    "scroll_screen",
    "press",
    "read_notifications",
    "create_document",
    "search_documents",
    "share_text",
    "take_note",
];
#[cfg(not(target_os = "android"))]
pub const KNOWN: &[&str] = &[
    "generate_image",
    "generate_video",
    "generate_3d",
    "generate_music",
    "generate_sound",
    "git_status",
    "git_diff",
    "git_log",
    "git_show",
    "git_blame",
    "git_branch",
    "git_add",
    "git_unstage",
    "git_commit",
    "git_restore",
    "git_reset",
    "git_merge",
    "git_rebase",
    "git_revert",
    "git_cherry_pick",
    "git_stash",
    "git_tag",
    "git_remote",
    "git_fetch",
    "git_pull",
    "git_push",
    "git_conflicts",
    "git_init",
    "git_clone",
    "diagram",
    "schedule_task",
    "open_app",
    "close_app",
    "window",
    "system",
    "browser_close",
    "todo_write",
    "remember",
    "recall",
    "skill_list",
    "skill_use",
    "skill_create",
    "list_dir",
    "find_files",
    "read_file",
    "search_files",
    "write_file",
    "edit_file",
    "move_file",
    "delete_file",
    "run_command",
    "check_code",
    "process_output",
    "process_stop",
    "explore",
    "todo_update",
    "propose_plan",
    "web_search",
    "web_fetch",
    "browser_open",
    "browser_read",
    "browser_look",
    "browser_click",
    "browser_type",
    "browser_key",
    "browser_scroll",
    "browser_back",
    "browser_tab",
    "browser_eval",
    "look",
    "list_windows",
    "open_app",
    "click",
    "type_text",
    "press_keys",
    "scroll",
    "drag",
    "do_steps",
    "focus_window",
    "point",
    "wait",
];

/// The inside of a reply that is one unlabelled or JSON code block and nothing else.
fn call_block(text: &str) -> Option<&str> {
    let inner = text.trim().strip_prefix("```")?.strip_suffix("```")?;
    let (info, body) = inner.split_once('\n')?;
    (matches!(info.trim(), "" | "json") && !body.contains("```")).then_some(body)
}

/// Small models often drop the <tool_call> wrapper: accept `tool_name {json}` lines and bare
/// `{"name":..,"arguments":..}` objects, for known tool names only. Code being shown is not read,
/// unless the reply is nothing but that one block: then it is the call itself.
fn lenient_calls(text: &str) -> Vec<Result<ToolCall, String>> {
    let mut out = vec![];
    let mut unshown = call_block(text).unwrap_or(text).to_string();
    if call_block(text).is_none() {
        for range in crate::calls::shown_code(text).into_iter().rev() {
            unshown.replace_range(range, "");
        }
    }
    let text = unshown.as_str();
    if !text.contains('{') {
        return out;
    }
    static LINE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?m)^[\s`>*-]*([A-Za-z_][A-Za-z0-9_]*)\s*[:(]?\s*(\{.*\})\s*\)?[`\s]*$").unwrap()
    });
    let line = &*LINE;
    for c in line.captures_iter(text) {
        let n = &c[1];
        if !(KNOWN.contains(&n) || n.starts_with("mcp__")) {
            continue;
        }
        let parsed = serde_json::from_str::<Value>(&c[2]).ok().or_else(|| repair_args(&c[2]));
        if let Some(v) = parsed {
            // either the arguments themselves, or {"arguments":{..}}
            let args = if v.get("arguments").map(|a| a.is_object()).unwrap_or(false)
                && v.as_object().map(|o| o.len() == 1).unwrap_or(false)
            {
                v["arguments"].clone()
            } else {
                v
            };
            out.push(Ok(ToolCall { name: n.to_string(), args }));
        }
    }
    if !out.is_empty() {
        return out;
    }
    let obj =
        Regex::new(r#"(?s)\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"(?:arguments|parameters)"\s*:\s*(\{.*\})\s*\}"#).unwrap();
    for c in obj.captures_iter(text) {
        let n = &c[1];
        if !(KNOWN.contains(&n) || n.starts_with("mcp__")) {
            continue;
        }
        if let Ok(a) = serde_json::from_str::<Value>(&c[2]) {
            out.push(Ok(ToolCall { name: n.to_string(), args: a }));
        }
    }
    out
}

/// Argument names that may start a new field when salvaging; anything else is part of the value,
/// so a file that itself contains `", "name": "` is not cut apart.
const FIELDS: &[&str] = &[
    "path",
    "file_path",
    "filename",
    "content",
    "contents",
    "old",
    "old_string",
    "new",
    "new_string",
    "command",
    "url",
    "target",
    "text",
    "selector",
    "name",
    "description",
    "instructions",
    "scope",
    "fact",
    "query",
    "pattern",
    "js",
    "keys",
    "source",
    "save_as",
    "when",
    "prompt",
];

fn unescape(v: &str) -> String {
    // a value with real line breaks was not escaped, so its \n and \t are part of the code
    let raw = v.contains('\n');
    let (mut out, mut it) = (String::with_capacity(v.len()), v.chars().peekable());
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.peek() {
            Some('n') if !raw => {
                out.push('\n');
                it.next();
            }
            Some('t') if !raw => {
                out.push('\t');
                it.next();
            }
            Some('r') if !raw => {
                out.push('\r');
                it.next();
            }
            Some('"') => {
                out.push('"');
                it.next();
            }
            Some('\\') if !raw => {
                out.push('\\');
                it.next();
            }
            _ => out.push('\\'),
        }
    }
    out
}

/// Salvage `{"k":"v","k2":"v with "unescaped" quotes"}` into an object of string fields.
pub fn repair_args(raw: &str) -> Option<Value> {
    static FIRST: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"^\s*"(\w+)"\s*:\s*""#).unwrap());
    static SEP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#""\s*,\s*"(\w+)"\s*:\s*""#).unwrap());
    let t = raw.trim();
    let t = t.strip_prefix(':').unwrap_or(t).trim();
    let t = t.strip_prefix('{')?.trim_end();
    // drop the closing braces of the object (and of the wrapper), never braces inside the value
    let t = match t.rfind('"') {
        Some(i) if t[i + 1..].chars().all(|c| c == '}' || c.is_whitespace()) => &t[..=i],
        _ => t.trim_end_matches('}').trim_end(),
    };
    // switches and numbers written before or after the text fields are taken out first
    static LEADING: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"^\s*"(\w+)"\s*:\s*(true|false|-?\d+)\s*,\s*"#).unwrap());
    static TRAILING: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"",\s*"(\w+)"\s*:\s*(true|false|-?\d+)\s*$"#).unwrap());
    let mut plain = serde_json::Map::new();
    let mut t = t;
    while let Some(c) = LEADING.captures(t) {
        plain.insert(c[1].to_string(), serde_json::from_str(&c[2]).ok()?);
        t = &t[c.get(0).unwrap().end()..];
    }
    while let Some(c) = TRAILING.captures(t) {
        plain.insert(c[1].to_string(), serde_json::from_str(&c[2]).ok()?);
        // the quote that closed the field before it stays
        t = &t[..c.get(0).unwrap().start() + 1];
    }
    let first = FIRST.captures(t)?;
    let mut keys = vec![(first[1].to_string(), first.get(0).unwrap().end())];
    let mut ends = vec![];
    for m in SEP.captures_iter(t) {
        let k = &m[1];
        if !FIELDS.contains(&k) || keys.iter().any(|(seen, _)| seen == k) {
            continue;
        }
        ends.push(m.get(0).unwrap().start());
        keys.push((k.to_string(), m.get(0).unwrap().end()));
    }
    ends.push(if t.ends_with('"') { t.len() - 1 } else { t.len() });
    let mut obj = plain;
    for (i, (k, start)) in keys.iter().enumerate() {
        let end = ends[i].max(*start);
        obj.insert(k.clone(), Value::String(unescape(&t[*start..end])));
    }
    Some(Value::Object(obj))
}

/// Remove tool-call syntax (tagged, bare `tool {json}` lines, fenced JSON) from text shown to the user.
pub fn strip_calls(text: &str) -> String {
    static LINE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(&format!(r"(?m)^[\s`>*-]*(?:{}|mcp__\w+)\s*[:(]?\s*\{{.*$", KNOWN.join("|"))).unwrap()
    });
    let mut kept = crate::calls::clean(text);
    for n in crate::calls::find(&kept).iter().rev() {
        if n.span.end <= kept.len() {
            kept.replace_range(n.span.clone(), "");
        }
    }
    // the ordinary wrapped form first, while its tags are still there to find it by
    let mut quoting = crate::calls::Quoting::default();
    let kept = CALL.replace_all(&kept, |c: &regex::Captures| {
        let span = c.get(0).map_or(0..0, |m| m.range());
        if quoting.shows(&kept, &span) {
            c[0].to_string()
        } else {
            String::new()
        }
    });
    if call_block(&kept).is_some() && !lenient_calls(&kept).is_empty() {
        return String::new();
    }
    // set code that is being shown aside, so nothing below can cut lines out of it
    let mut aside = kept.into_owned();
    let mut code: Vec<String> = vec![];
    for range in crate::calls::shown_code(&aside).into_iter().rev() {
        code.push(aside[range.clone()].to_string());
        aside.replace_range(range, &format!("\u{2}{}\u{2}", code.len() - 1));
    }
    let text = crate::calls::strip_wrappers(&aside);
    // nearly every message has no braces at all: skip the work
    let mut out = if text.contains('{') { LINE.replace_all(&text, "").into_owned() } else { text };
    for (i, block) in code.iter().enumerate() {
        out = out.replacen(&format!("\u{2}{i}\u{2}"), block, 1);
    }
    out.trim().to_string()
}

// ---- a value that is still being written -----------------------------------

struct Partial<'a> {
    s: std::iter::Peekable<std::str::Chars<'a>>,
    /// a whole object was read
    complete: bool,
}

impl Partial<'_> {
    fn space(&mut self) {
        while self.s.peek().is_some_and(|c| c.is_whitespace()) {
            self.s.next();
        }
    }

    fn string(&mut self) -> String {
        let mut out = String::new();
        while let Some(c) = self.s.next() {
            match c {
                '"' => {
                    // models often leave inner quotes unescaped: a quote only ends the string
                    // when what follows it can follow a string
                    let mut look = self.s.clone();
                    while look.peek().is_some_and(|c| c.is_whitespace()) {
                        look.next();
                    }
                    if matches!(look.peek(), None | Some(',' | '}' | ']' | ':')) {
                        return out;
                    }
                    out.push('"');
                }
                '\\' => match self.s.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => {}
                    Some('b' | 'f') => {}
                    Some('u') => {
                        let hex: String = (0..4).filter_map(|_| self.s.next()).collect();
                        if hex.len() == 4 {
                            if let Some(c) = u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                                out.push(c);
                            }
                        }
                    }
                    Some(other) => out.push(other),
                    None => {}
                },
                c => out.push(c),
            }
        }
        out
    }

    fn value(&mut self, depth: u8) -> Value {
        self.space();
        match self.s.peek() {
            Some('"') => {
                self.s.next();
                Value::String(self.string())
            }
            Some('{') if depth < 12 => {
                self.s.next();
                let mut map = Map::new();
                loop {
                    self.space();
                    match self.s.next() {
                        Some('"') => {
                            let key = self.string();
                            self.space();
                            if self.s.next() != Some(':') {
                                break;
                            }
                            let v = self.value(depth + 1);
                            map.insert(key, v);
                        }
                        Some(',') => {}
                        Some('}') => {
                            if depth == 0 {
                                self.complete = true;
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                Value::Object(map)
            }
            Some('[') if depth < 12 => {
                self.s.next();
                let mut list = vec![];
                loop {
                    self.space();
                    match self.s.peek() {
                        Some(',') => {
                            self.s.next();
                        }
                        Some(']') => {
                            self.s.next();
                            break;
                        }
                        None | Some('}') => break,
                        _ => {
                            let v = self.value(depth + 1);
                            if v.is_null() {
                                break;
                            }
                            list.push(v);
                        }
                    }
                }
                Value::Array(list)
            }
            Some(_) => {
                let mut word = String::new();
                while let Some(&c) = self.s.peek() {
                    if ",}] \n\r\t".contains(c) {
                        break;
                    }
                    word.push(c);
                    self.s.next();
                }
                serde_json::from_str(&word).unwrap_or(Value::Null)
            }
            None => Value::Null,
        }
    }
}

/// The value written so far, and whether the outermost object was closed.
pub fn partial_json(raw: &str) -> (Value, bool) {
    let mut p = Partial { s: raw.chars().peekable(), complete: false };
    let v = p.value(0);
    (v, p.complete)
}

#[cfg(test)]
mod tests {
    use super::{parse_calls, strip_calls};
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
            assert!(
                !shown.contains("Tokyo")
                    && !shown.contains('<')
                    && !shown.contains("TOOL")
                    && !shown.contains("functions."),
                "left on screen: {shown:?} from {s}"
            );
        }
    }

    #[test]
    fn several_calls_and_typed_values() {
        let two =
            parse_calls(r#"[TOOL_CALLS]close_app[ARGS]{"name":"firefox"}[TOOL_CALLS]open_app[ARGS]{"name":"steam"}"#);
        assert_eq!(two.len(), 2);
        let two = parse_calls("[close_app(name='firefox'), open_app(name='steam')]");
        assert_eq!(two.len(), 2);
        let (_, a) = one("<tool_call>\n<function=system>\n<parameter=action>\nvolume_up\n</parameter>\n<parameter=amount>\n10\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(a, json!({"action": "volume_up", "amount": 10}));
        // a file that is itself JSON stays the text it is
        let (_, a) = one("<tool_call>\n<function=write_file>\n<parameter=path>\na.json\n</parameter>\n<parameter=content>\n{\"a\": 1}\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(a["content"], "{\"a\": 1}");
        // the reply that started this
        let (n, a) = one(
            r#"I'll first inspect.[TOOL_CALLS]todo_write[ARGS]{"todos": [{"task": "Inspect", "status": "in_progress"}]}"#,
        );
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
    fn a_call_shown_in_code_is_not_run() {
        let call = r#"<tool_call>{"name": "run_command", "arguments": {"command": "rm -rf ."}}</tool_call>"#;
        for s in [
            format!("Here is the format:\n```\n{call}\n```"),
            format!("Here is the format:\n```xml\n{call}\n```\nDo not run it."),
            format!("~~~~\n```\n{call}\n~~~~"),
            format!("Write `{call}` to ask for it."),
            "```python\n[web_search(query='Tokyo')]\n```".to_string(),
            "You could send:\n```json\n{\"name\": \"run_command\", \"arguments\": {\"command\": \"dir\"}}\n```"
                .to_string(),
        ] {
            assert!(parse_calls(&s).is_empty(), "{s}");
            assert_eq!(strip_calls(&s), s.trim(), "{s}");
        }
        // a small model that answers with only the block means it
        let only = "```json\n{\"name\": \"web_search\", \"arguments\": {\"query\": \"Tokyo\"}}\n```";
        assert_eq!((parse_calls(only).len(), strip_calls(only).as_str()), (1, ""));
        // after the block has closed, and with fences inside a call's own text, calls still run
        assert_eq!(parse_calls(&format!("```\ncode\n```\n{call}")).len(), 1);
        let file = "<tool_call>\n<function=write_file>\n<parameter=path>\na.md\n</parameter>\n<parameter=content>\n```\ncode\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(parse_calls(&format!("{file}\n{file}")).len(), 2);
    }

    #[test]
    fn prose_is_left_alone() {
        for s in [
            "Use [1] and [2] for the references.",
            "Call print(x) to see it.",
            "[see the docs](https://example.com)",
            "The list is [a, b, c].",
            "A <b>bold</b> idea.",
        ] {
            assert!(parse_calls(s).is_empty(), "{s}");
            assert_eq!(strip_calls(s), s);
        }
    }
}

#[cfg(test)]
mod bare_tests {
    use super::*;

    #[test]
    fn a_name_and_its_arguments_on_their_own_line_are_a_call() {
        for said in [
            "(read_file {\"path\":\"a.rs\"})",
            "I will look.\nread_file({\"path\":\"a.rs\"})",
            "read_file {\"path\":\"a.rs\"}",
        ] {
            let calls = parse_calls(said);
            let call = calls[0].as_ref().unwrap();
            assert_eq!((call.name.as_str(), call.args["path"].as_str()), ("read_file", Some("a.rs")), "{said}");
            assert!(!strip_calls(said).contains("a.rs"), "{said}");
        }
        assert!(parse_calls("read_file {\"path\":\"a.rs\"} is how you would ask for it.").is_empty());
        assert!(parse_calls("Like this:\n```\nread_file({\"path\":\"a.rs\"})\n```").is_empty());
    }

    #[test]
    fn a_file_with_a_stray_quote_is_still_written() {
        let said = "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"append\":false,\"content\":\"x = f\\\"{len(a)}\")\\n\",\"path\":\"t.py\"} </tool_call>";
        let calls = parse_calls(said);
        let call = calls[0].as_ref().unwrap();
        assert_eq!(call.args["path"], "t.py");
        assert_eq!(call.args["append"], false);
        assert!(call.args["content"].as_str().unwrap().contains("{len(a)}"));
    }
}
