//! A2UI (https://a2ui.org), protocol 1.0: the model describes an interface as data and Nightperch
//! draws it with its own controls. Nothing in it is run as code. The older 0.9 spellings (`path`,
//! `call`, `checks`) and the shortcuts small models take are accepted too.
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Limits that keep a runaway reply from filling the screen or the stack.
const MAX_COMPONENTS: usize = 600;
pub const MAX_DEPTH: usize = 24;
pub const MAX_ITEMS: usize = 200;

pub const TYPES: [&str; 19] = [
    "Text",
    "Image",
    "Icon",
    "Video",
    "AudioPlayer",
    "Row",
    "Column",
    "List",
    "Card",
    "Tabs",
    "Modal",
    "Divider",
    "Button",
    "TextField",
    "CheckBox",
    "ChoicePicker",
    "Slider",
    "DateTimeInput",
    "Mermaid",
];

#[derive(Clone, Debug, Default)]
pub struct Surface {
    pub id: String,
    /// the reply it was created in, which is where it is shown
    pub home: i64,
    pub parts: HashMap<String, Value>,
    pub data: Value,
    pub send_data: bool,
    pub deleted: bool,
}

/// Every surface of the open chat, in the order they were made.
#[derive(Clone, Debug, Default)]
pub struct Store {
    pub surfaces: Vec<Surface>,
    /// what the user typed or picked, by surface key then path; laid over the model's data
    pub edits: BTreeMap<String, BTreeMap<String, Value>>,
    /// which tab is showing, and which modals are open: by surface key and component
    pub tabs: HashMap<String, usize>,
    pub open: HashSet<String>,
    /// web images the user has asked to see
    pub images: HashMap<String, Option<iced::widget::image::Handle>>,
}

pub fn key(s: &Surface) -> String {
    format!("{}:{}", s.home, s.id)
}

impl Store {
    pub fn clear(&mut self) {
        self.surfaces.clear();
        self.tabs.clear();
        self.open.clear();
    }
    pub fn get(&self, k: &str) -> Option<&Surface> {
        self.surfaces.iter().find(|s| key(s) == k)
    }
    /// The surfaces to draw under a reply.
    pub fn at(&self, home: i64) -> impl Iterator<Item = &Surface> {
        self.surfaces.iter().filter(move |s| s.home == home && !s.deleted)
    }

    /// The data as the user sees it: the model's, with their own input laid over it.
    pub fn data(&self, s: &Surface) -> Value {
        let mut d = s.data.clone();
        for (path, v) in self.edits.get(&key(s)).into_iter().flatten() {
            put(&mut d, path, v.clone());
        }
        d
    }

    /// Apply one `a2ui` block written in reply `home`. Returns what was wrong with it, if anything.
    pub fn apply(&mut self, home: i64, block: &str) -> Vec<String> {
        let (messages, mut errors) = read(block);
        let mut touched = vec![];
        for mut m in messages {
            tidy(&mut m);
            if let Some(c) = m.get("createSurface") {
                let id = c["surfaceId"].as_str().unwrap_or("main").to_string();
                // making a surface again replaces it, where the new one was written
                for s in self.surfaces.iter_mut().filter(|s| s.id == id && s.home != home) {
                    s.deleted = true;
                }
                self.surfaces.retain(|s| !(s.id == id && s.home == home));
                let mut s = Surface {
                    id,
                    home,
                    data: c.get("dataModel").cloned().unwrap_or_else(|| json!({})),
                    send_data: c["sendDataModel"] == true,
                    ..Default::default()
                };
                add_parts(&mut s, &c["components"], &mut errors);
                touched.push(key(&s));
                self.surfaces.push(s);
            } else if let Some(u) = m.get("updateComponents") {
                match self.latest(u["surfaceId"].as_str()) {
                    Some(s) => {
                        add_parts(s, &u["components"], &mut errors);
                        touched.push(key(s));
                    }
                    None => {
                        errors.push(format!("updateComponents for a surface that does not exist: {}", u["surfaceId"]))
                    }
                }
            } else if let Some(u) = m.get("updateDataModel") {
                let path = u["path"].as_str().unwrap_or("/").to_string();
                let Some(s) = self.latest(u["surfaceId"].as_str()) else {
                    errors.push(format!("updateDataModel for a surface that does not exist: {}", u["surfaceId"]));
                    continue;
                };
                put(&mut s.data, &path, u["value"].clone());
                // the model's newer value wins over what was typed before
                let k = key(s);
                let under = path.trim_end_matches('/').to_string();
                if let Some(e) = self.edits.get_mut(&k) {
                    e.retain(|p, _| !(under.is_empty() || p == &under || p.starts_with(&format!("{under}/"))));
                }
            } else if let Some(d) = m.get("deleteSurface") {
                if let Some(s) = self.latest(d["surfaceId"].as_str()) {
                    s.deleted = true;
                }
            }
        }
        for k in touched {
            if let Some(s) = self.get(&k).filter(|s| !s.deleted) {
                errors.extend(check_tree(s));
            }
        }
        errors.dedup();
        errors
    }

    fn latest(&mut self, id: Option<&str>) -> Option<&mut Surface> {
        match id {
            Some(id) => self.surfaces.iter_mut().rev().find(|s| s.id == id && !s.deleted),
            None => self.surfaces.iter_mut().rev().find(|s| !s.deleted),
        }
    }
}

/// The messages in a block: an array, one object, or one after another (JSON lines). A block still
/// being written yields the messages that are complete so far.
pub fn read(block: &str) -> (Vec<Value>, Vec<String>) {
    let mut values = vec![];
    let mut errors = vec![];
    let text = block.trim();
    let mut stream = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    loop {
        match stream.next() {
            Some(Ok(v)) => values.push(v),
            Some(Err(e)) => {
                if !e.is_eof() {
                    match crate::tools::parse_json(text) {
                        Ok(v) if values.is_empty() => values.push(v),
                        _ => errors.push(format!("the JSON could not be read: {e}")),
                    }
                }
                break;
            }
            None => break,
        }
        // commas between lines are a common slip
        let rest = text[stream.byte_offset()..].trim_start();
        if let Some(r) = rest.strip_prefix(',') {
            let (more, errs) = read(r);
            values.extend(more);
            errors.extend(errs);
            break;
        }
    }
    let mut out = vec![];
    for v in values {
        flatten(v, &mut out);
    }
    (out, errors)
}

/// Small models write a binding inside quotes, or `{}` for "nothing yet". Read them as meant.
fn tidy(v: &mut Value) {
    match v {
        Value::String(s) if s.starts_with('{') && s.contains("\"@path\"") => {
            if let Ok(bound @ Value::Object(_)) = serde_json::from_str(s) {
                *v = bound;
            }
        }
        Value::Array(a) => a.iter_mut().for_each(tidy),
        Value::Object(o) => {
            if o.get("value").is_some_and(|x| x.as_object().is_some_and(Map::is_empty)) {
                o.remove("value");
            }
            o.values_mut().for_each(tidy);
        }
        _ => {}
    }
}

fn flatten(v: Value, out: &mut Vec<Value>) {
    match v {
        Value::Array(a) => {
            for x in a {
                flatten(x, out)
            }
        }
        Value::Object(mut o) => {
            if let Some(m) = o.remove("messages") {
                return flatten(m, out);
            }
            if ["createSurface", "updateComponents", "updateDataModel", "deleteSurface"]
                .iter()
                .any(|k| o.contains_key(*k))
            {
                out.push(Value::Object(o));
            }
            // the envelope left off: just the surface itself
            else if o.contains_key("components") {
                let id = o.get("surfaceId").cloned().unwrap_or_else(|| json!("main"));
                out.push(json!({"createSurface": {"surfaceId": id, "components": o.get("components"), "dataModel": o.get("dataModel").or_else(|| o.get("data")).cloned().unwrap_or_else(|| json!({}))}}));
            }
        }
        _ => {}
    }
}

fn add_parts(s: &mut Surface, list: &Value, errors: &mut Vec<String>) {
    let mut made = 0;
    let items: Vec<Value> = match list {
        Value::Array(a) => a.clone(),
        Value::Object(m) => m
            .iter()
            .map(|(id, v)| {
                let mut v = v.clone();
                v["id"] = json!(id);
                v
            })
            .collect(),
        _ => return,
    };
    for c in items {
        place(s, c, &mut made, errors, 0);
    }
}

/// Store a component, lifting any written inline inside it out to its own entry.
fn place(s: &mut Surface, mut c: Value, made: &mut usize, errors: &mut Vec<String>, depth: usize) -> Option<String> {
    if depth > MAX_DEPTH || s.parts.len() >= MAX_COMPONENTS {
        return None;
    }
    let kind = c["component"].as_str().or_else(|| c["type"].as_str())?.to_string();
    c["component"] = json!(kind);
    let id = c["id"].as_str().map(String::from).unwrap_or_else(|| {
        *made += 1;
        format!("{kind}_{}_{}", s.parts.len(), made)
    });
    c["id"] = json!(id);
    if !TYPES.contains(&kind.as_str()) {
        errors.push(format!("unknown component \"{kind}\" (id {id})"));
    }
    for k in ["child", "trigger", "content"] {
        if c[k].is_object() {
            if let Some(n) = place(s, c[k].clone(), made, errors, depth + 1) {
                c[k] = json!(n);
            }
        }
    }
    if let Some(list) = c["children"].as_array().cloned() {
        let ids: Vec<Value> = list
            .into_iter()
            .filter_map(|x| if x.is_object() { place(s, x, made, errors, depth + 1).map(Value::from) } else { Some(x) })
            .collect();
        c["children"] = Value::Array(ids);
    }
    if let Some(mut tabs) = c["tabs"].as_array().cloned() {
        for t in &mut tabs {
            if t["child"].is_object() {
                if let Some(n) = place(s, t["child"].clone(), made, errors, depth + 1) {
                    t["child"] = json!(n);
                }
            }
        }
        c["tabs"] = Value::Array(tabs);
    }
    // a button or card given its words directly
    if matches!(kind.as_str(), "Button" | "Card") && c["child"].is_null() {
        if let Some(words) = c["label"].as_str().or_else(|| c["text"].as_str()).map(String::from) {
            let child = format!("{id}_label");
            s.parts.insert(child.clone(), json!({"id": child, "component": "Text", "text": words}));
            c["child"] = json!(child);
        }
    }
    s.parts.insert(id.clone(), c);
    Some(id)
}

fn refs(c: &Value) -> Vec<String> {
    let mut out: Vec<String> =
        ["child", "trigger", "content"].iter().filter_map(|k| c[*k].as_str().map(String::from)).collect();
    out.extend(c["children"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(String::from)));
    out.extend(c["children"]["componentId"].as_str().map(String::from));
    out.extend(c["tabs"].as_array().into_iter().flatten().filter_map(|t| t["child"].as_str().map(String::from)));
    // `content` of a Text is words, not a reference
    if c["component"] != "Modal" {
        out.retain(|r| Some(r.as_str()) != c["content"].as_str());
    }
    out
}

fn check_tree(s: &Surface) -> Vec<String> {
    let mut out = vec![];
    if !s.parts.contains_key("root") {
        out.push(format!("surface \"{}\" has no component with id \"root\"", s.id));
    }
    for (id, c) in &s.parts {
        for r in refs(c) {
            if !s.parts.contains_key(&r) {
                out.push(format!("component \"{id}\" refers to \"{r}\", which was never defined"));
            }
        }
    }
    out.sort();
    out.truncate(6);
    out
}

// ------------------------------------------------------------------ data

/// A path inside a template is relative to the item it is drawing.
pub fn absolute(path: &str, scope: &str) -> String {
    let joined = if path.starts_with('/') {
        path.to_string()
    } else if path.is_empty() || path == "." {
        scope.to_string()
    } else {
        format!("{scope}/{path}")
    };
    let parts: Vec<&str> = joined.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    format!("/{}", parts.join("/"))
}

fn lookup<'a>(data: &'a Value, path: &str) -> Option<&'a Value> {
    if path == "/" {
        Some(data)
    } else {
        data.pointer(path)
    }
}

/// Set a value by JSON pointer, making the way there; null removes it.
pub fn put(data: &mut Value, path: &str, value: Value) {
    let parts: Vec<String> =
        path.split('/').filter(|p| !p.is_empty()).map(|p| p.replace("~1", "/").replace("~0", "~")).collect();
    let Some((last, way)) = parts.split_last() else {
        *data = value;
        return;
    };
    let mut at = data;
    for p in way {
        if let (true, Ok(i)) = (at.is_array(), p.parse::<usize>()) {
            let a = at.as_array_mut().unwrap();
            if i >= a.len() {
                if i > MAX_ITEMS {
                    return;
                }
                a.resize(i + 1, json!({}));
            }
            at = &mut a[i];
        } else {
            if !at.is_object() {
                *at = json!({});
            }
            at = at.as_object_mut().unwrap().entry(p.clone()).or_insert_with(|| json!({}));
        }
    }
    if let (true, Ok(i)) = (at.is_array(), last.parse::<usize>()) {
        let a = at.as_array_mut().unwrap();
        if i < a.len() {
            if value.is_null() {
                a.remove(i);
            } else {
                a[i] = value;
            }
        } else if !value.is_null() && i <= MAX_ITEMS {
            a.resize(i, Value::Null);
            a.push(value);
        }
        return;
    }
    if !at.is_object() {
        *at = json!({});
    }
    let o = at.as_object_mut().unwrap();
    if value.is_null() {
        o.remove(last);
    } else {
        o.insert(last.clone(), value);
    }
}

/// The path a value is bound to, if it is a binding.
pub fn bound(v: &Value) -> Option<&str> {
    let o = v.as_object()?;
    if o.contains_key("componentId") {
        return None;
    }
    o.get("@path").or_else(|| (o.len() == 1).then(|| o.get("path")).flatten()).and_then(Value::as_str)
}
fn call_of(v: &Value) -> Option<&str> {
    v.get("@call").or_else(|| v.get("call")).and_then(Value::as_str)
}

pub fn text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Number(n) => match n.as_f64() {
            Some(f) if f.fract() == 0.0 && f.abs() < 1e15 => format!("{}", f as i64),
            _ => n.to_string(),
        },
        other => other.to_string(),
    }
}
pub fn number(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().replace(',', "").parse().ok()))
}
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Bool(b) => *b,
        Value::Object(o) => o.get("valid").and_then(Value::as_bool).unwrap_or(!o.is_empty()),
        Value::String(s) => !s.is_empty() && s != "false",
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::Array(a) => !a.is_empty(),
        Value::Null => false,
    }
}

/// Where a value is being read: the data, and the template item if inside one.
#[derive(Clone, Copy)]
pub struct At<'a> {
    pub data: &'a Value,
    pub scope: &'a str,
    pub index: usize,
}

impl At<'_> {
    pub fn value(&self, v: &Value) -> Value {
        self.eval(v, 0)
    }
    pub fn string(&self, v: &Value) -> String {
        text(&self.value(v))
    }

    fn eval(&self, v: &Value, depth: usize) -> Value {
        if depth > 8 {
            return Value::Null;
        }
        if let Some(p) = bound(v) {
            return lookup(self.data, &absolute(p, self.scope)).cloned().unwrap_or(Value::Null);
        }
        if let Some(name) = call_of(v) {
            let args: Map<String, Value> = v["args"]
                .as_object()
                .into_iter()
                .flatten()
                .map(|(k, a)| (k.clone(), self.eval(a, depth + 1)))
                .collect();
            return self.call(name, &args, depth);
        }
        match v {
            Value::Array(a) => Value::Array(a.iter().map(|x| self.eval(x, depth + 1)).collect()),
            Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), self.eval(x, depth + 1))).collect()),
            other => other.clone(),
        }
    }

    fn call(&self, name: &str, args: &Map<String, Value>, depth: usize) -> Value {
        let get = |k: &str| args.get(k).cloned().unwrap_or(Value::Null);
        let value = get("value");
        match name {
            "@index" | "index" => json!(self.index + number(&get("offset")).unwrap_or(0.0) as usize),
            "required" => json!(match &value {
                Value::Null => false,
                Value::String(s) => !s.trim().is_empty(),
                Value::Array(a) => !a.is_empty(),
                Value::Bool(b) => *b,
                _ => true,
            }),
            "regex" => {
                json!(regex::Regex::new(&text(&get("pattern"))).map(|r| r.is_match(&text(&value))).unwrap_or(false))
            }
            "length" => {
                let n = text(&value).chars().count() as f64;
                json!(number(&get("min")).is_none_or(|m| n >= m) && number(&get("max")).is_none_or(|m| n <= m))
            }
            "numeric" => json!(number(&value).is_some_and(
                |n| number(&get("min")).is_none_or(|m| n >= m) && number(&get("max")).is_none_or(|m| n <= m)
            )),
            "email" => {
                static EMAIL: std::sync::LazyLock<regex::Regex> =
                    std::sync::LazyLock::new(|| regex::Regex::new(r"^[^@\s]+@[^@\s]+\.[^@\s]+$").unwrap());
                json!(EMAIL.is_match(&text(&value)))
            }
            "and" => json!(get("values").as_array().is_some_and(|a| a.iter().all(truthy))),
            "or" => json!(get("values").as_array().is_some_and(|a| a.iter().any(truthy))),
            "not" => json!(!truthy(&value)),
            "formatString" => json!(self.template(&text(&value), depth + 1)),
            "formatNumber" => json!(grouped(
                number(&value).unwrap_or(0.0),
                number(&get("decimals")).map(|d| d as usize),
                get("grouping") != json!(false)
            )),
            "formatCurrency" => {
                let code = text(&get("currency")).to_uppercase();
                let n = number(&value).unwrap_or(0.0);
                let decimals =
                    number(&get("decimals")).map(|d| d as usize).unwrap_or(if code == "JPY" { 0 } else { 2 });
                let amount = grouped(n.abs(), Some(decimals), get("grouping") != json!(false));
                let sign = if n < 0.0 { "-" } else { "" };
                json!(match code.as_str() {
                    "USD" | "" => format!("{sign}${amount}"),
                    "EUR" => format!("{sign}€{amount}"),
                    "GBP" => format!("{sign}£{amount}"),
                    "JPY" | "CNY" => format!("{sign}¥{amount}"),
                    "INR" => format!("{sign}₹{amount}"),
                    other => format!("{sign}{amount} {other}"),
                })
            }
            "formatDate" => json!(date(&text(&value), &text(&get("format")))),
            "pluralize" => {
                let n = number(&value).unwrap_or(0.0);
                let form = if n == 0.0 && args.contains_key("zero") {
                    "zero"
                } else if n == 1.0 {
                    "one"
                } else if n == 2.0 && args.contains_key("two") {
                    "two"
                } else {
                    "other"
                };
                get(form)
            }
            _ => Value::Null,
        }
    }

    /// `${/path}` and `${call(name:value)}` inside a string; `\${` is a literal.
    fn template(&self, t: &str, depth: usize) -> String {
        if depth > 8 {
            return t.to_string();
        }
        let mut out = String::new();
        let mut rest = t;
        while let Some(i) = rest.find("${") {
            if rest[..i].ends_with('\\') {
                out.push_str(&rest[..i - 1]);
                out.push_str("${");
                rest = &rest[i + 2..];
                continue;
            }
            out.push_str(&rest[..i]);
            let body = &rest[i + 2..];
            let Some(end) = closing(body) else {
                out.push_str(&rest[i..]);
                return out;
            };
            out.push_str(&text(&self.expression(&body[..end], depth + 1)));
            rest = &body[end + 1..];
        }
        out.push_str(rest);
        out
    }

    fn expression(&self, e: &str, depth: usize) -> Value {
        let e = e.trim();
        if let Some(inner) = e.strip_prefix("${").and_then(|x| x.strip_suffix('}')) {
            return self.expression(inner, depth + 1);
        }
        if let Some(q) = e
            .strip_prefix('\'')
            .and_then(|x| x.strip_suffix('\''))
            .or_else(|| e.strip_prefix('"').and_then(|x| x.strip_suffix('"')))
        {
            return json!(q);
        }
        match e.find('(') {
            Some(open) if e.ends_with(')') && depth <= 8 => {
                let mut args = Map::new();
                for part in split_args(&e[open + 1..e.len() - 1]) {
                    let (k, v) = part.split_once(':').unwrap_or(("value", &part));
                    args.insert(k.trim().to_string(), self.expression(v, depth + 1));
                }
                self.call(e[..open].trim(), &args, depth + 1)
            }
            _ => {
                if let Ok(n) = e.parse::<f64>() {
                    json!(n)
                } else {
                    lookup(self.data, &absolute(e, self.scope)).cloned().unwrap_or(Value::Null)
                }
            }
        }
    }
}

/// Where the `}` that closes a `${` is, stepping over nested ones and quotes.
fn closing(body: &str) -> Option<usize> {
    let (mut depth, mut quote) = (0, None::<char>);
    for (i, c) in body.char_indices() {
        match (quote, c) {
            (Some(q), _) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '\'' | '"') => quote = Some(c),
            (None, '{') => depth += 1,
            (None, '}') if depth == 0 => return Some(i),
            (None, '}') => depth -= 1,
            _ => {}
        }
    }
    None
}

fn split_args(s: &str) -> Vec<String> {
    let (mut out, mut depth, mut quote, mut from) = (vec![], 0, None::<char>, 0);
    for (i, c) in s.char_indices() {
        match (quote, c) {
            (Some(q), _) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '\'' | '"') => quote = Some(c),
            (None, '(' | '{') => depth += 1,
            (None, ')' | '}') => depth -= 1,
            (None, ',') if depth == 0 => {
                out.push(s[from..i].to_string());
                from = i + 1;
            }
            _ => {}
        }
    }
    if !s[from..].trim().is_empty() {
        out.push(s[from..].to_string());
    }
    out
}

fn grouped(n: f64, decimals: Option<usize>, commas: bool) -> String {
    let s = match decimals {
        Some(d) => format!("{n:.*}", d.min(8)),
        None => text(&json!((n * 1000.0).round() / 1000.0)),
    };
    if !commas {
        return s;
    }
    let (sign, s) = s.strip_prefix('-').map(|r| ("-", r.to_string())).unwrap_or(("", s.clone()));
    let (whole, frac) =
        s.split_once('.').map(|(a, b)| (a.to_string(), format!(".{b}"))).unwrap_or((s.clone(), String::new()));
    let mut out = String::new();
    for (i, c) in whole.chars().enumerate() {
        if i > 0 && (whole.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    format!("{sign}{out}{frac}")
}

/// Unicode date patterns (`MMM d, yyyy`), as far as people use them.
fn date(value: &str, pattern: &str) -> String {
    use chrono::{DateTime, NaiveDate, NaiveDateTime, NaiveTime};
    let parsed = DateTime::parse_from_rfc3339(value)
        .map(|d| d.naive_local())
        .ok()
        .or_else(|| NaiveDateTime::parse_from_str(value, "%Y-%m-%dT%H:%M:%S").ok())
        .or_else(|| NaiveDateTime::parse_from_str(value, "%Y-%m-%dT%H:%M").ok())
        .or_else(|| NaiveDate::parse_from_str(value, "%Y-%m-%d").ok().map(|d| d.and_time(NaiveTime::MIN)))
        .or_else(|| NaiveTime::parse_from_str(value, "%H:%M").ok().map(|t| NaiveDate::default().and_time(t)));
    let Some(d) = parsed else { return value.to_string() };
    let pattern = if pattern.is_empty() { "MMM d, yyyy" } else { pattern };
    let chars: Vec<char> = pattern.chars().collect();
    let (mut out, mut i) = (String::new(), 0);
    while i < chars.len() {
        let c = chars[i];
        let n = chars[i..].iter().take_while(|x| **x == c).count();
        let f = match (c, n) {
            ('y', 2) => "%y",
            ('y', _) => "%Y",
            ('M', 1) => "%-m",
            ('M', 2) => "%m",
            ('M', 3) => "%b",
            ('M', _) => "%B",
            ('d', 1) => "%-d",
            ('d', _) => "%d",
            ('E', 1..=3) => "%a",
            ('E', _) => "%A",
            ('H', 1) => "%-H",
            ('H', _) => "%H",
            ('h', 1) => "%-I",
            ('h', _) => "%I",
            ('m', _) => "%M",
            ('s', _) => "%S",
            ('a', _) => "%p",
            ('\'', _) => {
                let end = chars[i + 1..].iter().position(|x| *x == '\'').map(|p| i + 1 + p).unwrap_or(chars.len());
                out.extend(&chars[i + 1..end]);
                i = end + 1;
                continue;
            }
            _ => {
                out.extend(&chars[i..i + n]);
                i += n;
                continue;
            }
        };
        out.push_str(&d.format(f).to_string());
        i += n;
    }
    out
}

/// Why a field or button is not acceptable yet: the message of the first failing check.
pub fn failing(c: &Value, at: At) -> Option<String> {
    let checks = c.get("@checks").or_else(|| c.get("checks")).and_then(Value::as_array);
    for rule in checks.into_iter().flatten() {
        let condition = if rule.get("condition").is_some() { &rule["condition"] } else { rule };
        if !truthy(&at.value(condition)) {
            return Some(rule["message"].as_str().unwrap_or("Check this field").to_string());
        }
    }
    if let (Some(pattern), Some(p)) = (c["validationRegexp"].as_str(), bound(&c["value"])) {
        let typed = text(lookup(at.data, &absolute(p, at.scope)).unwrap_or(&Value::Null));
        if !typed.is_empty() && !regex::Regex::new(pattern).map(|r| r.is_match(&typed)).unwrap_or(true) {
            return Some("That doesn't look right".into());
        }
    }
    None
}

/// What the model is told when a button is pressed (`renderer_to_agent.json`, `action`).
pub fn action_message(s: &Surface, data: &Value, component: &str, scope: &str, index: usize) -> Option<Value> {
    let c = s.parts.get(component)?;
    let at = At { data, scope, index };
    let a = &c["action"];
    let event = if a["event"].is_object() { &a["event"] } else { a };
    let name =
        event["name"].as_str().or_else(|| a.as_str()).or_else(|| a["event"].as_str()).unwrap_or(component).to_string();
    let context: Map<String, Value> =
        event["context"].as_object().into_iter().flatten().map(|(k, v)| (k.clone(), at.value(v))).collect();
    let mut m = json!({"version": "1.0", "action": {"name": name, "surfaceId": s.id, "sourceComponentId": component, "timestamp": chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true), "context": context}});
    if !event["userMessage"].is_null() {
        m["action"]["userMessage"] = json!(at.string(&event["userMessage"]));
    }
    if s.send_data {
        m["a2uiClientDataModel"] = json!({s.id.clone(): data});
    }
    Some(m)
}

pub const ACTION_OPEN: &str = "<a2ui_action>";
pub const ACTION_CLOSE: &str = "</a2ui_action>";

/// The words shown in the chat for a press that was sent to the model.
pub fn action_label(content: &str) -> Option<String> {
    let body = content.trim().strip_prefix(ACTION_OPEN)?.split(ACTION_CLOSE).next()?;
    let v: Value = serde_json::from_str(body).ok()?;
    let a = &v["action"];
    if let Some(m) = a["userMessage"].as_str().filter(|m| !m.is_empty()) {
        return Some(m.to_string());
    }
    let mut words = a["name"].as_str()?.replace(['_', '-'], " ");
    if let Some(f) = words.get(..1) {
        words = f.to_uppercase() + &words[1..];
    }
    let detail: Vec<String> = a["context"]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(_, v)| !v.is_null() && !v.is_object())
        .map(|(k, v)| {
            format!(
                "{k}: {}",
                match v {
                    Value::Array(a) => a.iter().map(text).collect::<Vec<_>>().join(", "),
                    v => text(v),
                }
            )
        })
        .take(6)
        .collect();
    Some(if detail.is_empty() { words } else { format!("{words} · {}", detail.join(" · ")) })
}

/// What the model is told about showing interfaces. Kept short: it is paid for on every turn.
pub const PROMPT: &str = r#"## Interactive UI (A2UI 1.0)
This chat draws real controls. Write a ```a2ui fenced block holding JSON and the user sees buttons, pickers, sliders and fields they can use.
You MUST use one, instead of writing the questions or choices as text, whenever:
- you need the user to choose between options, including "which would you like?" at the end of a reply;
- you need details from them before you can help (planning, configuring, recommending, setting up);
- they ask for a form, quiz, checklist, survey, calculator, planner, tracker or settings panel.
Plain facts, explanations and code stay plain text. One short sentence, then the block.
A question with choices looks like this:
```a2ui
{"createSurface":{"surfaceId":"pick","components":[
 {"id":"root","component":"Column","children":["q","go"]},
 {"id":"q","component":"ChoicePicker","label":"What matters most?","variant":"mutuallyExclusive","options":[{"label":"Price","value":"price"},{"label":"Speed","value":"speed"}],"value":{"@path":"/q"}},
 {"id":"go","component":"Button","variant":"primary","child":"go_t","action":{"event":{"name":"answer","context":{"q":{"@path":"/q"}}}}},
 {"id":"go_t","component":"Text","text":"Continue"}],
 "dataModel":{"q":[]}}}
```
Write your own question and options for what was asked; do not copy these. Other fields go in the same list, for example {"id":"name","component":"TextField","label":"...","value":{"@path":"/name"}}, {"id":"size","component":"Slider","label":"...","min":1,"max":10,"value":{"@path":"/size"}} or {"id":"ok","component":"CheckBox","label":"...","value":{"@path":"/ok"}}, each listed in a Column's children and in the button's context. Always close the block with ```.
Rules: a flat component list; children are ids; one component has id "root". Components: Text(text,variant h1-h5|body|caption), Row/Column(children,justify,align), List(children,direction), Card(child), Tabs(tabs:[{title,child}]), Modal(trigger,content), Divider, Button(child,action,variant), TextField(label,value,variant shortText|longText|number|obscured), CheckBox(label,value), ChoicePicker(label,options:[{label,value}],value:[..],variant mutuallyExclusive|multipleSelection), Slider(label,min,max,value), DateTimeInput(label,value,enableDate,enableTime), Icon(name), Image(url), Mermaid(source). Repeat over data with "children":{"path":"/items","componentId":"row"} and relative {"@path":"name"} inside. Change a shown surface later with updateDataModel{surfaceId,path,value} or updateComponents. When the user presses a button you receive <a2ui_action> with its name and context: act on it."#;

/// The same, for context windows too small for the full description.
pub const SHORT_PROMPT: &str = r#"## Interactive UI
When the user has to choose or fill something in, do not ask in text. Write one short sentence, then:
```a2ui
{"createSurface":{"surfaceId":"pick","components":[{"id":"root","component":"Column","children":["q","go"]},{"id":"q","component":"ChoicePicker","label":"Which one?","options":[{"label":"A","value":"a"},{"label":"B","value":"b"}],"value":{"@path":"/q"}},{"id":"go","component":"Button","child":"t","action":{"event":{"name":"answer","context":{"q":{"@path":"/q"}}}}},{"id":"t","component":"Text","text":"Continue"}],"dataModel":{"q":[]}}}
```
Other components: TextField(label,value), CheckBox(label,value), Slider(label,min,max,value), Text(text), Row/Column(children)."#;

/// Put beside a request that plainly calls for controls: a model follows what it read last.
pub const REMINDER: &str = "\n\n(Answer with a ```a2ui block so I get real controls to use, not questions or a list of choices in text.)";

pub fn wants_ui(request: &str) -> bool {
    let r = format!(" {} ", request.to_lowercase());
    [
        "help me choose", "help me pick", "help me decide", "help me plan", "help me configure", "help me set up",
        "which should i", "which one should i", "quiz", "a form", "checklist", "calculator", "survey", "planner",
        "configurator", "ask me ", "give me options", "let me choose", "let me pick", "interactive", " a2ui", " ui to ",
    ]
    .iter()
    .any(|k| r.contains(k))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORM: &str = r#"{"version":"1.0","createSurface":{"surfaceId":"f","catalogId":"x","sendDataModel":true}}
{"version":"1.0","updateComponents":{"surfaceId":"f","components":[{"id":"root","component":"Column","children":["n","list","go"]},{"id":"n","component":"TextField","label":"Name","value":{"@path":"/name"},"@checks":[{"condition":{"@call":"required","args":{"value":{"@path":"/name"}}},"message":"Say who"}]},{"id":"list","component":"Column","children":{"path":"/items","componentId":"row"}},{"id":"row","component":"Text","text":{"@call":"formatString","args":{"value":"${@index(offset:1)}. ${label}: ${formatCurrency(value:${price}, currency:'USD')}"}}},{"id":"go","component":"Button","child":{"component":"Text","text":"Go"},"action":{"event":{"name":"send_it","context":{"who":{"@path":"/name"}}}}}]}}
{"version":"1.0","updateDataModel":{"surfaceId":"f","path":"/items","value":[{"label":"Tea","price":1234.5}]}}"#;

    #[test]
    fn controls_are_asked_for_when_a_request_calls_for_them() {
        assert!(wants_ui("Help me pick a laptop") && wants_ui("make me a tip calculator"));
        assert!(!wants_ui("why is the sky blue?") && !wants_ui("fix the bug in form.rs"));
        // the examples given to the model are themselves valid
        for p in [PROMPT, SHORT_PROMPT] {
            for block in p.split("```a2ui\n").skip(1) {
                let json = block.split("\n```").next().unwrap();
                assert!(serde_json::from_str::<serde_json::Value>(json).is_ok(), "{json}");
            }
        }
    }

    #[test]
    fn a_stream_becomes_a_surface_with_bound_data() {
        let mut store = Store::default();
        assert_eq!(store.apply(7, FORM), Vec::<String>::new());
        let s = store.at(7).next().unwrap().clone();
        let data = store.data(&s);
        let row = At { data: &data, scope: "/items/0", index: 0 };
        assert_eq!(row.string(&s.parts["row"]["text"]), "1. Tea: $1,234.50");
        let top = At { data: &data, scope: "", index: 0 };
        assert_eq!(failing(&s.parts["n"], top).as_deref(), Some("Say who"));
        // typing is laid over the model's data, and goes out with the press
        store.edits.entry(key(&s)).or_default().insert("/name".into(), json!("Sam"));
        let data = store.data(&s);
        assert_eq!(failing(&s.parts["n"], At { data: &data, scope: "", index: 0 }), None);
        let m = action_message(&s, &data, "go", "", 0).unwrap();
        assert_eq!(m["action"]["context"]["who"], "Sam");
        assert_eq!(m["a2uiClientDataModel"]["f"]["name"], "Sam");
        assert_eq!(action_label(&format!("{ACTION_OPEN}{m}{ACTION_CLOSE}")).as_deref(), Some("Send it · who: Sam"));
        // a later reply changes it, and the model's value replaces what was typed
        store.apply(9, r#"{"updateDataModel":{"surfaceId":"f","path":"/name","value":"Lee"}}"#);
        let s = store.at(7).next().unwrap().clone();
        assert_eq!(store.data(&s)["name"], "Lee");
        store.apply(9, r#"{"deleteSurface":{"surfaceId":"f"}}"#);
        assert!(store.at(7).next().is_none());
    }

    #[test]
    fn small_model_shortcuts_and_mistakes() {
        let mut store = Store::default();
        // no envelope, inline children, a label straight on the button, a trailing comma between messages
        let e = store.apply(1, r#"{"components":[{"id":"root","component":"Column","children":[{"component":"Button","label":"Yes","action":"yes"}]}]}"#);
        assert!(e.is_empty(), "{e:?}");
        assert_eq!(store.at(1).count(), 1);
        let e = store.apply(2, r#"{"createSurface":{"surfaceId":"b","components":[{"id":"root","component":"Column","children":["gone"]},{"id":"z","component":"Carousel"}]}}"#);
        assert!(e.iter().any(|x| x.contains("gone")) && e.iter().any(|x| x.contains("Carousel")), "{e:?}");
        assert!(!store.apply(3, "{oh no").is_empty());
        // half written: what is complete shows, and nothing is reported yet
        let (m, errs) = read("{\"createSurface\":{\"surfaceId\":\"c\"}}\n{\"updateComp");
        assert_eq!((m.len(), errs.len()), (1, 0));
    }

    #[test]
    fn dates_numbers_and_paths() {
        assert_eq!(date("2026-03-05T14:07:00Z", "EEEE, MMM d 'at' h:mm a"), "Thursday, Mar 5 at 2:07 PM");
        assert_eq!(grouped(-1234567.0, None, true), "-1,234,567");
        assert_eq!(absolute("name", "/items/2"), "/items/2/name");
        let mut d = json!({"a":[{"b":1}]});
        put(&mut d, "/a/0/b", json!(2));
        put(&mut d, "/c/d", json!(true));
        put(&mut d, "/a/0", Value::Null);
        assert_eq!(d, json!({"a":[],"c":{"d":true}}));
    }
}
