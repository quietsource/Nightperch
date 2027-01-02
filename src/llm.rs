//! OpenAI-compatible streaming client for the managed llama-server.
use futures::StreamExt;
use serde_json::{json, Value};

#[derive(Clone, Debug)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
}

/// On the wire, a message that carries images becomes a list of parts (OpenAI style).
impl serde::Serialize for ChatMsg {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut m = s.serialize_struct("ChatMsg", 2)?;
        m.serialize_field("role", &self.role)?;
        m.serialize_field("content", &crate::attach::wire(&self.content, false))?;
        m.end()
    }
}

#[derive(Clone, Debug)]
pub enum LlmEvent {
    Token(String),
    Reasoning(String),
    /// (prompt tokens, of which served from the prompt cache)
    Usage(u32, u32),
    /// prompt processing progress: (done, total, cached tokens skipped)
    Prefill(u32, u32, u32),
    /// tokens a second the server measured while writing
    #[allow(dead_code)] // shown by the phone app; the desktop times replies itself
    Speed(f32),
    /// the reply stopped because it ran out of room, not because it was finished
    Cut,
    Done,
    Error(String),
}

/// One client for every request, so connections are reused.
pub fn http() -> reqwest::Client {
    static C: std::sync::LazyLock<reqwest::Client> = std::sync::LazyLock::new(|| {
        reqwest::Client::builder().connect_timeout(std::time::Duration::from_secs(15)).build().unwrap_or_default()
    });
    C.clone()
}

/// Lines out of a byte stream. Bytes are only decoded once a line is whole, so a character split
/// across two network chunks survives.
#[derive(Default)]
pub struct Lines {
    buf: Vec<u8>,
}
impl Lines {
    pub fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(chunk);
        let Some(end) = self.buf.iter().rposition(|&b| b == b'\n') else { return vec![] };
        let done: Vec<u8> = self.buf.drain(..=end).collect();
        done[..end].split(|&b| b == b'\n').map(|l| String::from_utf8_lossy(l).trim().to_string()).collect()
    }
}

/// Calls a server has already pulled out of the reply, written back into it in the form the app
/// reads, as their pieces arrive, so a long file can be watched being written.
#[derive(Default)]
pub struct Sorted {
    /// the call being written, and whether any of its arguments have come
    open: Option<(u64, bool)>,
}
impl Sorted {
    pub fn take(&mut self, delta: &Value) -> Option<String> {
        let mut out = String::new();
        for c in delta["tool_calls"].as_array().into_iter().flatten() {
            let i = c["index"].as_u64().unwrap_or(0);
            let name = c["function"]["name"].as_str().unwrap_or("");
            if self.open.is_none_or(|o| o.0 != i) {
                if name.is_empty() {
                    continue;
                }
                out.extend(self.written());
                out.push_str(&format!("\n<tool_call>{{\"name\":{},\"arguments\":", json!(name)));
                self.open = Some((i, false));
            }
            let args = &c["function"]["arguments"];
            let piece = args.as_str().map(str::to_string).or_else(|| args.is_object().then(|| args.to_string()));
            if let Some(p) = piece.filter(|p| !p.is_empty()) {
                out.push_str(&p);
                self.open = Some((i, true));
            }
        }
        (!out.is_empty()).then_some(out)
    }
    /// What closes the call still open, once there is no more of it to come.
    pub fn written(&mut self) -> Option<String> {
        let (_, any) = self.open.take()?;
        Some(if any { "}</tool_call>".into() } else { "{}}</tool_call>".into() })
    }
}

/// llama.cpp says how fast it wrote, in the last part of a reply.
fn speed(v: &Value) -> Option<f32> {
    v["timings"]["predicted_per_second"].as_f64().filter(|s| s.is_finite() && *s > 0.0).map(|s| s as f32)
}

/// Prompt-cache usage from any provider's reply: llama.cpp `timings`, OpenAI `usage`, Anthropic `usage`.
pub fn cache_usage(v: &Value) -> Option<(u32, u32)> {
    let g = |x: &Value| x.as_u64().map(|n| n as u32);
    if let (Some(n), Some(c)) = (g(&v["timings"]["prompt_n"]), g(&v["timings"]["cache_n"])) {
        return Some((n + c, c));
    }
    let u = if v["usage"].is_object() {
        &v["usage"]
    } else if v["message"]["usage"].is_object() {
        &v["message"]["usage"]
    } else {
        return None;
    };
    if let Some(p) = g(&u["prompt_tokens"]) {
        return Some((p, g(&u["prompt_tokens_details"]["cached_tokens"]).unwrap_or(0)));
    }
    if let Some(i) = g(&u["input_tokens"]) {
        let r = g(&u["cache_read_input_tokens"]).unwrap_or(0);
        let w = g(&u["cache_creation_input_tokens"]).unwrap_or(0);
        return Some((i + r + w, r));
    }
    None
}

pub fn stream(port: u16, msgs: Vec<ChatMsg>, sampling: Value) -> impl futures::Stream<Item = LlmEvent> {
    iced::stream::channel(64, async move |mut out: futures::channel::mpsc::Sender<LlmEvent>| {
        use futures::SinkExt;
        let mut body = sampling;
        body["messages"] = json!(msgs);
        body["stream"] = json!(true);
        body["cache_prompt"] = json!(true); // reuse the KV cache for the shared prefix
        body["stream_options"] = json!({"include_usage": true}); // ends with prompt + cached token counts
        body["return_progress"] = json!(true); // stream prompt-processing progress
        let resp = http()
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .bearer_auth(crate::runtime::api_key())
            .json(&body)
            .send()
            .await;
        let resp = match resp {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                let s = r.status();
                let t = r.text().await.unwrap_or_default();
                let _ = out.send(LlmEvent::Error(format!("server {s}: {t}"))).await;
                return;
            }
            Err(e) => {
                let _ = out.send(LlmEvent::Error(format!("cannot reach model server: {e}"))).await;
                return;
            }
        };
        let mut lines = Lines::default();
        let mut sorted = Sorted::default();
        let mut bytes = resp.bytes_stream();
        while let Some(chunk) = bytes.next().await {
            let Ok(chunk) = chunk else {
                let _ = out.send(LlmEvent::Error("stream interrupted".into())).await;
                return;
            };
            for line in lines.push(&chunk) {
                let Some(d) = line.strip_prefix("data:") else { continue };
                let d = d.trim();
                if d == "[DONE]" {
                    if let Some(c) = sorted.written() {
                        let _ = out.send(LlmEvent::Token(c)).await;
                    }
                    let _ = out.send(LlmEvent::Done).await;
                    return;
                }
                if let Ok(v) = serde_json::from_str::<Value>(d) {
                    if v.get("error").is_some_and(|e| !e.is_null()) {
                        let _ = out
                            .send(LlmEvent::Error(format!(
                                "model server: {}",
                                v["error"]["message"]
                                    .as_str()
                                    .or_else(|| v["error"].as_str())
                                    .unwrap_or("generation failed")
                            )))
                            .await;
                        return;
                    }
                    if let Some(s) = speed(&v) {
                        let _ = out.send(LlmEvent::Speed(s)).await;
                    }
                    if let Some((p, c)) = cache_usage(&v) {
                        let _ = out.send(LlmEvent::Usage(p, c)).await;
                    }
                    if v["prompt_progress"].is_object() {
                        let g = |k: &str| v["prompt_progress"][k].as_u64().unwrap_or(0) as u32;
                        let _ = out.send(LlmEvent::Prefill(g("processed"), g("total"), g("cache"))).await;
                    }
                    if v["choices"][0]["finish_reason"] == "length" {
                        let _ = out.send(LlmEvent::Cut).await;
                    }
                    let delta = &v["choices"][0]["delta"];
                    if let Some(c) = sorted.take(delta) {
                        let _ = out.send(LlmEvent::Token(c)).await;
                    }
                    if let Some(r) = delta["reasoning_content"].as_str() {
                        if !r.is_empty() {
                            let _ = out.send(LlmEvent::Reasoning(r.into())).await;
                        }
                    }
                    if let Some(t) = delta["content"].as_str() {
                        if !t.is_empty() {
                            let _ = out.send(LlmEvent::Token(t.into())).await;
                        }
                    }
                }
            }
        }
        if let Some(c) = sorted.written() {
            let _ = out.send(LlmEvent::Token(c)).await;
        }
        let _ = out.send(LlmEvent::Done).await;
    })
}

pub async fn complete(port: u16, msgs: Vec<ChatMsg>, max_tokens: u32) -> Result<String, String> {
    let body = json!({"messages": msgs, "stream": false, "temperature": 0.2, "max_tokens": max_tokens});
    let r = http()
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .timeout(std::time::Duration::from_secs(600))
        .bearer_auth(crate::runtime::api_key())
        .json(&body)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let v: Value = r.json().await.map_err(|e| e.to_string())?;
    v["choices"][0]["message"]["content"].as_str().map(|s| s.to_string()).ok_or_else(|| "empty completion".into())
}

/// Strip `<think>…</think>` blocks: returns (thinking, visible).
pub fn split_think(s: &str) -> (String, String) {
    let mut think = String::new();
    let mut vis = String::new();
    let own = s
        .replace("[THINK]", "<think>")
        .replace("[/THINK]", "</think>")
        .replace("<seed:think>", "<think>")
        .replace("</seed:think>", "</think>");
    let mut rest = own.as_str();
    loop {
        match rest.find("<think>") {
            None => {
                vis.push_str(rest);
                break;
            }
            Some(a) => {
                vis.push_str(&rest[..a]);
                let after = &rest[a + 7..];
                match after.find("</think>") {
                    Some(b) => {
                        think.push_str(&after[..b]);
                        rest = &after[b + 8..];
                    }
                    None => {
                        think.push_str(after);
                        break;
                    }
                }
            }
        }
    }
    (think.trim().to_string(), vis.trim_start().to_string())
}

static TEMPLATES: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<String, Option<bool>>>> =
    std::sync::LazyLock::new(Default::default);

/// Read a model file's chat template for `supports_reasoning`. Touches the disk: call it off the UI thread.
pub fn learn_template(model_path: &str) {
    let template = crate::gguf::chat_template(std::path::Path::new(model_path));
    if template.as_deref().is_some_and(template_has_xhigh) {
        XHIGH.lock().unwrap().insert(model_path.to_string());
    }
    let thinks = template.map(|t| template_thinks(&t));
    TEMPLATES.lock().unwrap().insert(model_path.to_string(), thinks);
}

/// Local models whose own levels run up to extra high.
static XHIGH: std::sync::LazyLock<std::sync::Mutex<std::collections::HashSet<String>>> =
    std::sync::LazyLock::new(Default::default);

fn template_has_xhigh(t: &str) -> bool {
    t.contains("reasoning_effort") && t.contains("xhigh")
}

/// Does this model's template take low, medium, high and xhigh? Muse Glimmer's does, and it has no "off".
pub fn has_xhigh(model_path: &str) -> bool {
    XHIGH.lock().unwrap().contains(model_path)
}

/// Can this local model think? Read from its chat template; the name is the fallback.
pub fn supports_reasoning(model_path: &str, seen: &[String]) -> bool {
    if seen.iter().any(|s| s == model_path) {
        return true;
    }
    // never reads the file: this is asked while drawing the window
    let from_template = TEMPLATES.lock().unwrap().get(model_path).copied().flatten();
    from_template.unwrap_or_else(|| {
        let n = model_path.to_lowercase();
        [
            "qwen3",
            "qwq",
            "deepseek-r1",
            "r1-distill",
            "gpt-oss",
            "magistral",
            "reasoning",
            "thinking",
            "smollm3",
            "glm-4.5",
            "glm-4.6",
            "phi-4-mini-reasoning",
            "cogito",
            "exaone-deep",
        ]
        .iter()
        .any(|k| n.contains(k))
    })
}

fn template_thinks(t: &str) -> bool {
    [
        "enable_thinking",
        "reasoning_effort",
        "reasoning_content",
        "<think>",
        "[THINK]",
        "<|channel|>analysis",
        "<|channel>thought",
    ]
    .iter()
    .any(|k| t.contains(k))
}

/// Add the per-request reasoning controls understood by llama-server's chat templates.
pub fn apply_reasoning(body: &mut Value, level: &str) {
    match level {
        "off" => {
            body["chat_template_kwargs"] = json!({"enable_thinking": false, "thinking": false});
            body["thinking_budget_tokens"] = json!(0);
        }
        "low" | "medium" | "high" | "xhigh" => {
            body["chat_template_kwargs"] =
                json!({"enable_thinking": true, "thinking": true, "reasoning_effort": level});
            body["reasoning_effort"] = json!(level);
            let budget = match level {
                "low" => 1024,
                "medium" => 4096,
                _ => -1,
            };
            if budget > 0 {
                body["thinking_budget_tokens"] = json!(budget);
            }
        }
        _ => {}
    }
}

/// The context window the running server actually allocated (from /props).
pub async fn n_ctx(port: u16) -> Option<u32> {
    let v: Value = http()
        .get(format!("http://127.0.0.1:{port}/props"))
        .timeout(std::time::Duration::from_secs(4))
        .bearer_auth(crate::runtime::api_key())
        .send()
        .await
        .ok()?
        .json()
        .await
        .ok()?;
    v["default_generation_settings"]["n_ctx"].as_u64().or_else(|| v["n_ctx"].as_u64()).map(|n| n as u32)
}

// ---------------------------------------------------------------------------------------------
// Remote inference endpoints (OpenAI-compatible and Anthropic-compatible APIs)
// ---------------------------------------------------------------------------------------------

/// A saved API endpoint. `kind` is `openai` (Chat Completions, also OpenRouter/Groq/Ollama/LM Studio/vLLM…) or `anthropic` (Messages API).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Endpoint {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub base: String,
    #[serde(with = "crate::secret::field")]
    pub key: String,
    pub models: Vec<String>,
    pub ctx: u32,
}

#[derive(Clone, Debug)]
pub struct Remote {
    pub ep: Endpoint,
    pub model: String,
    pub effort: String,
}

#[derive(Clone, Debug)]
pub enum Engine {
    Local(u16),
    Remote(Remote),
}

/// `https://host/v1` + `chat/completions`, tolerant of a trailing slash or an already-complete URL.
pub fn endpoint_url(kind: &str, base: &str, what: &str) -> String {
    let mut b = base.trim().trim_end_matches('/').to_string();
    for tail in ["/chat/completions", "/messages", "/models"] {
        if let Some(s) = b.strip_suffix(tail) {
            b = s.to_string();
        }
    }
    if kind == "anthropic" && !b.ends_with("/v1") {
        b.push_str("/v1");
    }
    let path = match (kind, what) {
        ("anthropic", "chat") => "messages",
        (_, "chat") => "chat/completions",
        _ => "models",
    };
    format!("{b}/{path}")
}

fn authed(rb: reqwest::RequestBuilder, ep: &Endpoint) -> reqwest::RequestBuilder {
    let k = ep.key.trim();
    if ep.kind == "anthropic" {
        rb.header("anthropic-version", "2023-06-01").header("x-api-key", k)
    } else if k.is_empty() {
        rb
    } else {
        rb.bearer_auth(k)
    }
}

/// Models offered by the endpoint (`GET /models`).
pub async fn list_models(ep: Endpoint) -> Result<Vec<String>, String> {
    let url = endpoint_url(&ep.kind, &ep.base, "models");
    let rb = authed(http().get(&url).timeout(std::time::Duration::from_secs(20)), &ep);
    let r = rb.send().await.map_err(|e| format!("cannot reach {url}: {e}"))?;
    let st = r.status();
    let t = r.text().await.unwrap_or_default();
    if !st.is_success() {
        return Err(format!("{st}: {}", t.chars().take(200).collect::<String>()));
    }
    let v: Value = serde_json::from_str(&t).map_err(|e| format!("unexpected reply: {e}"))?;
    let arr =
        v["data"].as_array().or_else(|| v["models"].as_array()).or_else(|| v.as_array()).cloned().unwrap_or_default();
    let mut ids: Vec<String> = arr
        .iter()
        .filter_map(|m| {
            m["id"]
                .as_str()
                .or_else(|| m["name"].as_str())
                .or_else(|| m.as_str())
                .map(|s| s.trim_start_matches("models/").to_string())
        })
        .collect();
    ids.sort();
    ids.dedup();
    if ids.is_empty() {
        Err("the endpoint returned no models — add a model id by hand".into())
    } else {
        Ok(ids)
    }
}

/// Anthropic wants a separate system string and strictly alternating user/assistant turns.
pub fn anthropic_messages(msgs: &[ChatMsg]) -> (String, Vec<Value>) {
    let system =
        msgs.iter().filter(|m| m.role == "system").map(|m| m.content.as_str()).collect::<Vec<_>>().join("\n\n");
    let mut out: Vec<(String, String)> = vec![];
    for m in msgs.iter().filter(|m| m.role != "system") {
        let role = if m.role == "assistant" { "assistant" } else { "user" }.to_string();
        match out.last_mut() {
            Some((r, c)) if *r == role => {
                c.push_str("\n\n");
                c.push_str(&m.content);
            }
            _ => out.push((role, m.content.clone())),
        }
    }
    if out.first().map(|(r, _)| r != "user").unwrap_or(true) {
        out.insert(0, ("user".into(), "(continue)".into()));
    }
    (system, out.into_iter().map(|(r, c)| json!({"role": r, "content": crate::attach::wire(&c, true)})).collect())
}

fn remote_body(r: &Remote, msgs: &[ChatMsg], samp: &Value, drop: &[&str]) -> Value {
    let get = |k: &str| samp.get(k).cloned().filter(|v| !v.is_null());
    let mut b = json!({"model": r.model, "stream": true});
    if r.ep.kind == "anthropic" {
        let (system, ms) = anthropic_messages(msgs);
        b["messages"] = json!(ms);
        if !system.is_empty() {
            b["system"] = json!([{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]);
        }
        let mut max = get("max_tokens").and_then(|v| v.as_u64()).filter(|n| *n > 0).unwrap_or(4096);
        if let Some(t) = get("temperature") {
            b["temperature"] = t;
        }
        if let Some(s) = get("stop") {
            b["stop_sequences"] = s;
        }
        let budget = match r.effort.as_str() {
            "low" => 1024,
            "medium" => 4096,
            "high" => 10000,
            _ => 0,
        };
        if budget > 0 && !drop.contains(&"thinking") {
            max = max.max(budget + 2048);
            b["thinking"] = json!({"type": "enabled", "budget_tokens": budget});
            b.as_object_mut().unwrap().remove("temperature");
        }
        b["max_tokens"] = json!(max);
    } else {
        b["messages"] = json!(msgs);
        for k in ["temperature", "top_p", "presence_penalty", "frequency_penalty", "seed", "stop", "tools", "tool_choice"] {
            if let Some(v) = get(k) {
                b[k] = v;
            }
        }
        if !drop.contains(&"stream_options") {
            b["stream_options"] = json!({"include_usage": true});
        }
        if let Some(n) = get("max_tokens") {
            b[if drop.contains(&"max_tokens") { "max_completion_tokens" } else { "max_tokens" }] = n;
        }
        if r.ep.id == crate::engine::ENGINE_ID {
            for k in ["top_k", "min_p"] {
                if let Some(v) = get(k) {
                    b[k] = v;
                }
            }
            if let Some(v) = get("repeat_penalty") {
                b["repetition_penalty"] = v;
            }
            // the caller passes one of the engine model's own level names
            let e = match r.effort.as_str() {
                "off" => Some("none"),
                "" | "auto" => None,
                e => Some(e),
            };
            if let Some(e) = e {
                b["reasoning_effort"] = json!(e);
            }
        } else if matches!(r.effort.as_str(), "low" | "medium" | "high") {
            b["reasoning_effort"] = json!(r.effort);
        }
    }
    let o = b.as_object_mut().unwrap();
    for d in drop {
        if *d != "max_tokens" && *d != "thinking" {
            o.remove(*d);
        }
    }
    if drop.contains(&"max_tokens") {
        o.remove("max_tokens");
    }
    b
}

pub fn stream_remote(r: Remote, msgs: Vec<ChatMsg>, samp: Value) -> impl futures::Stream<Item = LlmEvent> {
    iced::stream::channel(64, async move |mut out: futures::channel::mpsc::Sender<LlmEvent>| {
        use futures::SinkExt;
        let url = endpoint_url(&r.ep.kind, &r.ep.base, "chat");
        let client = http();
        let mut drop: Vec<&str> = vec![];
        let resp = loop {
            let body = remote_body(&r, &msgs, &samp, &drop);
            let mut rq = authed(client.post(&url).json(&body), &r.ep);
            if r.ep.id == crate::engine::ENGINE_ID {
                rq = rq.header("PerchCore-Include-Progress", "true");
            }
            let sent = rq.send().await;
            let resp = match sent {
                Ok(x) => x,
                Err(e) => {
                    let _ = out.send(LlmEvent::Error(format!("cannot reach {url}: {e}"))).await;
                    return;
                }
            };
            if resp.status().is_success() {
                break resp;
            }
            let st = resp.status();
            let t = resp.text().await.unwrap_or_default();
            let low = t.to_lowercase();
            // some models refuse a parameter: drop it and try again (at most a few times)
            let retry = [
                ("max_completion_tokens", "max_tokens"),
                ("temperature", "temperature"),
                ("top_p", "top_p"),
                ("presence_penalty", "presence_penalty"),
                ("frequency_penalty", "frequency_penalty"),
                ("reasoning_effort", "reasoning_effort"),
                ("thinking", "thinking"),
                ("seed", "seed"),
                ("stream_options", "stream_options"),
                ("stop", "stop"),
            ]
            .into_iter()
            .find(|(needle, key)| st.as_u16() == 400 && low.contains(needle) && !drop.contains(key));
            if let (Some((_, key)), true) = (retry, drop.len() < 6) {
                drop.push(key);
                continue;
            }
            let msg = serde_json::from_str::<Value>(&t)
                .ok()
                .and_then(|v| v["error"]["message"].as_str().or_else(|| v["error"].as_str()).map(|s| s.to_string()))
                .unwrap_or_else(|| t.chars().take(300).collect());
            let hint = if st.as_u16() == 401 || st.as_u16() == 403 { " — check the API key" } else { "" };
            let _ = out.send(LlmEvent::Error(format!("{} {st}: {msg}{hint}", r.ep.name))).await;
            return;
        };
        let anth = r.ep.kind == "anthropic";
        let mut lines = Lines::default();
        let mut sorted = Sorted::default();
        let mut bytes = resp.bytes_stream();
        while let Some(chunk) = bytes.next().await {
            let Ok(chunk) = chunk else {
                let _ = out.send(LlmEvent::Error("stream interrupted".into())).await;
                return;
            };
            for line in lines.push(&chunk) {
                let Some(d) = line.strip_prefix("data:") else { continue };
                let d = d.trim();
                if d == "[DONE]" {
                    if let Some(c) = sorted.written() {
                        let _ = out.send(LlmEvent::Token(c)).await;
                    }
                    let _ = out.send(LlmEvent::Done).await;
                    return;
                }
                let Ok(v) = serde_json::from_str::<Value>(d) else { continue };
                if let Some(s) = speed(&v) {
                    let _ = out.send(LlmEvent::Speed(s)).await;
                }
                if let Some((p, c)) = cache_usage(&v) {
                    let _ = out.send(LlmEvent::Usage(p, c)).await;
                }
                if v["progress"]["type"] == "prefill" {
                    let g = |k: &str| v["progress"][k].as_u64().unwrap_or(0) as u32;
                    let _ =
                        out.send(LlmEvent::Prefill(g("completed_tokens"), g("total_tokens"), g("cached_tokens"))).await;
                }
                if v["choices"][0]["finish_reason"] == "length" || v["delta"]["stop_reason"] == "max_tokens" {
                    let _ = out.send(LlmEvent::Cut).await;
                }
                if anth {
                    match v["type"].as_str() {
                        Some("content_block_delta") => {
                            let dl = &v["delta"];
                            if let Some(t) = dl["text"].as_str() {
                                if !t.is_empty() {
                                    let _ = out.send(LlmEvent::Token(t.into())).await;
                                }
                            }
                            if let Some(t) = dl["thinking"].as_str() {
                                if !t.is_empty() {
                                    let _ = out.send(LlmEvent::Reasoning(t.into())).await;
                                }
                            }
                        }
                        Some("message_stop") => {
                            let _ = out.send(LlmEvent::Done).await;
                            return;
                        }
                        Some("error") => {
                            let m = v["error"]["message"].as_str().unwrap_or("error").to_string();
                            let _ = out.send(LlmEvent::Error(format!("{}: {m}", r.ep.name))).await;
                            return;
                        }
                        _ => {}
                    }
                } else {
                    let delta = &v["choices"][0]["delta"];
                    if let Some(c) = sorted.take(delta) {
                        let _ = out.send(LlmEvent::Token(c)).await;
                    }
                    for k in ["reasoning_content", "reasoning"] {
                        if let Some(t) = delta[k].as_str() {
                            if !t.is_empty() {
                                let _ = out.send(LlmEvent::Reasoning(t.into())).await;
                            }
                        }
                    }
                    if let Some(t) = delta["content"].as_str() {
                        if !t.is_empty() {
                            let _ = out.send(LlmEvent::Token(t.into())).await;
                        }
                    }
                    if let Some(m) = v["error"]["message"].as_str() {
                        let _ = out.send(LlmEvent::Error(format!("{}: {m}", r.ep.name))).await;
                        return;
                    }
                }
            }
        }
        if let Some(c) = sorted.written() {
            let _ = out.send(LlmEvent::Token(c)).await;
        }
        let _ = out.send(LlmEvent::Done).await;
    })
}

/// Stream from whichever engine is active.
pub fn stream_engine(
    e: Engine,
    msgs: Vec<ChatMsg>,
    samp: Value,
) -> std::pin::Pin<Box<dyn futures::Stream<Item = LlmEvent> + Send>> {
    match e {
        Engine::Local(p) => Box::pin(stream(p, msgs, samp)),
        Engine::Remote(r) => Box::pin(stream_remote(r, msgs, samp)),
    }
}

/// Like `complete_engine`, but pictures in the message are sent to the model.
pub async fn complete_seeing(e: Engine, msgs: Vec<ChatMsg>, max_tokens: u32) -> Result<String, String> {
    let mut s = stream_engine(
        e,
        msgs,
        json!({"temperature": 0.2, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": false}}),
    );
    let mut text = String::new();
    while let Some(ev) = s.next().await {
        match ev {
            LlmEvent::Token(t) => text.push_str(&t),
            LlmEvent::Error(e) => return Err(e),
            LlmEvent::Done => break,
            _ => {}
        }
    }
    if text.trim().is_empty() {
        Err("empty completion".into())
    } else {
        Ok(text)
    }
}

/// One-shot completion from whichever engine is active.
pub async fn complete_engine(e: Engine, mut msgs: Vec<ChatMsg>, max_tokens: u32) -> Result<String, String> {
    // background work (summaries, skills) is about the words; never resend pictures for it
    for m in &mut msgs {
        m.content = crate::attach::blind(&m.content);
    }
    match e {
        Engine::Local(p) => complete(p, msgs, max_tokens).await,
        Engine::Remote(r) => {
            let mut s = Box::pin(stream_remote(r, msgs, json!({"temperature": 0.2, "max_tokens": max_tokens})));
            let mut text = String::new();
            while let Some(ev) = s.next().await {
                match ev {
                    LlmEvent::Token(t) => text.push_str(&t),
                    LlmEvent::Error(e) => return Err(e),
                    LlmEvent::Done => break,
                    _ => {}
                }
            }
            if text.trim().is_empty() {
                Err("empty completion".into())
            } else {
                Ok(text)
            }
        }
    }
}

#[cfg(test)]
mod effort_tests {
    #[test]
    fn a_template_with_extra_high_is_recognised() {
        assert!(super::template_has_xhigh("reasoning_effort ... {'low': 8, 'xhigh': 512}"));
        assert!(!super::template_has_xhigh("reasoning_effort: low, high"));
    }
}
