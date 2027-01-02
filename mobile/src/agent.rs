//! A reply from start to finish: what the model is told, what it writes, and the tools it asks for.
use crate::core::{emit, Core, Event};
use crate::llm::{self, ChatMsg, LlmEvent};
use crate::store::{Approvals, Msg, Settings, Store};
use crate::tools;
use futures::StreamExt;
use serde_json::json;
use std::sync::Arc;

const ROUNDS: usize = 10;
/// How long the phone's model may say nothing at all, reading included, before it is taken to be stuck.
const STALLED: std::time::Duration = std::time::Duration::from_secs(150);

pub async fn engine(s: &Settings) -> Result<llm::Engine, String> {
    if s.provider.is_empty() {
        let port = crate::local::ensure(&s.local_model, s.window, s.threads).await?;
        return Ok(llm::Engine::Local(port));
    }
    if s.provider == crate::pc::ID {
        return crate::pc::engine(s).await;
    }
    let ep = s.endpoints.iter().find(|e| e.id == s.provider).cloned().ok_or("that provider was removed")?;
    let model = if s.remote_model.is_empty() { ep.models.first().cloned().unwrap_or_default() } else { s.remote_model.clone() };
    Ok(llm::Engine::Remote(llm::Remote { ep, model, effort: String::new() }))
}

/// What goes with the newest question only. Everything before it stays the same from one question
/// to the next, so the model server does not have to read it again.
fn now() -> String {
    format!("\n\n(It is {}.)", chrono::Local::now().format("%A %-d %B %Y, %H:%M"))
}

fn system(store: &Store, s: &Settings, native: bool) -> String {
    let mut out = format!(
        "You are Nightperch, an assistant living on {}'s Android phone. Be brief and direct; the screen is small.\n",
        if s.user_name.is_empty() { "the person" } else { &s.user_name },
    );
    if !s.instructions.is_empty() {
        out.push_str(&format!("The person asks: {}\n", s.instructions));
    }
    let memories = store.memories();
    if !memories.is_empty() {
        out.push_str("Things you know about them:\n");
        for (_, fact) in memories.iter().take(24) {
            out.push_str(&format!("- {fact}\n"));
        }
    }
    out.push_str(&tools::prompt(s, native));
    out
}

/// The history as the model gets it: newest first until the context is full.
fn history(messages: &[Msg], budget: usize) -> Vec<ChatMsg> {
    let mut out = vec![];
    let mut used = 0;
    for (age, m) in messages.iter().rev().enumerate() {
        let mut content = m.content.clone();
        // earlier reasoning is for the person to read; the model does not need it back
        if m.role == "assistant" {
            content = llm::split_think(&content).1;
        }
        // old tool results are long and seldom wanted again
        if m.role == "tool" && age > 3 {
            content = content.chars().take(400).collect();
        }
        used += content.chars().count();
        if used > budget && age > 0 {
            break;
        }
        let role = if m.role == "assistant" { "assistant" } else { "user" };
        out.push(ChatMsg { role: role.into(), content });
    }
    out.reverse();
    // models expect the first turn to be the person's
    while out.first().is_some_and(|m| m.role == "assistant") {
        out.remove(0);
    }
    // results and the next words both come from "user": one turn each
    out.dedup_by(|next, prev| {
        let same = next.role == prev.role;
        if same {
            prev.content = format!("{}\n\n{}", prev.content, next.content);
        }
        same
    });
    out
}

/// Keeps the app alive while a reply runs, however the run ends: finished, failed or stopped.
struct Busy;
impl Busy {
    fn new() -> Busy {
        let _ = crate::bridge::call("busy", json!({ "on": true }));
        Busy
    }
}
impl Drop for Busy {
    fn drop(&mut self) {
        let _ = crate::bridge::call("busy", json!({ "on": false }));
    }
}

/// Load the phone's model and have it read the instructions before it is asked anything, so the
/// first question does not wait for either.
pub async fn warm(core: Arc<Core>) {
    let s = core.store.settings();
    if !s.provider.is_empty() || s.local_model.is_empty() {
        return;
    }
    let loaded = crate::local::loaded().is_some();
    let Ok(engine) = engine(&s).await else { return };
    // already loaded and read: nothing to do beyond having checked it answers
    if loaded {
        return;
    }
    let msgs = vec![
        ChatMsg { role: "system".into(), content: system(&core.store, &s, true) },
        ChatMsg { role: "user".into(), content: "Hello".into() },
    ];
    let sampling = json!({
        "max_tokens": 1,
        "tools": tools::schemas(&s),
        "chat_template_kwargs": {"enable_thinking": s.reasoning},
    });
    let mut stream = llm::stream_engine(engine, msgs, sampling);
    while let Some(ev) = stream.next().await {
        if matches!(ev, LlmEvent::Done | LlmEvent::Error(_)) {
            break;
        }
    }
}

/// `quick`: asked over another app, where a short answer soon is worth more than a long one later.
pub async fn turn(core: Arc<Core>, conv: String, quick: bool) {
    match run(&core, &conv, quick).await {
        Ok(text) => emit(Event::Done { conv, text }),
        Err(error) => emit(Event::Failed { conv, error }),
    }
}

async fn run(core: &Arc<Core>, conv: &str, quick: bool) -> Result<String, String> {
    let store = &core.store;
    let s = store.settings();
    if s.provider.is_empty() && crate::local::loaded().as_deref() != Some(&s.local_model) {
        emit(Event::Status { conv: conv.into(), text: "Loading the model…".into() });
    }
    let _busy = Busy::new();
    let mut engine = engine(&s).await?;
    if quick {
        if let llm::Engine::Remote(r) = &mut engine {
            r.effort = "off".into();
        }
    }
    // the phone's model is started again once if it stops answering before saying anything
    let mut restarted = false;
    emit(Event::Status { conv: conv.into(), text: String::new() });
    let mut last = String::new();
    let mut failures = 0;
    // calls that have worked in this reply; asking for one again means the model is going round
    let mut done: Vec<String> = vec![];
    let mut wrap_up = false;
    // whether the last tools leave something to work out before the next step
    let mut rethink = false;
    // Anthropic words its tools differently; everything else here speaks OpenAI
    let mut native = s.endpoints.iter().find(|e| e.id == s.provider).is_none_or(|e| e.kind != "anthropic");
    for round in 0..ROUNDS {
        let messages = store.messages(conv);
        let mut msgs =
            vec![ChatMsg { role: "system".into(), content: system(store, &s, native) }];
        // about three characters a token, leaving room for the instructions and the reply
        let window = if s.provider.is_empty() { s.window as usize } else { 32_000 };
        msgs.extend(history(&messages, window.saturating_sub(1800) * 2));
        if let Some(m) = msgs.iter_mut().rev().find(|m| m.role == "user") {
            m.content.push_str(&now());
            if quick {
                m.content.push_str("\n(Answer in a sentence or two unless asked for more.)");
            }
        }
        if s.provider.is_empty() && crate::local::projector(&s.local_model).is_none() {
            for m in &mut msgs {
                if !crate::attach::pictures(&m.content).is_empty() {
                    m.content = format!(
                        "{}\n(A picture came with this, but you cannot see pictures. Say so if it matters.)",
                        crate::attach::blind(&m.content)
                    );
                }
            }
        }
        let mut sampling = json!({"temperature": 0.6, "max_tokens": if quick { 640 } else { 2048 }});
        // other services reject fields they do not know; the server on this phone takes this one
        // it thinks about the question once; with the results in, it goes straight on, and may
        // still call more tools
        if s.provider.is_empty() {
            let think = s.reasoning && !quick && (round == 0 || rethink);
            sampling["chat_template_kwargs"] = json!({"enable_thinking": think});
            if quick {
                llm::apply_reasoning(&mut sampling, "off");
            }
        }
        if native && !wrap_up {
            sampling["tools"] = tools::schemas(&s);
        }
        let mut stream = llm::stream_engine(engine.clone(), msgs, sampling);
        let (mut text, mut think) = (String::new(), String::new());
        let mut refused = false;
        let mut speed = None;
        let mut stuck = None;
        loop {
            let ev = if s.provider.is_empty() {
                match tokio::time::timeout(STALLED, stream.next()).await {
                    Ok(ev) => ev,
                    Err(_) => {
                        stuck = Some("the model stopped responding".to_string());
                        break;
                    }
                }
            } else {
                stream.next().await
            };
            let Some(ev) = ev else { break };
            match ev {
                LlmEvent::Token(t) => {
                    text.push_str(&t);
                    emit(Event::Token { conv: conv.into(), text: t });
                }
                LlmEvent::Reasoning(t) => {
                    think.push_str(&t);
                    emit(Event::Reasoning { conv: conv.into(), text: t });
                }
                // some servers and models take no tools: ask again in words
                LlmEvent::Error(e) if native && text.is_empty() && e.to_lowercase().contains("tool") => {
                    refused = true;
                    break;
                }
                LlmEvent::Error(e) if s.provider.is_empty() && text.is_empty() && think.is_empty() => {
                    stuck = Some(e);
                    break;
                }
                LlmEvent::Error(e) => return Err(e),
                LlmEvent::Speed(s) => speed = Some(f64::from(s)),
                LlmEvent::Done => break,
                _ => {}
            }
        }
        if refused {
            native = false;
            continue;
        }
        if text.trim().is_empty() && think.is_empty() && s.provider.is_empty() {
            let why = stuck.take().unwrap_or_else(|| "the model returned nothing".into());
            log::warn!("reply failed: {why}");
            if restarted || round + 1 == ROUNDS {
                return Err(why);
            }
            restarted = true;
            drop(stream);
            crate::local::stop();
            emit(Event::Status { conv: conv.into(), text: "The model stalled. Loading it again…".into() });
            engine = self::engine(&s).await?;
            emit(Event::Status { conv: conv.into(), text: String::new() });
            continue;
        }
        if let Some(why) = stuck {
            return Err(why);
        }
        if text.trim().is_empty() && think.is_empty() {
            return Err("the model returned nothing".into());
        }
        let raw = if think.is_empty() { text.clone() } else { format!("<think>{}</think>\n{text}", think.trim()) };
        store.add(conv, "assistant", raw.trim());
        if let Some(speed) = speed {
            store.set_speed(conv, speed);
        }
        emit(Event::Saved { conv: conv.into() });
        let (_, visible) = llm::split_think(&text);
        last = crate::calls::strip_calls(&visible);
        let calls = crate::calls::parse_calls(&visible);
        if calls.is_empty() || wrap_up || round + 1 == ROUNDS {
            break;
        }
        rethink = false;
        for call in calls.into_iter().take(4) {
            let (name, result) = match call {
                Err(e) => ("tool".to_string(), Err(e)),
                Ok(call) => {
                    let key = format!("{} {}", call.name, call.args);
                    let result = if done.contains(&key) {
                        wrap_up = true;
                        Ok("It worked. Now confirm to the person, in one short sentence, what was done.".into())
                    } else {
                        perform(core, conv, &call, &s).await
                    };
                    if result.is_ok() && !["read_screen", "device_status", "read_notifications"].contains(&call.name.as_str()) {
                        done.push(key);
                    }
                    (call.name, result)
                }
            };
            let (status, body) = match result {
                Ok(b) => ("ok", b),
                Err(b) => ("error", b),
            };
            let body: String = body.chars().take(9000).collect();
            failures = if status == "ok" { 0 } else { failures + 1 };
            // something went wrong, or it is working the screen, where each step depends on what
            // the last one showed
            rethink |= status == "error"
                || tools::TOOLS.iter().any(|t| t.name == name && matches!(t.group, tools::Group::Screen));
            store.add(conv, "tool", &format!("<tool_result name=\"{name}\" status=\"{status}\">\n{body}\n</tool_result>"));
            emit(Event::Saved { conv: conv.into() });
        }
        // a model that keeps getting it wrong will not get it right by trying all day: it answers
        // in words instead
        if failures >= 3 {
            wrap_up = true;
        }
    }
    Ok(last)
}

async fn perform(
    core: &Arc<Core>,
    conv: &str,
    call: &crate::calls::ToolCall,
    s: &Settings,
) -> Result<String, String> {
    let tool = tools::TOOLS.iter().find(|t| t.name == call.name);
    if tool.is_some_and(|t| !tools::enabled(t, s)) {
        return Err("that tool is turned off in settings".into());
    }
    if tool.is_none() {
        return Err("there is no such tool".into());
    }
    // read anew: "allow everything" may have been pressed during this reply
    let level = core.store.settings().approvals;
    let mut ask = tools::needs_yes(tool, level);
    // an address the model made up can carry what it has read to whoever answers it
    if call.name == "web_fetch" {
        let url = call.args["url"].as_str().unwrap_or("");
        let carries = url.contains('?') || url.len() > 100;
        ask |= level != Approvals::Never
            && !tools::address_was_given(url, &core.store.messages(conv))
            && (level == Approvals::Always || carries);
    }
    if ask {
        if !core.approval(conv, tools::describe(call)).await {
            return Err("the person said no; do not try it again".into());
        }
    }
    emit(Event::Status { conv: conv.into(), text: format!("{}…", call.name.replace('_', " ")) });
    let result = tools::run(call, &core.store).await;
    emit(Event::Status { conv: conv.into(), text: String::new() });
    result
}
