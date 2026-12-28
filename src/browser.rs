//! Browser control over the Chrome DevTools Protocol, in a browser of its own (separate profile).
//! Pages are read as numbered controls plus a picture, and acted on with real input events.
//! The user's own browser, with their sign-ins, is used through PC control instead.
use crate::data;
use base64::Engine;
use serde_json::{json, Value};

fn exe() -> Option<String> {
    let pf = std::env::var("ProgramFiles").unwrap_or_default();
    let pf86 = std::env::var("ProgramFiles(x86)").unwrap_or_default();
    let la = std::env::var("LOCALAPPDATA").unwrap_or_default();
    [
        format!("{pf86}\\Microsoft\\Edge\\Application\\msedge.exe"),
        format!("{pf}\\Microsoft\\Edge\\Application\\msedge.exe"),
        format!("{pf}\\Google\\Chrome\\Application\\chrome.exe"),
        format!("{pf86}\\Google\\Chrome\\Application\\chrome.exe"),
        format!("{la}\\Google\\Chrome\\Application\\chrome.exe"),
    ]
    .into_iter()
    .find(|p| std::path::Path::new(p).exists())
}

/// The browser picks a free port and writes it into its profile; a fixed one could be squatted.
fn port() -> Option<u16> {
    std::fs::read_to_string(data::browser_profile().join("DevToolsActivePort"))
        .ok()?
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

async fn get(path: &str) -> Option<Value> {
    crate::llm::http()
        .get(format!("http://127.0.0.1:{}{path}", port()?))
        .timeout(std::time::Duration::from_secs(3))
        .send()
        .await
        .ok()?
        .json()
        .await
        .ok()
}
async fn pages() -> Vec<Value> {
    get("/json")
        .await
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default()
        .into_iter()
        .filter(|x| x["type"] == "page")
        .collect()
}

/// The tab being worked in.
static TAB: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

async fn ensure() -> Result<String, String> {
    let pick = |t: &[Value]| {
        let want = TAB.lock().unwrap().clone();
        t.iter()
            .find(|x| x["id"] == want.as_str())
            .or_else(|| t.first())
            .and_then(|x| x["webSocketDebuggerUrl"].as_str().map(String::from))
    };
    if let Some(u) = pick(&pages().await) {
        return Ok(u);
    }
    let exe = exe().ok_or("Edge or Chrome was not found")?;
    let _ = std::fs::remove_file(data::browser_profile().join("DevToolsActivePort"));
    std::process::Command::new(exe)
        .args([
            "--remote-debugging-port=0".to_string(),
            format!("--user-data-dir={}", data::browser_profile().display()),
            "--no-first-run".into(),
            "--no-default-browser-check".into(),
            "about:blank".into(),
        ])
        .spawn()
        .map_err(|e| e.to_string())?;
    for _ in 0..40 {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        if let Some(u) = pick(&pages().await) {
            return Ok(u);
        }
    }
    Err("browser did not start".into())
}

/// Several protocol commands over one connection; the last one's answer comes back.
async fn cdp_all(calls: Vec<(&'static str, Value)>) -> Result<Value, String> {
    let url = ensure().await?;
    tokio::task::spawn_blocking(move || {
        let (mut ws, _) = tungstenite::connect(url.as_str()).map_err(|e| e.to_string())?;
        // a dialog box (or a hung page) would otherwise block this forever
        if let tungstenite::stream::MaybeTlsStream::Plain(s) = ws.get_ref() {
            let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(30)));
        }
        let mut last = Value::Null;
        for (id, (method, params)) in calls.into_iter().enumerate() {
            ws.send(tungstenite::Message::text(json!({"id":id,"method":method,"params":params}).to_string()))
                .map_err(|e| e.to_string())?;
            loop {
                let m = ws
                    .read()
                    .map_err(|e| format!("the page did not answer (is a dialog box open in the browser?): {e}"))?;
                let tungstenite::Message::Text(t) = m else { continue };
                let v: Value = serde_json::from_str(&t).map_err(|e| e.to_string())?;
                if v["id"] != id {
                    continue;
                }
                if let Some(e) = v.get("error") {
                    return Err(e["message"].as_str().unwrap_or("cdp error").into());
                }
                last = v["result"].clone();
                break;
            }
        }
        let _ = ws.close(None);
        Ok(last)
    })
    .await
    .map_err(|e| e.to_string())?
}
async fn cdp(method: &'static str, params: Value) -> Result<Value, String> {
    cdp_all(vec![(method, params)]).await
}

async fn eval(js: &str) -> Result<String, String> {
    let r = cdp("Runtime.evaluate", json!({"expression": js, "returnByValue": true, "awaitPromise": true})).await?;
    if let Some(e) = r.get("exceptionDetails") {
        return Err(e["exception"]["description"].as_str().unwrap_or("script error").to_string());
    }
    Ok(match &r["result"]["value"] {
        Value::String(s) => s.clone(),
        Value::Null => "null".into(),
        v => v.to_string(),
    })
}

async fn settle() {
    tokio::time::sleep(std::time::Duration::from_millis(350)).await;
    for _ in 0..30 {
        if eval("document.readyState").await.map(|s| s == "complete").unwrap_or(false) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    }
}

const NUMBER: &str = r#"(() => {
  const seen = el => { const r = el.getBoundingClientRect(), s = getComputedStyle(el); return r.width > 3 && r.height > 3 && r.bottom > 0 && r.top < innerHeight && s.visibility !== 'hidden' && s.display !== 'none'; };
  const list = [...document.querySelectorAll('a[href],button,input,textarea,select,summary,[role=button],[role=link],[role=tab],[role=menuitem],[role=checkbox],[role=option],[contenteditable=true],[onclick]')].filter(e => e.type !== 'hidden' && seen(e)).slice(0, 150);
  window.__np = list;
  const label = e => (e.getAttribute('aria-label') || (e.tagName === 'INPUT' && e.type !== 'submit' && e.type !== 'button' ? e.placeholder || e.name : e.innerText || e.value) || e.title || e.alt || '').replace(/\s+/g, ' ').trim().slice(0, 80);
  const kind = e => e.tagName === 'A' ? 'link' : e.tagName === 'INPUT' ? (e.type || 'text') + ' field' : e.tagName === 'TEXTAREA' ? 'text field' : e.tagName === 'SELECT' ? 'dropdown' : e.getAttribute('role') || e.tagName.toLowerCase();
  const rows = list.map((e, i) => `[${i + 1}] ${kind(e)} "${label(e)}"` + (e.type === 'password' ? ' (password)' : e.value && e.tagName !== 'BUTTON' && e.type !== 'submit' ? ` = "${String(e.value).slice(0, 60)}"` : ''));
  const pct = Math.round(100 * (scrollY + innerHeight) / Math.max(1, document.documentElement.scrollHeight));
  return `${document.title}\n${location.href}\nScrolled to ${Math.min(100, pct)}% of the page.\n\n${rows.join('\n')}\n\nTEXT:\n${document.body.innerText.slice(0, 5000)}`;
})()"#;

/// The page as it is now: numbered controls, text, and a picture for models that can see.
async fn look() -> Result<String, String> {
    let mut out = eval(NUMBER).await?;
    let others: Vec<String> = pages()
        .await
        .iter()
        .enumerate()
        .map(|(i, p)| format!("{}: {}", i + 1, p["title"].as_str().unwrap_or("")))
        .collect();
    if others.len() > 1 {
        out.push_str(&format!("\n\nTABS {}", others.join(" | ")));
    }
    let r = cdp("Page.captureScreenshot", json!({"format":"jpeg","quality":70})).await?;
    let b = base64::engine::general_purpose::STANDARD
        .decode(r["data"].as_str().unwrap_or(""))
        .map_err(|e| e.to_string())?;
    let p = data::shots_dir().join(format!("screen-page-{}.jpg", data::now()));
    std::fs::write(&p, b).map_err(|e| e.to_string())?;
    out.push_str(&crate::attach::image_marker(&p));
    Ok(out)
}

fn number(a: &Value, k: &str) -> Option<u64> {
    a[k].as_u64()
        .or_else(|| a[k].as_str().and_then(|s| s.trim().trim_start_matches('[').trim_end_matches(']').parse().ok()))
}

/// JavaScript that yields the element an action means: by number, CSS selector or visible text.
fn find(a: &Value) -> Result<String, String> {
    if let Some(n) = number(a, "element") {
        return Ok(format!("(window.__np||[])[{}]", n.saturating_sub(1)));
    }
    let t = a["target"]
        .as_str()
        .or_else(|| a["selector"].as_str())
        .filter(|t| !t.is_empty())
        .ok_or("say which element: 'element' (a number from browser_look) or 'target'")?;
    let t = serde_json::to_string(t).unwrap();
    Ok(format!("(() => {{ const t={t}; try {{ const q=document.querySelector(t); if(q) return q; }} catch(e) {{}} const all=[...document.querySelectorAll('a,button,input,textarea,[role=button],[role=link],label,li,span,div')]; const name=e=>(e.innerText||e.value||e.getAttribute('aria-label')||e.placeholder||'').trim().toLowerCase(); return all.find(e=>name(e)===t.toLowerCase())||all.find(e=>/^(A|BUTTON)$/.test(e.tagName)&&name(e).includes(t.toLowerCase())); }})()"))
}

async fn click(a: &Value) -> Result<(), String> {
    let js = format!("(() => {{ const el={}; if(!el) throw new Error('no such element; call browser_look for the current numbers'); el.scrollIntoView({{block:'center'}}); const r=el.getBoundingClientRect(); return JSON.stringify([r.x+r.width/2, r.y+r.height/2]); }})()", find(a)?);
    let at: [f64; 2] = serde_json::from_str(&eval(&js).await?).map_err(|e| e.to_string())?;
    let ev = |kind: &str| json!({"type": kind, "x": at[0], "y": at[1], "button": "left", "clickCount": 1});
    cdp_all(vec![
        ("Input.dispatchMouseEvent", ev("mouseMoved")),
        ("Input.dispatchMouseEvent", ev("mousePressed")),
        ("Input.dispatchMouseEvent", ev("mouseReleased")),
    ])
    .await
    .map(|_| ())
}

fn key_events(name: &str) -> Result<Vec<(&'static str, Value)>, String> {
    let (key, code, text): (&str, u32, &str) = match name.to_lowercase().as_str() {
        "enter" => ("Enter", 13, "\r"),
        "tab" => ("Tab", 9, ""),
        "escape" | "esc" => ("Escape", 27, ""),
        "backspace" => ("Backspace", 8, ""),
        "delete" => ("Delete", 46, ""),
        "up" => ("ArrowUp", 38, ""),
        "down" => ("ArrowDown", 40, ""),
        "left" => ("ArrowLeft", 37, ""),
        "right" => ("ArrowRight", 39, ""),
        "pageup" => ("PageUp", 33, ""),
        "pagedown" => ("PageDown", 34, ""),
        "home" => ("Home", 36, ""),
        "end" => ("End", 35, ""),
        other => return Err(format!("unsupported key '{other}'")),
    };
    let ev = |kind: &str| json!({"type": kind, "key": key, "code": key, "windowsVirtualKeyCode": code, "text": if kind == "keyDown" { text } else { "" }});
    Ok(vec![("Input.dispatchKeyEvent", ev("keyDown")), ("Input.dispatchKeyEvent", ev("keyUp"))])
}

pub async fn run(name: &str, a: &Value) -> Result<String, String> {
    let s = |k: &str| a[k].as_str().unwrap_or("").to_string();
    let said = match name {
        "browser_open" => {
            let url = s("url").trim().to_string();
            if url.is_empty() {
                return Err("'url' is required".into());
            }
            let url = if url.contains("://") || ["data:", "about:"].iter().any(|p| url.starts_with(p)) {
                url
            } else {
                format!("https://{url}")
            };
            if a["new_tab"].as_bool().unwrap_or(false) && !pages().await.is_empty() {
                let made = cdp("Target.createTarget", json!({"url": "about:blank"})).await?;
                *TAB.lock().unwrap() = made["targetId"].as_str().unwrap_or("").into();
            }
            let nav = cdp("Page.navigate", json!({"url": url})).await?;
            if let Some(e) = nav["errorText"].as_str().filter(|e| !e.is_empty()) {
                return Err(format!("could not open {url}: {e}"));
            }
            settle().await;
            format!("Opened {url}.")
        }
        "browser_look" | "browser_read" | "browser_screenshot" => return look().await,
        "browser_click" => {
            click(a).await?;
            settle().await;
            "Clicked.".into()
        }
        "browser_type" => {
            let text = s("text");
            let js = format!("(() => {{ const el={}; if(!el) throw new Error('no such element; call browser_look for the current numbers'); if(el.type==='password') throw new Error('that is a password field: ask the user to type it themselves'); el.focus(); if(el.tagName==='SELECT') {{ const t={t}.toLowerCase(); const o=[...el.options].find(o=>o.text.toLowerCase().includes(t)||o.value.toLowerCase()===t); if(!o) throw new Error('no such option'); el.value=o.value; el.dispatchEvent(new Event('change',{{bubbles:true}})); return 'picked'; }} if(el.select) el.select(); else if(el.isContentEditable) document.execCommand('selectAll'); else throw new Error('that element does not take text'); return 'ready'; }})()", find(a)?, t = serde_json::to_string(&text).unwrap());
            let picked = eval(&js).await? == "picked";
            if !picked {
                cdp("Input.insertText", json!({"text": text})).await?;
            }
            if a["submit"].as_bool().unwrap_or(false) {
                cdp_all(key_events("enter")?).await?;
                settle().await;
            }
            "Typed.".into()
        }
        "browser_key" => {
            cdp_all(key_events(&s("key"))?).await?;
            settle().await;
            "Sent.".into()
        }
        "browser_scroll" => {
            let n = number(a, "amount").unwrap_or(1).clamp(1, 20) as i64;
            let sign = if s("direction") == "up" { -1 } else { 1 };
            eval(&format!("scrollBy(0, {} * innerHeight * 0.85)", sign * n)).await?;
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            "Scrolled.".into()
        }
        "browser_back" => {
            eval("history.back()").await?;
            settle().await;
            "Went back.".into()
        }
        "browser_tab" => {
            let tabs = pages().await;
            let n = number(a, "number").ok_or("'number' is required")? as usize;
            let t = tabs.get(n.wrapping_sub(1)).ok_or("no tab with that number")?;
            *TAB.lock().unwrap() = t["id"].as_str().unwrap_or("").into();
            "Switched tab.".into()
        }
        "browser_eval" => return eval(&s("js")).await.map(|s| s.chars().take(8000).collect()),
        _ => return Err(format!("unknown browser tool {name}")),
    };
    Ok(format!("{said}\n\n{}", look().await?))
}
