//! Browser control over the Chrome DevTools Protocol (Edge/Chrome, isolated profile).
use crate::data;
use base64::Engine;
use serde_json::{json, Value};

const PORT: u16 = 9333;

fn exe() -> Option<String> {
    let pf = std::env::var("ProgramFiles").unwrap_or_default();
    let pf86 = std::env::var("ProgramFiles(x86)").unwrap_or_default();
    let la = std::env::var("LOCALAPPDATA").unwrap_or_default();
    [format!("{pf86}\\Microsoft\\Edge\\Application\\msedge.exe"), format!("{pf}\\Microsoft\\Edge\\Application\\msedge.exe"),
     format!("{pf}\\Google\\Chrome\\Application\\chrome.exe"), format!("{pf86}\\Google\\Chrome\\Application\\chrome.exe"), format!("{la}\\Google\\Chrome\\Application\\chrome.exe")]
        .into_iter().find(|p| std::path::Path::new(p).exists())
}

async fn targets() -> Option<Vec<Value>> {
    crate::llm::http().get(format!("http://127.0.0.1:{PORT}/json")).timeout(std::time::Duration::from_secs(3)).send().await.ok()?.json().await.ok()
}

async fn ensure() -> Result<String, String> {
    if let Some(t) = targets().await { if let Some(u) = page_ws(&t) { return Ok(u); } }
    let exe = exe().ok_or("Edge or Chrome was not found")?;
    std::process::Command::new(exe)
        .args([format!("--remote-debugging-port={PORT}"), format!("--user-data-dir={}", data::browser_profile().display()), "--no-first-run".into(), "--no-default-browser-check".into(), "--remote-allow-origins=*".into(), "about:blank".into()])
        .spawn().map_err(|e| e.to_string())?;
    for _ in 0..40 {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        if let Some(t) = targets().await { if let Some(u) = page_ws(&t) { return Ok(u); } }
    }
    Err("browser did not start".into())
}
fn page_ws(t: &[Value]) -> Option<String> {
    t.iter().find(|x| x["type"] == "page").and_then(|x| x["webSocketDebuggerUrl"].as_str().map(String::from))
}

async fn cdp(method: &'static str, params: Value) -> Result<Value, String> {
    let url = ensure().await?;
    tokio::task::spawn_blocking(move || {
        let (mut ws, _) = tungstenite::connect(url.as_str()).map_err(|e| e.to_string())?;
        // a dialog box (or a hung page) would otherwise block this forever
        if let tungstenite::stream::MaybeTlsStream::Plain(s) = ws.get_ref() { let _ = s.set_read_timeout(Some(std::time::Duration::from_secs(30))); }
        ws.send(tungstenite::Message::text(json!({"id":1,"method":method,"params":params}).to_string())).map_err(|e| e.to_string())?;
        loop {
            let m = ws.read().map_err(|e| format!("the page did not answer (is a dialog box open in the browser?): {e}"))?;
            if let tungstenite::Message::Text(t) = m {
                let v: Value = serde_json::from_str(&t).map_err(|e| e.to_string())?;
                if v["id"] == 1 { let _ = ws.close(None); return if let Some(e) = v.get("error") { Err(e["message"].as_str().unwrap_or("cdp error").into()) } else { Ok(v["result"].clone()) }; }
            }
        }
    }).await.map_err(|e| e.to_string())?
}

async fn eval(js: &str) -> Result<String, String> {
    let r = cdp("Runtime.evaluate", json!({"expression": js, "returnByValue": true, "awaitPromise": true})).await?;
    if let Some(e) = r.get("exceptionDetails") { return Err(e["exception"]["description"].as_str().unwrap_or("script error").to_string()); }
    Ok(match &r["result"]["value"] { Value::String(s) => s.clone(), Value::Null => "null".into(), v => v.to_string() })
}

pub async fn run(name: &str, a: &Value) -> Result<String, String> {
    let s = |k: &str| a[k].as_str().unwrap_or("").to_string();
    match name {
        "browser_open" => {
            let url = s("url").trim().to_string();
            if url.is_empty() { return Err("'url' is required".into()); }
            let url = if url.contains("://") || ["data:", "about:", "file:"].iter().any(|p| url.starts_with(p)) { url } else { format!("https://{url}") };
            let nav = cdp("Page.navigate", json!({"url": url})).await?;
            if let Some(e) = nav["errorText"].as_str().filter(|e| !e.is_empty()) { return Err(format!("could not open {url}: {e}")); }
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            for _ in 0..40 { tokio::time::sleep(std::time::Duration::from_millis(300)).await; if eval("document.readyState").await.map(|s| s == "complete").unwrap_or(false) { break; } }
            eval("document.title + ' — ' + location.href").await
        }
        "browser_read" => {
            let js = "(() => { const links=[...document.querySelectorAll('a[href]')].slice(0,40).map(a=>(a.innerText||'').trim().slice(0,60)+' -> '+a.href).filter(x=>x.length>6).join('\\n'); return document.title+'\\n'+location.href+'\\n\\n'+document.body.innerText.slice(0,9000)+'\\n\\nLINKS:\\n'+links; })()";
            eval(js).await
        }
        "browser_click" => {
            let t = serde_json::to_string(&s("target")).unwrap();
            eval(&format!("(() => {{ const t={t}; let el=null; try {{ el=document.querySelector(t); }} catch(e) {{}} if(!el) el=[...document.querySelectorAll('a,button,input[type=submit],[role=button],label,li,span,div')].find(e=>(e.innerText||e.value||'').trim().toLowerCase()===t.toLowerCase()) || [...document.querySelectorAll('a,button,[role=button]')].find(e=>(e.innerText||e.value||'').toLowerCase().includes(t.toLowerCase())); if(!el) throw new Error('no element found for '+t); el.scrollIntoView(); el.click(); return 'clicked '+(el.innerText||el.tagName).slice(0,60); }})()")).await
        }
        "browser_type" => {
            let sel = serde_json::to_string(&s("selector")).unwrap();
            let txt = serde_json::to_string(&s("text")).unwrap();
            let sub = a["submit"].as_bool().unwrap_or(false);
            eval(&format!("(() => {{ const el=document.querySelector({sel}); if(!el) throw new Error('no element for selector'); el.focus(); if(el.isContentEditable) el.textContent={txt}; else {{ const proto=el.tagName==='TEXTAREA'?HTMLTextAreaElement.prototype:el.tagName==='SELECT'?HTMLSelectElement.prototype:el.tagName==='INPUT'?HTMLInputElement.prototype:null; if(!proto) throw new Error('that element does not take text'); Object.getOwnPropertyDescriptor(proto,'value').set.call(el,{txt}); }} el.dispatchEvent(new Event('input',{{bubbles:true}})); el.dispatchEvent(new Event('change',{{bubbles:true}})); if({sub}) {{ el.dispatchEvent(new KeyboardEvent('keydown',{{key:'Enter',code:'Enter',keyCode:13,bubbles:true}})); if(el.form) (el.form.requestSubmit?el.form.requestSubmit():el.form.submit()); }} return 'typed'; }})()")).await
        }
        "browser_eval" => eval(&s("js")).await.map(|s| s.chars().take(8000).collect()),
        "browser_screenshot" => {
            let r = cdp("Page.captureScreenshot", json!({"format":"png"})).await?;
            let b = base64::engine::general_purpose::STANDARD.decode(r["data"].as_str().unwrap_or("")).map_err(|e| e.to_string())?;
            let p = data::shots_dir().join(format!("page-{}.png", data::now()));
            std::fs::write(&p, b).map_err(|e| e.to_string())?;
            Ok(format!("Saved {}", p.display()))
        }
        _ => Err(format!("unknown browser tool {name}")),
    }
}
