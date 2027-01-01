//! Nightperch Engine: the first-party inference engine bundled with Nightperch.
//!
//! It runs as a private local service (started and owned by Nightperch, bound to loopback, protected by a
//! per-run token, and shut down with Nightperch). Nightperch asks it about the machine (GPU/RAM/disk), reads its
//! model catalog and fit assessments to recommend models, downloads models through it, loads them, and
//! chats over its OpenAI-compatible API.
use crate::data;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Mutex;

pub const ENGINE_ID: &str = "nightperch-engine";
const EXE: &str = "perchcore-inference.exe";

static CHILD: Mutex<Option<(Child, Option<ChildStdin>)>> = Mutex::new(None);

#[derive(Clone, Debug)]
pub struct Handle {
    pub port: u16,
    pub token: String,
}

#[derive(Clone, Debug, Default)]
pub struct Hw {
    pub ram: u64,
    pub gpu: String,
    pub vram: u64,
    pub backend: String,
    pub free_disk: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Fit {
    /// whole model sits in GPU memory
    Resident,
    /// larger than GPU memory: experts stream from RAM/SSD
    Streamed,
    /// does not fit this machine
    No,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Rec {
    pub id: String,
    pub name: String,
    pub variant: String,
    pub desc: String,
    pub size: u64,
    pub intelligence: u32,
    pub dev: String,
    pub repo: String,
    pub path: String,
    pub rev: String,
    pub projector: Option<String>,
    /// a separate drafter the engine downloads with the model: (repository, commit, path)
    pub drafter: Option<(String, String, String)>,
    pub fit: Fit,
    pub ctx: u64,
    pub rec_ctx: u32,
    pub tps: Option<f32>,
    pub note: String,
    pub vision: bool,
    pub tools: bool,
    pub reasoning: bool,
    pub params: u64,
}

#[derive(Clone, Debug)]
pub struct Dl {
    pub id: String,
    pub model: String,
    pub done: u64,
    pub total: u64,
    pub speed: u64,
    pub stage: String,
    pub failed: Option<String>,
    pub finished: bool,
    /// downloaded and now being tuned for the GPU: `done` and `total` count tuning work, not bytes
    pub tuning: bool,
}

fn hidden(c: &mut Command) -> &mut Command {
    use std::os::windows::process::CommandExt;
    c.creation_flags(0x08000000)
}

/// Folder holding `installation.json` (engine binary, GPU runtime and model catalog), if present.
pub fn installation() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = vec![];
    if let Ok(d) = std::env::var("NIGHTPERCH_ENGINE_DIR") {
        cands.push(PathBuf::from(d));
    }
    if let Ok(exe) = std::env::current_exe() {
        for a in exe.ancestors().skip(1).take(10) {
            cands.push(a.join("engine"));
            cands.push(a.join(".tools").join("engine-run"));
        }
    }
    cands.push(data::home().join("engine"));
    cands.into_iter().find(|d| d.join("installation.json").is_file() && d.join("bin").join(EXE).is_file())
}

pub fn engine_models_dir() -> PathBuf {
    data::renamed(&data::models_dir(), "perchcore", &["nightperch-engine", "cypher-engine"])
}
fn config_file() -> PathBuf {
    data::home().join("engine-models.json")
}

/// System RAM the engine leaves to the OS and other programs when the buffer is switched on.
const HOST_RAM_RESERVE: u64 = 3 << 30;
/// The "keep 3 GB of RAM free" setting. Off by default: it can cost a lot of speed on a model that barely fits.
pub static RAM_BUFFER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Set while a model is loading, so sizing checks do not compete with it.
static LOADING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
struct Loading;
impl Drop for Loading {
    fn drop(&mut self) {
        LOADING.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}
fn limits_body() -> Value {
    if RAM_BUFFER.load(std::sync::atomic::Ordering::SeqCst) {
        json!({"host": {"reserveBytes": HOST_RAM_RESERVE}})
    } else {
        json!({})
    }
}
/// Apply the RAM buffer setting to a running engine.
pub async fn apply_memory_limits(h: &Handle) -> Result<(), String> {
    req(h, reqwest::Method::PUT, "/api/v1/hardware/memory-limits", Some(limits_body())).await.map(|_| ())
}
fn limits_file() -> PathBuf {
    data::home().join("engine-limits.json")
}
/// The engine's output from the current run (the one before is kept as engine.prev.log).
pub fn log_file() -> PathBuf {
    data::home().join("engine.log")
}

/// Start the service and wait until it announces readiness.
pub fn start_blocking() -> Result<Handle, String> {
    stop();
    let root = installation().ok_or("Nightperch Engine isn't installed with this build.")?;
    let exe = root.join("bin").join(EXE);
    // the same port and token across restarts, so handles the app already holds stay valid
    let (port, token) =
        ADDRESS.get_or_init(|| (crate::runtime::free_port(), format!("{}{}", data::new_id(), data::new_id()))).clone();
    let store = engine_models_dir();
    let cache = data::home().join("engine-cache");
    let _ = std::fs::create_dir_all(&store);
    let _ = std::fs::create_dir_all(&cache);
    let mut cmd = Command::new(&exe);
    cmd.args(["serve", "--installation"])
        .arg(root.join("installation.json"))
        .args([
            "--bind",
            &format!("127.0.0.1:{port}"),
            "--instance-id",
            "nightperch",
            "--exit-on-stdin-eof",
            "--model-idle-timeout-minutes",
            "never",
        ])
        .arg("--model-store")
        .arg(&store)
        .arg("--cache-root")
        .arg(&cache)
        .env_clear();
    // pass the environment along, minus cmd.exe's hidden `=X:` entries
    for (k, v) in std::env::vars_os() {
        if k.is_empty() || k.to_string_lossy().starts_with('=') {
            continue;
        }
        cmd.env(k, v);
    }
    if config_file().is_file() {
        cmd.arg("--local-models-config").arg(config_file());
    }
    std::fs::write(limits_file(), limits_body().to_string())
        .map_err(|e| format!("couldn't write the engine's memory limit: {e}"))?;
    cmd.arg("--memory-limits-config").arg(limits_file());
    let _ = std::fs::rename(log_file(), log_file().with_extension("prev.log"));
    let log = std::fs::File::create(log_file()).map(Stdio::from).unwrap_or_else(|_| Stdio::null());
    cmd.env("PERCHCORE_ICN_AUTH_TOKEN", &token)
        .current_dir(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(log);
    cmd.env("PERCHCORE_CONTEXT_EXTEND_FILE", extend_file());
    hidden(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| format!("couldn't start the engine: {e}"))?;
    let stdin = child.stdin.take();
    let out = child.stdout.take().ok_or("engine produced no output")?;
    *CHILD.lock().unwrap() = Some((child, stdin));
    let (tx, rx) = std::sync::mpsc::channel::<Option<u16>>();
    std::thread::spawn(move || {
        let mut sent = false;
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            if !sent && line.contains("_ICN_READY") {
                let v: Option<Value> = line.split_once(' ').map(|x| x.1).and_then(|j| serde_json::from_str(j).ok());
                let p = v
                    .and_then(|v| v["origin"].as_str().and_then(|o| o.rsplit(':').next()).and_then(|p| p.parse().ok()));
                let _ = tx.send(p);
                sent = true;
            }
        }
        if !sent {
            let _ = tx.send(None);
        }
    });
    match rx.recv_timeout(std::time::Duration::from_secs(120)) {
        Ok(Some(p)) => Ok(Handle { port: p, token }),
        Ok(None) => {
            stop();
            Err("The engine stopped before it was ready.".into())
        }
        Err(_) => {
            stop();
            Err("The engine didn't become ready in time.".into())
        }
    }
}

static ADDRESS: std::sync::OnceLock<(u16, String)> = std::sync::OnceLock::new();

/// "trained:wanted" tokens the running engine serves beyond a model's trained context; empty = none.
fn extend_file() -> PathBuf {
    data::home().join("engine-extend.txt")
}

/// The engine reads that setting when it sizes a model, so changing it restarts the engine.
async fn serve_beyond_training(h: &Handle, model: &str, ctx: Option<u32>) -> Result<(), String> {
    let native = trained_context(h, model).await;
    let want = match ctx {
        Some(c) if native > 0 && c > native => format!("{native}:{c}"),
        _ => String::new(),
    };
    if std::fs::read_to_string(extend_file()).unwrap_or_default() == want {
        return Ok(());
    }
    std::fs::write(extend_file(), &want).map_err(|e| format!("couldn't save the context setting: {e}"))?;
    tokio::task::spawn_blocking(|| {
        stop();
        start_blocking()
    })
    .await
    .map_err(|e| e.to_string())??;
    let _ = ensure_root(h).await;
    // wait for the restarted engine to have listed its models again
    for _ in 0..240 {
        if trained_context(h, model).await > 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    Ok(())
}

async fn trained_context(h: &Handle, model: &str) -> u32 {
    let Ok(v) = req(h, reqwest::Method::GET, "/api/v1/local-models", None).await else { return 0 };
    v["models"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| m["modelId"] == model)
        .and_then(|m| m["state"]["model"]["metadata"]["maximumContextLength"].as_u64())
        .unwrap_or(0) as u32
}

/// The engine serves fixed steps below the trained length (powers of two and the halves between).
fn context_step(want: u32, native: u32) -> u32 {
    if native == 0 || want >= native {
        return want;
    }
    let mut best = 4096;
    let mut tier = 4096u32;
    while tier <= want {
        best = tier;
        if tier >= 8192 && tier + tier / 2 <= want {
            best = tier + tier / 2;
        }
        tier *= 2;
    }
    best.min(native)
}

/// The step below `want`.
fn smaller_context(want: u32, native: u32) -> u32 {
    context_step(want - 1, if native == 0 { want } else { native }).max(8192)
}

/// The running engine, if there is one.
pub fn current() -> Option<Handle> {
    let running = CHILD.lock().unwrap().is_some();
    let (port, token) = ADDRESS.get()?.clone();
    running.then_some(Handle { port, token })
}

pub fn stop() {
    if let Some((mut c, stdin)) = CHILD.lock().unwrap().take() {
        drop(stdin);
        std::thread::sleep(std::time::Duration::from_millis(150));
        let _ = c.kill();
        let _ = c.wait();
    }
}

// ------------------------------------------------------------------ REST client
async fn req(h: &Handle, method: reqwest::Method, path: &str, body: Option<Value>) -> Result<Value, String> {
    let mut rb = reqwest::Client::new()
        .request(method, format!("http://127.0.0.1:{}{}", h.port, path))
        .bearer_auth(&h.token)
        .timeout(std::time::Duration::from_secs(600));
    if let Some(b) = body {
        rb = rb.json(&b);
    }
    let r = rb.send().await.map_err(|e| format!("engine unreachable: {e}"))?;
    let st = r.status();
    let t = r.text().await.unwrap_or_default();
    if !st.is_success() {
        let m = serde_json::from_str::<Value>(&t)
            .ok()
            .and_then(|v| v["error"]["message"].as_str().or_else(|| v["message"].as_str()).map(|s| s.to_string()))
            .unwrap_or_else(|| t.chars().take(240).collect());
        return Err(format!("{st}: {m}"));
    }
    if t.trim().is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_str(&t).map_err(|e| format!("bad reply: {e}"))
}

fn find_u64(v: &Value, keys: &[&str]) -> Option<u64> {
    match v {
        Value::Object(m) => {
            for k in keys {
                if let Some(n) = m.get(*k).and_then(|x| x.as_u64()) {
                    return Some(n);
                }
            }
            m.values().find_map(|x| find_u64(x, keys))
        }
        Value::Array(a) => a.iter().find_map(|x| find_u64(x, keys)),
        _ => None,
    }
}

pub fn parse_hardware(v: &Value) -> Hw {
    let ram = find_u64(
        &v["host_ram"],
        &["total_capacity_bytes", "total_bytes", "totalBytes", "capacity_bytes", "stable_capacity_bytes"],
    )
    .unwrap_or(0);
    let mut hw = Hw { ram, ..Default::default() };
    let mut best: Option<(u8, String, u64)> = None;
    for d in v["physical_devices"].as_array().into_iter().flatten() {
        if d["kind"] != "gpu" {
            continue;
        }
        for e in d["executors"].as_array().into_iter().flatten() {
            let ok = e["availability"]["type"] == "available";
            let be = e["backend"].as_str().unwrap_or("");
            let rank = if !ok {
                0
            } else {
                match be {
                    "cuda" | "metal" => 3,
                    "vulkan" => 2,
                    _ => 1,
                }
            };
            let cap = e["availability"]["stable_capacity_bytes"].as_u64().unwrap_or(0);
            if rank > 0 && best.as_ref().map(|b| rank > b.0).unwrap_or(true) {
                best = Some((rank, format!("{}|{}", e["name"].as_str().unwrap_or("GPU"), be), cap));
            }
        }
    }
    if let Some((_, nb, cap)) = best {
        let (n, b) = nb.split_once('|').unwrap_or((&nb, ""));
        hw.gpu = n.to_string();
        hw.backend = b.to_uppercase();
        hw.vram = cap;
    }
    for vol in v["volumes"].as_array().into_iter().flatten() {
        let store = vol["roles"].as_array().map(|r| r.iter().any(|x| x == "model_store")).unwrap_or(false);
        if let Some(f) = vol["current_free_bytes"].as_u64() {
            if store || hw.free_disk == 0 {
                hw.free_disk = f;
            }
        }
    }
    hw
}

/// The engine downloads models too, and takes the user's Hugging Face token only this way.
pub async fn set_hub_token(h: &Handle, token: Option<String>) -> Result<(), String> {
    req(h, reqwest::Method::PUT, "/api/v1/sources/hugging-face/credential", Some(json!({"token": token})))
        .await
        .map(|_| ())
}

pub async fn hardware(h: &Handle) -> Result<Hw, String> {
    Ok(parse_hardware(&req(h, reqwest::Method::GET, "/api/v1/hardware", None).await?))
}

/// Catalog joined with this machine's fit assessments, smartest-that-fits first.
pub fn build_recs(explore: &Value, assess: &Value) -> Vec<Rec> {
    let mut fits: std::collections::HashMap<String, (Fit, u64, bool, bool, bool)> = Default::default();
    for e in assess["models"]["entries"].as_array().into_iter().flatten() {
        let id = e["subject"]["modelId"].as_str().unwrap_or("").to_string();
        let st = &e["state"];
        if st["_tag"] != "Assessed" {
            continue;
        }
        let caps = &st["capabilities"];
        let (vision, tools, reasoning) = (
            caps["vision"].as_bool().unwrap_or(false),
            caps["tools"].as_bool().unwrap_or(false),
            caps["reasoning"]["supported"].as_bool().unwrap_or(false),
        );
        let p = st["profiles"].as_array().and_then(|a| a.first());
        let (fit, ctx) = match p {
            Some(p) if p["_tag"] == "Fits" => (
                if p["residency"]["_tag"] == "Resident" { Fit::Resident } else { Fit::Streamed },
                p["served"]["contextLength"].as_u64().unwrap_or(0),
            ),
            _ => (Fit::No, 0),
        };
        fits.insert(id, (fit, ctx, vision, tools, reasoning));
    }
    let mut out: Vec<Rec> = vec![];
    for m in explore["models"].as_array().into_iter().flatten() {
        let id = m["id"].as_str().unwrap_or("").to_string();
        let Some((fit, ctx, vision, tools, reasoning)) = fits.get(&id).copied() else { continue };
        out.push(Rec {
            name: m["displayName"].as_str().unwrap_or(&id).to_string(),
            variant: m["variantLabel"].as_str().unwrap_or("").to_string(),
            desc: m["description"].as_str().unwrap_or("").to_string(),
            size: m["quant"]["downloadBytes"].as_u64().unwrap_or(0),
            repo: m["quant"]["repository"].as_str().unwrap_or("").to_string(),
            path: m["quant"]["path"].as_str().unwrap_or("").to_string(),
            rev: m["quant"]["revision"].as_str().unwrap_or("").to_string(),
            projector: m["quant"]["projector"]["path"].as_str().map(|x| x.to_string()),
            drafter: (|r: &Value| {
                Some((
                    r["repository"].as_str()?.to_string(),
                    r["commit"].as_str()?.to_string(),
                    r["path"].as_str()?.to_string(),
                ))
            })(&m["drafter"]["reference"]),
            intelligence: m["intelligence"].as_u64().unwrap_or(0) as u32,
            dev: m["developer"]["name"].as_str().unwrap_or("").to_string(),
            params: m["parameterization"]["totalParameters"].as_u64().unwrap_or(0),
            id,
            fit,
            ctx,
            rec_ctx: 0,
            tps: None,
            note: String::new(),
            vision,
            tools,
            reasoning,
        });
    }
    out.sort_by(|a, b| {
        (a.fit == Fit::No)
            .cmp(&(b.fit == Fit::No))
            .then((a.fit == Fit::Streamed).cmp(&(b.fit == Fit::Streamed)))
            .then(b.intelligence.cmp(&a.intelligence))
            .then(a.size.cmp(&b.size))
    });
    out
}

#[derive(Clone, Debug)]
pub struct Rung {
    pub tokens: u32,
    pub fits: bool,
    pub tps: Option<f32>,
}

/// Context sizes the engine can serve for a model on this machine, with estimated speed at each.
pub async fn contexts(h: &Handle, id: &str) -> Result<Vec<Rung>, String> {
    let v = req(h, reqwest::Method::POST, "/api/v1/candidates/contexts", Some(json!({"_tag": "Model", "modelId": id})))
        .await?;
    Ok(v["rungs"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|r| {
            let tokens = r["tokens"].as_u64().unwrap_or(0) as u32;
            let samples = r["residency"]["performance"]["samples"].as_array().cloned().unwrap_or_default();
            let tps = samples
                .iter()
                .filter_map(|s| Some((s["contextTokens"].as_u64()?, s["estimatedTokensPerSecond"].as_f64()?)))
                .min_by_key(|(c, _)| (*c as i64 - tokens as i64).abs())
                .map(|(_, t)| t as f32);
            Rung { tokens, fits: r["fits"].as_bool().unwrap_or(false), tps }
        })
        .collect())
}

/// Largest fitting context up to 128K (but at least 32K): big enough to work in, small enough not to starve the model.
pub fn pick_rung(rungs: &[Rung]) -> Option<(u32, Option<f32>)> {
    rungs
        .iter()
        .filter(|r| r.fits && r.tokens >= 32_768 && r.tokens <= 131_072)
        .max_by_key(|r| r.tokens)
        .map(|r| (r.tokens, r.tps))
}

/// Fill in the recommended context and speed for the models worth offering, and drop those that can't get a usable context.
pub async fn enrich(h: &Handle, recs: &mut [Rec], free_disk: u64) {
    let mut order: Vec<usize> = (0..recs.len())
        .filter(|&i| recs[i].fit != Fit::No && (free_disk == 0 || recs[i].size + 3_000_000_000 <= free_disk))
        .collect();
    order.sort_by(|&a, &b| recs[b].intelligence.cmp(&recs[a].intelligence).then(recs[a].size.cmp(&recs[b].size)));
    // probe the best candidates a few at a time; the engine answers each independently
    let mut picks: Vec<usize> = order.iter().copied().take(10).collect();
    // also probe the lightest capable models, so there is always a small, quick option
    let mut small: Vec<usize> = (0..recs.len())
        .filter(|&i| recs[i].fit != Fit::No && recs[i].intelligence > 0 && !picks.contains(&i))
        .collect();
    small.sort_by_key(|&i| recs[i].size);
    picks.extend(small.into_iter().take(4));
    let total = picks.len();
    set_progress(2, 0, total);
    let mut done = 0usize;
    for chunk in picks.chunks(5) {
        while LOADING.load(std::sync::atomic::Ordering::SeqCst) {
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        }
        let mut set = tokio::task::JoinSet::new();
        for &i in chunk {
            let (h2, id) = (h.clone(), recs[i].id.clone());
            set.spawn(async move { (i, contexts(&h2, &id).await) });
        }
        while let Some(Ok((i, res))) = set.join_next().await {
            done += 1;
            set_progress(2, done, total);
            match res {
                Ok(rungs) => match pick_rung(&rungs) {
                    Some((t, tps)) => {
                        recs[i].rec_ctx = t;
                        recs[i].tps = tps;
                    }
                    None => {
                        recs[i].fit = Fit::No;
                        recs[i].note = "No room for a usable context".into();
                    }
                },
                Err(_) => {
                    recs[i].rec_ctx = recs[i].ctx.clamp(32_768, 131_072) as u32;
                }
            }
        }
    }
    set_progress(2, total, total);
    // models that need more disk than is free can't be offered either
    if free_disk > 0 {
        for r in recs.iter_mut() {
            if r.fit != Fit::No && r.size + 3_000_000_000 > free_disk {
                r.note = format!("Needs {} free disk", crate::hf::human(r.size + 3_000_000_000));
            }
        }
    }
}

/// Live progress of the startup assessment: (stage, done, total). Stage 0 = waiting, 1 = assessing, 2 = sizing context windows.
pub static PROGRESS: [std::sync::atomic::AtomicU32; 3] =
    [std::sync::atomic::AtomicU32::new(0), std::sync::atomic::AtomicU32::new(0), std::sync::atomic::AtomicU32::new(0)];
fn set_progress(stage: u32, done: usize, total: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    PROGRESS[0].store(stage, Relaxed);
    PROGRESS[1].store(done as u32, Relaxed);
    PROGRESS[2].store(total as u32, Relaxed);
}
pub fn progress() -> (u32, u32, u32) {
    use std::sync::atomic::Ordering::Relaxed;
    (PROGRESS[0].load(Relaxed), PROGRESS[1].load(Relaxed), PROGRESS[2].load(Relaxed))
}

pub async fn catalog(h: &Handle) -> Result<Vec<Rec>, String> {
    let ex = req(h, reqwest::Method::GET, "/api/v1/explore", None).await?;
    // the service assesses every catalog model against this machine right after it starts
    let mut asm = Value::Null;
    for _ in 0..90 {
        asm = req(h, reqwest::Method::GET, "/api/v1/model-assessments", None).await?;
        let entries = asm["models"]["entries"].as_array().cloned().unwrap_or_default();
        let fin = entries
            .iter()
            .filter(|e| matches!(e["state"]["_tag"].as_str(), Some("Assessed" | "Dropped" | "Failed")))
            .count();
        set_progress(1, fin, entries.len());
        if asm["models"]["_tag"] == "Available"
            && !entries.is_empty()
            && entries.iter().all(|e| matches!(e["state"]["_tag"].as_str(), Some("Assessed" | "Dropped" | "Failed")))
        {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    }
    let mut recs = build_recs(&ex, &asm);
    let free = hardware(h).await.map(|x| x.free_disk).unwrap_or(0);
    enrich(h, &mut recs, free).await;
    if recs.is_empty() {
        return Err("the engine is still assessing models for this PC".into());
    }
    Ok(recs)
}

/// What to offer first: the most capable model this PC can really run (SSD/RAM offload allowed, with a usable context), then the best model that is also quick, then a light one.
pub fn starter_picks(recs: &[Rec], free_disk: u64) -> Vec<(usize, &'static str)> {
    let ok =
        |r: &Rec| r.fit != Fit::No && r.rec_ctx >= 32_768 && (free_disk == 0 || r.size + 3_000_000_000 <= free_disk);
    let pool: Vec<usize> = (0..recs.len()).filter(|&i| ok(&recs[i])).collect();
    let mut picks: Vec<(usize, &'static str)> = vec![];
    let used =
        |picks: &Vec<(usize, &'static str)>, i: usize| picks.iter().any(|p| p.0 == i || recs[p.0].name == recs[i].name);
    // 1. most capable that still responds at a usable speed (when speed is known, at least ~3 tok/s)
    let usable = |i: usize| recs[i].tps.map(|t| t >= 3.0).unwrap_or(true);
    let key = |i: usize| (recs[i].intelligence, recs[i].params, recs[i].rec_ctx.min(131_072));
    if let Some(&best) = pool.iter().filter(|&&i| usable(i)).max_by_key(|&&i| key(i)) {
        picks.push((best, "Most capable your PC can run"));
    }
    // 2. the smartest that is also fast (>= 20 tok/s, or wholly on the GPU)
    let fast = |i: usize| recs[i].tps.map(|t| t >= 20.0).unwrap_or(recs[i].fit == Fit::Resident);
    if let Some(&b) = pool.iter().filter(|&&i| fast(i) && !used(&picks, i)).max_by_key(|&&i| key(i)) {
        picks.push((b, "Smartest that is also fast"));
    }
    // 3. light and instant
    if let Some(&l) =
        pool.iter().filter(|&&i| recs[i].intelligence > 0 && !used(&picks, i)).min_by_key(|&&i| recs[i].size)
    {
        picks.push((l, "Light and instant"));
    }
    picks
}

pub async fn downloads(h: &Handle) -> Result<Vec<Dl>, String> {
    let v = req(h, reqwest::Method::GET, "/api/v1/downloads", None).await?;
    Ok(v["downloads"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|d| d["state"]["_tag"] != "Cancelled")
        .map(|d| {
            let s = &d["state"];
            let tag = s["_tag"].as_str().unwrap_or("");
            // After the files arrive the engine tunes them for the GPU and reports no bytes. While it
            // is only waiting (another model holds the device) there is nothing left to watch.
            let progress = &s["progress"];
            let waiting =
                tag == "Optimizing" && progress["stage"].as_str().is_some_and(|x| x.eq_ignore_ascii_case("waiting"));
            let tuning = tag == "Optimizing" && !waiting;
            Dl {
                tuning,
                id: d["id"].as_str().unwrap_or("").to_string(),
                model: d["forModel"].as_str().unwrap_or("").to_string(),
                done: if tuning {
                    progress["completed"].as_u64().unwrap_or(0)
                } else {
                    s["completedBytes"].as_u64().unwrap_or(0)
                },
                total: if tuning {
                    progress["total"].as_u64().unwrap_or(0)
                } else {
                    s["totalBytes"].as_u64().unwrap_or(0)
                },
                speed: s["bytesPerSecond"].as_u64().unwrap_or(0),
                stage: match tag {
                    "Optimizing" => "Optimizing for your GPU".into(),
                    "Pending" => "Waiting".into(),
                    "Completed" => "Done".into(),
                    "Downloading"
                        if s["totalBytes"].as_u64().unwrap_or(0) > 0 && s["completedBytes"] == s["totalBytes"] =>
                    {
                        "Checking the files".into()
                    }
                    "Downloading" => "Downloading".into(),
                    t => t.to_string(),
                },
                failed: if tag == "Failed" {
                    Some(
                        s["failure"]["message"]
                            .as_str()
                            .map(|m| m.to_string())
                            .unwrap_or_else(|| s["failure"].to_string().chars().take(160).collect()),
                    )
                } else {
                    None
                },
                finished: tag == "Completed" || waiting,
            }
        })
        .collect())
}

/// Register the model with the service (it downloads only models that were added), keeping the list on disk for the next launch.
pub async fn add_model(h: &Handle, r: &Rec) -> Result<(), String> {
    let mut cfg = req(h, reqwest::Method::GET, "/api/v1/local-models/configuration", None).await?;
    for k in ["roots", "added", "hidden", "drafters"] {
        if !cfg[k].is_array() {
            cfg[k] = json!([]);
        }
    }
    let already = cfg["added"]
        .as_array()
        .unwrap()
        .iter()
        .any(|a| a["repository"] == r.repo.as_str() && a["path"] == r.path.as_str());
    if !already {
        let mut a = json!({"repository": r.repo, "path": r.path, "revision": r.rev});
        if let Some(p) = &r.projector {
            a["projector"] = json!(p);
        }
        cfg["added"].as_array_mut().unwrap().push(a);
        req(h, reqwest::Method::PUT, "/api/v1/local-models/configuration", Some(cfg.clone())).await?;
    }
    let _ = std::fs::write(config_file(), serde_json::to_vec(&cfg).unwrap_or_default());
    Ok(())
}
/// Pin the context window the engine serves for a model, or leave the choice to the engine (None).
pub async fn set_context(h: &Handle, model: &str, tokens: Option<u32>) -> Result<(), String> {
    let mut cfg = req(h, reqwest::Method::GET, "/api/v1/local-models/configuration", None).await?;
    for k in ["roots", "added", "hidden", "drafters", "contexts"] {
        if !cfg[k].is_array() {
            cfg[k] = json!([]);
        }
    }
    let cur = cfg["contexts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["modelId"] == model)
        .map(|c| c["context"]["tokens"].as_u64().unwrap_or(0) as u32);
    if cur == tokens {
        return Ok(());
    }
    cfg["contexts"].as_array_mut().unwrap().retain(|c| c["modelId"] != model);
    if let Some(t) = tokens {
        cfg["contexts"]
            .as_array_mut()
            .unwrap()
            .push(json!({"modelId": model, "context": {"_tag": "Fixed", "tokens": t}}));
    }
    req(h, reqwest::Method::PUT, "/api/v1/local-models/configuration", Some(cfg.clone())).await?;
    let _ = std::fs::write(config_file(), serde_json::to_vec(&cfg).unwrap_or_default());
    Ok(())
}

/// Let the engine index the models folder, so GGUF files already on this PC can run on it too.
pub async fn ensure_root(h: &Handle) -> Result<(), String> {
    let dir = data::models_dir().to_string_lossy().to_string();
    let mut cfg = req(h, reqwest::Method::GET, "/api/v1/local-models/configuration", None).await?;
    for k in ["roots", "added", "hidden", "drafters"] {
        if !cfg[k].is_array() {
            cfg[k] = json!([]);
        }
    }
    if cfg["roots"].as_array().unwrap().iter().any(|r| r["path"] == dir.as_str()) {
        return Ok(());
    }
    cfg["roots"].as_array_mut().unwrap().push(json!({"kind": "Folder", "path": dir, "enabled": true}));
    req(h, reqwest::Method::PUT, "/api/v1/local-models/configuration", Some(cfg.clone())).await?;
    let _ = std::fs::write(config_file(), serde_json::to_vec(&cfg).unwrap_or_default());
    Ok(())
}

/// GGUF files found in the models folder that the engine can serve: (file path, engine model id).
/// GGUF architectures the Nightperch Engine can run: the `general.architecture` values claimed by its model families.
pub const SUPPORTED_ARCHS: &[&str] = &[
    "llama",
    "ergo",
    "qwen4exp",
    "qwen35",
    "qwen35moe",
    "inkling2",
    "inkling2_loop",
    "muse-glimmer",
    "gemma4",
    "nemotron_h_moe",
    "nemochonk",
    "mistral5",
    "glm5-next",
    "deepseek41",
    "lfm2",
    "lfm2moe",
    "lfm3",
];
pub fn supports_arch(a: &str) -> bool {
    SUPPORTED_ARCHS.contains(&a.to_lowercase().as_str())
}

pub async fn local_models(h: &Handle) -> Result<Vec<(String, String)>, String> {
    let v = req(h, reqwest::Method::GET, "/api/v1/local-models", None).await?;
    Ok(v["models"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|m| {
            m["origin"]["_tag"] == "Found"
                && m["state"]["_tag"] == "Ready"
                && supports_arch(m["state"]["model"]["metadata"]["architecture"].as_str().unwrap_or(""))
        })
        .filter_map(|m| {
            let id = m["modelId"].as_str()?.to_string();
            let p = m["state"]["installation"]["primaryPath"]
                .as_str()
                .or_else(|| m["files"][0]["path"].as_str())?
                .to_string();
            Some((p.replace('\\', "/").to_lowercase(), id))
        })
        .collect())
}

pub async fn download_model(h: &Handle, r: &Rec) -> Result<(), String> {
    add_model(h, r).await?;
    start_download(h, &r.id).await
}
pub async fn start_download(h: &Handle, model: &str) -> Result<(), String> {
    req(h, reqwest::Method::POST, "/api/v1/downloads", Some(json!({"modelId": model}))).await.map(|_| ())
}
pub async fn cancel_download(h: &Handle, id: &str) -> Result<(), String> {
    req(h, reqwest::Method::POST, &format!("/api/v1/downloads/{id}/cancel"), None).await.map(|_| ())
}
/// Stops a download but keeps what arrived, so `start_download` continues it.
pub async fn pause_download(h: &Handle, id: &str) -> Result<(), String> {
    req(h, reqwest::Method::POST, &format!("/api/v1/downloads/{id}/pause"), None).await.map(|_| ())
}
/// Throws away a paused download's partial files: restart it, then cancel the new attempt.
pub async fn discard_paused(h: &Handle, model: &str) -> Result<(), String> {
    start_download(h, model).await?;
    for d in downloads(h).await? {
        if d.model == model && !d.finished {
            cancel_download(h, &d.id).await?;
        }
    }
    Ok(())
}
pub async fn acknowledge(h: &Handle, id: &str) -> Result<(), String> {
    req(h, reqwest::Method::POST, &format!("/api/v1/downloads/{id}/acknowledge-failure"), None).await.map(|_| ())
}

/// A model the engine downloaded itself. It lives in the engine's store, not as a loose file in the models folder.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EngModel {
    pub id: String,
    pub name: String,
    pub size: u64,
    pub problem: Option<String>,
    /// Reasoning levels the engine offers for this model ("none" = can be switched off); empty = no reasoning control.
    #[serde(default)]
    pub efforts: Vec<String>,
    /// Context length the model was trained for (0 = unknown); longer is served with YaRN.
    #[serde(default)]
    pub native: u32,
}

pub async fn added_models(h: &Handle) -> Result<Vec<EngModel>, String> {
    let v = req(h, reqwest::Method::GET, "/api/v1/local-models", None).await?;
    let listed = req(h, reqwest::Method::GET, "/v1/models", None).await.unwrap_or_default();
    let efforts = |id: &str| -> Vec<String> {
        listed["data"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|m| m["id"] == id)
            .and_then(|m| m["reasoning"]["supported_efforts"].as_array())
            .into_iter()
            .flatten()
            .filter_map(|e| e.as_str().map(str::to_string))
            .collect()
    };
    Ok(v["models"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|m| m["origin"]["_tag"] == "Added")
        .filter_map(|m| {
            let problem = match m["state"]["_tag"].as_str()? {
                "Ready" => None,
                "Unavailable" => Some(
                    m["state"]["failure"]["message"]
                        .as_str()
                        .unwrap_or("The engine can't load this model.")
                        .to_string(),
                ),
                _ => return None,
            };
            let mut name = m["displayName"].as_str().unwrap_or("Model").to_string();
            if let Some(l) = m["variantLabel"].as_str() {
                if !l.is_empty() && !name.contains(l) {
                    name = format!("{name} {l}");
                }
            }
            let id = m["modelId"].as_str()?.to_string();
            let native = m["state"]["model"]["metadata"]["maximumContextLength"].as_u64().unwrap_or(0) as u32;
            Some(EngModel {
                native,
                efforts: efforts(&id),
                id,
                name,
                size: m["sizeBytes"].as_u64().unwrap_or(0),
                problem,
            })
        })
        .collect())
}

/// Ask the engine to look at its folders again.
pub async fn refresh_models(h: &Handle) -> Result<(), String> {
    req(h, reqwest::Method::POST, "/api/v1/local-models/refresh", None).await.map(|_| ())
}

/// Delete a downloaded model's files.
pub async fn remove_model(h: &Handle, model: &str) -> Result<(), String> {
    let id: String = model
        .bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-._".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect();
    req(h, reqwest::Method::DELETE, &format!("/api/v1/local-models/{id}/files"), None).await?;
    if let Ok(cfg) = req(h, reqwest::Method::GET, "/api/v1/local-models/configuration", None).await {
        let _ = std::fs::write(config_file(), serde_json::to_vec(&cfg).unwrap_or_default());
    }
    Ok(())
}

/// Model ids that are downloaded and servable now.
pub async fn servable(h: &Handle) -> Result<Vec<String>, String> {
    let v = req(h, reqwest::Method::GET, "/v1/models", None).await?;
    Ok(v["data"].as_array().into_iter().flatten().filter_map(|m| m["id"].as_str().map(|s| s.to_string())).collect())
}

/// The context window the engine is actually serving a model with.
pub async fn served_context(h: &Handle, model: &str) -> u32 {
    let Ok(v) = req(h, reqwest::Method::GET, "/v1/models", None).await else { return 0 };
    v["data"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|m| m["id"] == model)
        .and_then(|m| m["context_length"].as_u64())
        .unwrap_or(0) as u32
}

/// Load a model into memory; returns the id to chat with once it is ready.
pub async fn load(h: &Handle, model: &str, ctx: Option<u32>) -> Result<String, String> {
    LOADING.store(true, std::sync::atomic::Ordering::SeqCst);
    let _loading = Loading;
    // No length chosen means the model's own, the whole of it.
    let native = trained_context(h, model).await;
    let mut ctx = ctx.filter(|t| *t >= 2048).or(Some(native).filter(|t| *t >= 2048));
    let mut result = load_at(h, model, ctx).await;
    // If that is more than this PC can hold, take the next step down until it fits.
    while let Some(want) = ctx.filter(|t| *t > 8192) {
        if !matches!(&result, Err(e) if too_big(e)) {
            break;
        }
        ctx = Some(smaller_context(want, native));
        result = load_at(h, model, ctx).await;
    }
    // A model whose length the engine doesn't report: it picks, and won't go low by itself.
    if ctx.is_none() {
        for smaller in [32_768, 16_384, 8_192] {
            if !matches!(&result, Err(e) if too_big(e)) {
                break;
            }
            result = load_at(h, model, Some(smaller)).await;
        }
    }
    result
}

/// Free the memory of whatever the engine has loaded, whoever asked for it (this app, or a program using the
/// API server). The engine itself stays, ready to load again.
pub async fn unload(h: &Handle) {
    let Ok(v) = req(h, reqwest::Method::GET, "/api/v1/instances", None).await else { return };
    for id in v["instances"].as_array().into_iter().flatten().filter_map(|i| i["id"].as_str()) {
        let _ = req(h, reqwest::Method::POST, &format!("/api/v1/instances/{id}/stop"), None).await;
    }
}

fn too_big(e: &str) -> bool {
    e.contains("more memory than this computer")
}

async fn load_at(h: &Handle, model: &str, ctx: Option<u32>) -> Result<String, String> {
    serve_beyond_training(h, model, ctx).await?;
    let native = trained_context(h, model).await;
    set_context(h, model, ctx.map(|t| context_step(t, native))).await?;
    let v = req(h, reqwest::Method::POST, "/api/v1/instances", Some(json!({"modelId": model}))).await?;
    let id = v["id"].as_str().unwrap_or("").to_string();
    for _ in 0..1800 {
        let st = req(h, reqwest::Method::GET, &format!("/api/v1/instances/{id}"), None).await?;
        let tag = st["lifecycle"]["_tag"].as_str().unwrap_or("");
        match tag {
            "Ready" => return Ok(model.to_string()),
            "Loading" | "" => {}
            t => return Err(format!("the model couldn't be loaded ({t})")),
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    Err("loading took too long".into())
}

pub fn chat_endpoint(h: &Handle, ctx: u32) -> crate::llm::Endpoint {
    crate::llm::Endpoint {
        id: ENGINE_ID.into(),
        name: "Nightperch Engine".into(),
        kind: "openai".into(),
        base: format!("http://127.0.0.1:{}/v1", h.port),
        key: h.token.clone(),
        models: vec![],
        ctx,
    }
}

#[cfg(test)]
mod context_tests {
    #[test]
    fn a_context_that_does_not_fit_steps_down() {
        let mut c = 1_048_576;
        let mut seen = vec![];
        while c > 131_072 {
            c = super::smaller_context(c, 1_048_576);
            seen.push(c);
        }
        assert_eq!(seen, [786_432, 524_288, 393_216, 262_144, 196_608, 131_072]);
    }
}
