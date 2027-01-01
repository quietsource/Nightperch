//! The model on the phone: llama.cpp's server, which ships inside the app and is started when a
//! reply is first wanted. It listens on this phone only unless sharing is turned on.
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

struct Running {
    child: Child,
    port: u16,
    started_as: String,
}

static SERVER: Mutex<Option<Running>> = Mutex::new(None);

/// The port other devices use when the model is shared.
pub const SHARED_PORT: u16 = 11500;

pub fn models_dir() -> PathBuf {
    crate::data::dir("models")
}

/// The downloaded models (vision projectors are not listed on their own).
pub fn models() -> Vec<(String, u64)> {
    let mut out: Vec<(String, u64)> = std::fs::read_dir(models_dir())
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let usable = name.ends_with(".gguf") && !name.starts_with("mmproj-");
            usable.then(|| (name, e.metadata().map(|m| m.len()).unwrap_or(0)))
        })
        .collect();
    out.sort();
    out
}

/// A vision projector saved for this model.
pub fn projector(model: &str) -> Option<PathBuf> {
    let p = models_dir().join(format!("mmproj-{model}"));
    p.is_file().then_some(p)
}

/// The cores worth using: all but the slowest, which hold the others back.
fn fast_cores() -> u32 {
    let speeds: Vec<u64> = (0..64)
        .map_while(|n| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{n}/cpufreq/cpuinfo_max_freq")).ok())
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let slowest = speeds.iter().min().copied().unwrap_or(0);
    speeds.iter().filter(|s| **s > slowest).count() as u32
}

pub fn stop() {
    if let Some(mut r) = SERVER.lock().unwrap_or_else(|p| p.into_inner()).take() {
        let _ = r.child.kill();
        let _ = r.child.wait();
    }
}

pub fn loaded() -> Option<String> {
    SERVER.lock().ok()?.as_ref().map(|r| r.started_as.split('|').next().unwrap_or("").to_string())
}

/// The port of a server that has this model loaded, starting one if need be.
pub async fn ensure(model: &str, context: u32, threads: u32, share: Option<&str>) -> Result<u16, String> {
    if model.is_empty() {
        return Err("No model is chosen. Download one under Models, or add a provider.".into());
    }
    // warming up and a first question can both ask at once: one of them loads, the other waits
    static LOADING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _loading = LOADING.lock().await;
    let path = models_dir().join(model);
    if !path.is_file() {
        return Err(format!("{model} is not on this phone any more"));
    }
    let want = format!("{model}|{context}|{threads}|{}", share.unwrap_or(""));
    let mut running = {
        let mut s = SERVER.lock().unwrap_or_else(|p| p.into_inner());
        match s.as_mut() {
            Some(r) => (r.started_as == want && r.child.try_wait().ok().flatten().is_none()).then_some(r.port),
            _ => None,
        }
    };
    // Android freezes and reaps processes in the background: one that is still listed but no
    // longer answers would leave the question waiting for ever
    if let Some(port) = running {
        let answers = crate::llm::http()
            .get(format!("http://127.0.0.1:{port}/health"))
            .timeout(Duration::from_secs(4))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success() || r.status().as_u16() == 503);
        if !answers {
            running = None;
        }
    }
    if let Some(port) = running {
        return Ok(port);
    }
    stop();
    let port = match share {
        Some(_) => SHARED_PORT,
        None => std::net::TcpListener::bind("127.0.0.1:0").and_then(|l| l.local_addr()).map_err(|e| e.to_string())?.port(),
    };
    let libs = crate::data::native_dir();
    let log = std::fs::File::create(crate::data::home().join("server.log")).map_err(|e| e.to_string())?;
    let mut cmd = Command::new(libs.join("libllamaserver.so"));
    cmd.args(["-m".as_ref(), path.as_os_str()])
        .args(["--port", &port.to_string(), "-c", &context.to_string(), "--jinja", "--no-webui", "-np", "1"])
        .args(["--host", if share.is_some() { "0.0.0.0" } else { "127.0.0.1" }]);
    let threads = if threads > 0 { threads } else { fast_cores() };
    if threads > 0 {
        cmd.args(["-t", &threads.to_string()]);
    }
    if let Some(p) = projector(model) {
        cmd.arg("--mmproj").arg(p);
    }
    // a shared server takes the shared key, so other devices can be given it
    cmd.env("LLAMA_API_KEY", share.unwrap_or(crate::runtime::api_key()))
        .env("LD_LIBRARY_PATH", &libs)
        .current_dir(&libs)
        .stdin(Stdio::null())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log);
    let child = cmd.spawn().map_err(|e| format!("the model server could not start: {e}"))?;
    *SERVER.lock().unwrap_or_else(|p| p.into_inner()) = Some(Running { child, port, started_as: want });

    let begun = Instant::now();
    loop {
        tokio::time::sleep(Duration::from_millis(300)).await;
        let ok = crate::llm::http()
            .get(format!("http://127.0.0.1:{port}/health"))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success());
        if ok {
            return Ok(port);
        }
        let exited = match SERVER.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
            Some(r) => r.child.try_wait().ok().flatten().is_some(),
            None => return Err("loading was stopped".into()),
        };
        if exited || begun.elapsed() > Duration::from_secs(300) {
            stop();
            let log = std::fs::read_to_string(crate::data::home().join("server.log")).unwrap_or_default();
            let why: Vec<&str> = log.lines().rev().filter(|l| !l.trim().is_empty()).take(3).collect();
            return Err(format!("the model did not load: {}", why.into_iter().rev().collect::<Vec<_>>().join(" / ")));
        }
    }
}
