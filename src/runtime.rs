//! Auto-installs llama.cpp (llama-server) into the managed data space — with the right GPU backend — and runs it.
use crate::{cfg::ModelCfg, data};
use futures::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tokio::io::AsyncWriteExt;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RtInfo {
    pub tag: String,
    pub backend: String,
    pub exe: String,
    #[serde(default)]
    pub devices: String,
}

#[derive(Clone, Debug)]
pub enum RtEvent {
    Stage(String),
    Progress(f32),
    Done(RtInfo),
    Error(String),
}

#[derive(Clone, Debug, Default)]
pub struct Gpu {
    pub name: String,
    pub vendor: String,
    pub vram_mb: u64,
}
#[derive(Clone, Debug, Default)]
pub struct Hardware {
    pub gpus: Vec<Gpu>,
    pub cuda: Option<f32>,
    pub driver: String,
}
impl Hardware {
    pub fn best_vram_mb(&self) -> u64 {
        self.gpus.iter().map(|g| g.vram_mb).max().unwrap_or(0)
    }
    pub fn summary(&self) -> String {
        if self.gpus.is_empty() {
            return "No dedicated GPU found — CPU inference".into();
        }
        self.gpus
            .iter()
            .map(|g| {
                if g.vram_mb > 0 {
                    format!("{} ({} GB)", g.name, (g.vram_mb as f64 / 1024.0).round())
                } else {
                    g.name.clone()
                }
            })
            .collect::<Vec<_>>()
            .join(" · ")
    }
}

fn info_path() -> PathBuf {
    data::runtime_dir().join("current.json")
}
pub fn installed() -> Option<RtInfo> {
    let i: RtInfo = serde_json::from_str(&std::fs::read_to_string(info_path()).ok()?).ok()?;
    Path::new(&i.exe).exists().then_some(i)
}

trait Hidden {
    fn hidden(&mut self) -> &mut Self;
}
impl Hidden for std::process::Command {
    fn hidden(&mut self) -> &mut Self {
        use std::os::windows::process::CommandExt;
        self.creation_flags(0x08000000)
    }
}

fn run_ps(script: &str) -> String {
    std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .hidden()
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default()
}
fn nvidia_smi() -> Option<std::path::PathBuf> {
    let sys = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
    [
        PathBuf::from(&sys).join("System32\\nvidia-smi.exe"),
        PathBuf::from("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe"),
    ]
    .into_iter()
    .find(|p| p.exists())
    // never searched for by name: the current folder would be looked in first
}

/// Inspect the machine: every video adapter, accurate NVIDIA VRAM, driver-supported CUDA version.
pub fn detect_hardware() -> Hardware {
    let mut hw = Hardware::default();
    let out = run_ps("Get-CimInstance Win32_VideoController | ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }; \"--REG--\"; Get-ItemProperty 'HKLM:\\SYSTEM\\ControlSet001\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | Where-Object { $_.DriverDesc } | ForEach-Object { \"$($_.DriverDesc)|$($_.'HardwareInformation.qwMemorySize')\" }");
    let (cim, reg) = out.split_once("--REG--").unwrap_or((&out, ""));
    let reg_mem = |name: &str| {
        reg.lines()
            .filter_map(|l| {
                let (n, m) = l.split_once('|')?;
                (n.trim() == name).then(|| m.trim().parse::<u64>().ok()).flatten()
            })
            .max()
            .unwrap_or(0)
    };
    for l in cim.lines() {
        let Some((name, ram)) = l.split_once('|') else { continue };
        let name = name.trim().to_string();
        let low = name.to_lowercase();
        if name.is_empty()
            || ["microsoft basic", "virtual", "parsec", "remote", "displaylink", "citrix", "meta"]
                .iter()
                .any(|b| low.contains(b))
        {
            continue;
        }
        let vendor =
            if low.contains("nvidia") || low.contains("geforce") || low.contains("quadro") || low.contains("rtx") {
                "nvidia"
            } else if low.contains("amd") || low.contains("radeon") {
                "amd"
            } else if low.contains("intel") {
                "intel"
            } else {
                "other"
            };
        let bytes = reg_mem(&name).max(ram.trim().parse::<u64>().unwrap_or(0));
        hw.gpus.push(Gpu { name, vendor: vendor.into(), vram_mb: bytes / (1024 * 1024) });
    }
    if let Some(smi) = nvidia_smi() {
        if let Ok(o) = std::process::Command::new(&smi).hidden().output() {
            let t = String::from_utf8_lossy(&o.stdout);
            hw.cuda = regex::Regex::new(r"CUDA (?:UMD )?Version:\s*(\d+\.\d+)")
                .unwrap()
                .captures(&t)
                .and_then(|c| c[1].parse().ok());
            hw.driver = regex::Regex::new(r"(?:Driver|KMD) Version:\s*([\d.]+)")
                .unwrap()
                .captures(&t)
                .map(|c| c[1].to_string())
                .unwrap_or_default();
        }
        if let Ok(o) = std::process::Command::new(&smi)
            .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
            .hidden()
            .output()
        {
            for l in String::from_utf8_lossy(&o.stdout).lines() {
                if let Some((n, m)) = l.split_once(',') {
                    let (n, m) = (n.trim(), m.trim().parse::<u64>().unwrap_or(0));
                    if let Some(g) = hw
                        .gpus
                        .iter_mut()
                        .find(|g| g.vendor == "nvidia" && (g.name == n || n.contains(&g.name) || g.name.contains(n)))
                    {
                        g.vram_mb = m;
                    } else {
                        hw.gpus.push(Gpu { name: n.into(), vendor: "nvidia".into(), vram_mb: m });
                    }
                }
            }
        }
    }
    hw
}

/// Ordered list of backends to try, best first.
pub fn plan(pref: &str, hw: &Hardware) -> Vec<String> {
    if pref != "auto" {
        return vec![pref.to_string(), "cpu".into()].into_iter().fold(vec![], |mut v, x| {
            if !v.contains(&x) {
                v.push(x);
            }
            v
        });
    }
    let has = |v: &str| hw.gpus.iter().any(|g| g.vendor == v);
    let vk = Path::new(&std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into()))
        .join("System32\\vulkan-1.dll")
        .exists();
    let mut p = vec![];
    if has("nvidia") && hw.cuda.is_some() {
        p.push("cuda".to_string());
    }
    if vk && (has("nvidia") || has("amd") || has("intel") || has("other")) {
        p.push("vulkan".into());
    }
    p.push("cpu".into());
    p
}

fn cuda_ver(name: &str) -> Option<f32> {
    regex::Regex::new(r"cuda-(\d+\.\d+)").unwrap().captures(name).and_then(|c| c[1].parse().ok())
}

fn pick_asset(assets: &[Value], backend: &str, hw_cuda: Option<f32>) -> Option<(String, String)> {
    let cands = |tok: &str| -> Vec<(String, String)> {
        assets
            .iter()
            .filter_map(|a| {
                let n = a["name"].as_str()?.to_lowercase();
                let u = a["browser_download_url"].as_str()?;
                (n.ends_with(".zip")
                    && n.contains("bin-win")
                    && n.contains(tok)
                    && n.contains("x64")
                    && !n.starts_with("cudart"))
                .then(|| (n, u.to_string()))
            })
            .collect()
    };
    match backend {
        "cuda" => {
            let limit = hw_cuda.unwrap_or(12.4);
            let mut c: Vec<_> = cands("cuda")
                .into_iter()
                .filter(|(n, _)| cuda_ver(n).map(|v| v <= limit + 0.001).unwrap_or(false))
                .collect();
            c.sort_by(|a, b| cuda_ver(&b.0).partial_cmp(&cuda_ver(&a.0)).unwrap());
            c.into_iter().next()
        }
        other => cands(other).into_iter().next(),
    }
}

async fn download_to(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    out: &mut futures::channel::mpsc::Sender<RtEvent>,
    lo: f32,
    hi: f32,
) -> Result<(), String> {
    let resp = client.get(url).header("User-Agent", "Nightperch/0.1").send().await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let total = resp.content_length().unwrap_or(0);
    let mut f = tokio::fs::File::create(dest).await.map_err(|e| e.to_string())?;
    let mut got = 0u64;
    let mut s = resp.bytes_stream();
    let mut last = std::time::Instant::now();
    while let Some(c) = s.next().await {
        let c = c.map_err(|e| e.to_string())?;
        f.write_all(&c).await.map_err(|e| e.to_string())?;
        got += c.len() as u64;
        if total > 0 && last.elapsed().as_millis() > 100 {
            last = std::time::Instant::now();
            let _ = out.send(RtEvent::Progress(lo + (hi - lo) * got as f32 / total as f32)).await;
        }
    }
    f.flush().await.map_err(|e| e.to_string())?;
    if total > 0 && got != total {
        return Err("the download was cut short".into());
    }
    Ok(())
}

/// Check a download against the SHA-256 GitHub publishes for it, before anything in it is run.
fn verify(file: &Path, assets: &[Value], name: &str) -> Result<(), String> {
    let asset = assets.iter().find(|a| a["name"].as_str() == Some(name));
    // releases from before GitHub listed digests have nothing to compare with
    let Some(want) = asset.and_then(|a| a["digest"].as_str()).and_then(|d| d.strip_prefix("sha256:")) else {
        return Ok(());
    };
    if crate::update::sha256(file).is_some_and(|(got, _)| got.eq_ignore_ascii_case(want)) {
        Ok(())
    } else {
        Err(format!("{name} did not match its published checksum"))
    }
}

/// Remove builds other than the installed one. Only safe before any server has been started.
pub fn clean_old() {
    let Some(info) = installed() else { return };
    let exe = PathBuf::from(&info.exe);
    let Ok(dirs) = std::fs::read_dir(data::runtime_dir()) else { return };
    for d in dirs.flatten().map(|e| e.path()).filter(|d| d.is_dir() && !exe.starts_with(d)) {
        let _ = std::fs::remove_dir_all(d);
    }
}

fn find_server(dir: &Path) -> Option<PathBuf> {
    walkdir::WalkDir::new(dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .find(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case("llama-server.exe"))
        .map(|e| e.path().to_path_buf())
}

/// Ask the freshly installed server which compute devices it can actually use.
fn list_devices(exe: &Path) -> String {
    let mut c = std::process::Command::new(exe);
    c.arg("--list-devices").hidden();
    if let Some(d) = exe.parent() {
        c.current_dir(d);
    }
    c.output()
        .map(|o| format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
        .unwrap_or_default()
}
fn device_lines(t: &str) -> String {
    t.lines().filter(|l| l.contains("MiB")).map(|l| l.trim().to_string()).collect::<Vec<_>>().join(" · ")
}

fn extract(zip_path: &Path, dest: &Path) -> Result<(), String> {
    let f = std::fs::File::open(zip_path).map_err(|e| e.to_string())?;
    let mut z = zip::ZipArchive::new(f).map_err(|e| e.to_string())?;
    z.extract(dest).map_err(|e| e.to_string())
}

async fn releases(client: &reqwest::Client) -> Result<Vec<Value>, String> {
    client
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=12")
        .header("User-Agent", "Nightperch")
        .timeout(std::time::Duration::from_secs(60))
        .send()
        .await
        .map_err(|e| e.to_string())?
        .json()
        .await
        .map_err(|e| e.to_string())
}
/// The newest releases occasionally have no binaries yet: take the first with a Windows CPU build.
fn with_binaries(list: Vec<Value>) -> Option<Value> {
    list.into_iter().find(|r| {
        r["assets"]
            .as_array()
            .map(|a| a.iter().any(|x| x["name"].as_str().map(|n| n.contains("bin-win-cpu-x64")).unwrap_or(false)))
            .unwrap_or(false)
    })
}
/// llama.cpp tags its builds `b1234`.
pub fn newer_build(found: &str, have: &str) -> bool {
    let n = |t: &str| t.strip_prefix('b').and_then(|d| d.parse::<u64>().ok());
    matches!((n(found), n(have)), (Some(a), Some(b)) if a > b)
}
/// The installed build and the newer one there is, if any. Silent when GitHub can't be reached.
pub async fn newer_than(have: String) -> Option<(String, String)> {
    let rel = with_binaries(releases(&reqwest::Client::new()).await.ok()?)?;
    let found = rel["tag_name"].as_str().filter(|t| newer_build(t, &have))?.to_string();
    Some((have, found))
}

pub fn install(backend_pref: String) -> impl futures::Stream<Item = RtEvent> {
    iced::stream::channel(32, async move |mut out: futures::channel::mpsc::Sender<RtEvent>| {
        macro_rules! fail {
            ($e:expr) => {{
                let _ = out.send(RtEvent::Error($e.to_string())).await;
                return;
            }};
        }
        let _ = out.send(RtEvent::Stage("Detecting your graphics hardware".into())).await;
        let hw = tokio::task::spawn_blocking(detect_hardware).await.unwrap_or_default();
        let order = plan(&backend_pref, &hw);
        let _ = out.send(RtEvent::Stage(format!("{} — trying {}", hw.summary(), order.join(" → ")))).await;
        let client = reqwest::Client::new();
        let list = match releases(&client).await {
            Ok(v) => v,
            Err(e) => fail!(e),
        };
        let Some(rel) = with_binaries(list) else { fail!("no llama.cpp release with Windows binaries was found") };
        let tag = rel["tag_name"].as_str().unwrap_or("unknown").to_string();
        let assets = rel["assets"].as_array().cloned().unwrap_or_default();
        let mut last_err = String::new();
        for backend in order {
            let Some((name, url)) = pick_asset(&assets, &backend, hw.cuda) else {
                last_err = format!("no {backend} build in this release");
                continue;
            };
            let dir = data::runtime_dir().join(format!("{tag}-{backend}"));
            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::create_dir_all(&dir);
            let _ = out.send(RtEvent::Stage(format!("Downloading {name}"))).await;
            let zip_p = dir.join("pkg.zip");
            if let Err(e) = download_to(&client, &url, &zip_p, &mut out, 0.0, 0.8).await {
                last_err = e;
                continue;
            }
            if let Err(e) = verify(&zip_p, &assets, &name) {
                last_err = e;
                continue;
            }
            if backend == "cuda" {
                let want = name.split("cuda-").nth(1).and_then(|s| s.split('-').next()).unwrap_or("12.4").to_string();
                if let Some(a) = assets.iter().find(|a| {
                    a["name"]
                        .as_str()
                        .map(|n| {
                            n.to_lowercase().starts_with("cudart")
                                && n.contains("x64")
                                && n.contains(&format!("cuda-{want}"))
                        })
                        .unwrap_or(false)
                }) {
                    let _ = out.send(RtEvent::Stage("Downloading CUDA runtime libraries".into())).await;
                    let cz = dir.join("cudart.zip");
                    let got = download_to(
                        &client,
                        a["browser_download_url"].as_str().unwrap_or_default(),
                        &cz,
                        &mut out,
                        0.8,
                        0.92,
                    )
                    .await;
                    if got.is_ok() && verify(&cz, &assets, a["name"].as_str().unwrap_or_default()).is_ok() {
                        let (c2, d2) = (cz.clone(), dir.clone());
                        let _ = tokio::task::spawn_blocking(move || extract(&c2, &d2)).await;
                        let _ = std::fs::remove_file(&cz);
                    }
                }
            }
            let _ = out.send(RtEvent::Stage("Unpacking".into())).await;
            let (zp, d2) = (zip_p.clone(), dir.clone());
            match tokio::task::spawn_blocking(move || extract(&zp, &d2)).await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    last_err = e;
                    continue;
                }
                Err(e) => {
                    last_err = e.to_string();
                    continue;
                }
            }
            let _ = std::fs::remove_file(&zip_p);
            let Some(exe) = find_server(&dir) else {
                last_err = "llama-server.exe not found in package".into();
                continue;
            };
            let _ = out.send(RtEvent::Stage(format!("Verifying {} acceleration", backend.to_uppercase()))).await;
            let e2 = exe.clone();
            let devs = tokio::task::spawn_blocking(move || list_devices(&e2)).await.unwrap_or_default();
            let devices = device_lines(&devs);
            if backend != "cpu" && devices.is_empty() {
                last_err = format!("{} runtime installed but found no usable GPU device", backend);
                let _ = out.send(RtEvent::Stage(format!("{last_err} — trying the next option"))).await;
                let _ = std::fs::remove_dir_all(&dir);
                continue;
            }
            let info =
                RtInfo { tag: tag.clone(), backend: backend.clone(), exe: exe.to_string_lossy().into(), devices };
            let _ = std::fs::write(info_path(), serde_json::to_string(&info).unwrap());
            let _ = out.send(RtEvent::Progress(1.0)).await;
            let _ = out.send(RtEvent::Done(info)).await;
            return;
        }
        fail!(format!("could not install a working runtime ({last_err})"))
    })
}

// ---- server process -------------------------------------------------------
/// A new key each run, handed to every llama-server we start: without it any program, or a web
/// page, could use the model or read what it last processed.
pub fn api_key() -> &'static str {
    static KEY: std::sync::LazyLock<String> =
        std::sync::LazyLock::new(|| format!("{}{}", data::new_id(), data::new_id()));
    &KEY
}
static SERVER: Mutex<Option<tokio::process::Child>> = Mutex::new(None);

pub fn stop() {
    if let Some(mut c) = SERVER.lock().unwrap().take() {
        let _ = c.start_kill();
    }
}
pub fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").map(|l| l.local_addr().unwrap().port()).unwrap_or(18080)
}

pub async fn start(exe: String, model: String, cfg: ModelCfg) -> Result<u16, String> {
    stop();
    let port = free_port();
    let log = std::fs::File::create(data::home().join("server.log")).map_err(|e| e.to_string())?;
    let log2 = log.try_clone().map_err(|e| e.to_string())?;
    let mut cmd = tokio::process::Command::new(&exe);
    cmd.args(cfg.server_args(&model, port));
    if let Some(p) = crate::attach::mmproj_for(&model) {
        cmd.arg("--mmproj").arg(p);
    }
    cmd.env("LLAMA_API_KEY", api_key()).stdout(log).stderr(log2).kill_on_drop(true).creation_flags(0x08000000);
    if let Some(d) = Path::new(&exe).parent() {
        cmd.current_dir(d);
    }
    let child = cmd.spawn().map_err(|e| format!("could not launch llama-server: {e}"))?;
    *SERVER.lock().unwrap() = Some(child);
    let client = reqwest::Client::new();
    for _ in 0..900 {
        tokio::time::sleep(std::time::Duration::from_millis(400)).await;
        let dead = {
            let mut g = SERVER.lock().unwrap();
            match g.as_mut() {
                Some(c) => c.try_wait().ok().flatten().is_some(),
                None => true,
            }
        };
        if dead {
            let tail = std::fs::read_to_string(data::home().join("server.log")).unwrap_or_default();
            let tail: String =
                tail.lines().rev().take(6).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n");
            return Err(format!("model server exited while loading:\n{tail}"));
        }
        if let Ok(r) = client.get(format!("http://127.0.0.1:{port}/health")).send().await {
            if r.status().is_success() {
                return Ok(port);
            }
        }
    }
    stop();
    Err("model server took too long to load".into())
}

#[cfg(test)]
mod build_tests {
    #[test]
    fn a_later_build_number_is_newer() {
        assert!(super::newer_build("b13708", "b13563") && super::newer_build("b10000", "b9999"));
        assert!(!super::newer_build("b13563", "b13563") && !super::newer_build("v1.2.0", "b13563"));
    }
}
