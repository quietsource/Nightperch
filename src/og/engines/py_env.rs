//! Isolated managed Python runtime (via `uv`) inside `<home>/runtimes/py-env/`.
//! Installs CUDA-enabled PyTorch when an NVIDIA GPU is present so diffusers/audio/video/3D
//! run on GPU, and captures full stderr diagnostics if anything fails.
use crate::og::data;
use crate::og::engines::sd_cpp::ProgressEvent;
use crate::og::hardware::Hardware;
use serde::Serialize;
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const WORKER_PY: &str = include_str!("../../../assets/worker.py");

#[derive(Clone, Debug, Serialize)]
pub struct PyJob {
    /// "diffusers", "transformers" or "hunyuan3d".
    pub engine: String,
    /// Where extra model code lives, for engines that need it.
    pub code_dir: String,
    pub kind: String,
    pub subtype: String,
    pub repo_id: String,
    pub model_path: String,
    pub prompt: String,
    pub negative_prompt: String,
    pub source_image: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub steps: u32,
    pub cfg: f32,
    pub seed: i64,
    pub duration_secs: f32,
    pub offload_to_cpu: bool,
    pub output_path: String,
}

fn uv_exe() -> PathBuf {
    let name = if cfg!(windows) { "uv.exe" } else { "uv" };
    data::uv_dir().join(name)
}

fn venv_python() -> PathBuf {
    let base = data::py_runtime_dir().join("venv");
    if cfg!(windows) {
        base.join("Scripts").join("python.exe")
    } else {
        base.join("bin").join("python")
    }
}

fn worker_path() -> PathBuf {
    data::py_runtime_dir().join("worker.py")
}

fn stamp_path() -> PathBuf {
    data::py_runtime_dir().join("installed_v2.ok")
}

pub fn is_installed() -> bool {
    venv_python().is_file() && stamp_path().is_file()
}

fn hidden_cmd(mut c: Command) -> Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x08000000);
    }
    c
}

async fn ensure_uv(cancel: Arc<AtomicBool>, on_status: &mut (dyn FnMut(String, f32) + Send)) -> Result<PathBuf, String> {
    let target = uv_exe();
    if target.is_file() {
        return Ok(target);
    }
    on_status("Downloading uv package manager…".into(), 0.05);
    let url = if cfg!(all(windows, target_arch = "x86_64")) {
        "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz"
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-apple-darwin.tar.gz"
    } else {
        return Err("No prebuilt uv binary for this platform.".into());
    };
    let archive = data::uv_dir().join("uv-download.zip");
    crate::og::fetch::download_file(url, &archive, None, cancel, |done, total, _| {
        if total > 0 {
            on_status(
                format!("Downloading uv — {} / {}", data::fmt_bytes(done), data::fmt_bytes(total)),
                0.05 + 0.15 * (done as f32 / total as f32),
            );
        }
    })
    .await?;

    on_status("Extracting uv…".into(), 0.22);
    let uv_dir = data::uv_dir();
    let archive_c = archive.clone();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let f = std::fs::File::open(&archive_c).map_err(|e| e.to_string())?;
        let mut zip = zip::ZipArchive::new(f).map_err(|e| e.to_string())?;
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
            let Some(name) = entry.enclosed_name().map(|p| p.to_owned()) else { continue };
            if name.file_name().is_some_and(|n| n == "uv.exe" || n == "uv") {
                let mut out = std::fs::File::create(uv_dir.join(if cfg!(windows) { "uv.exe" } else { "uv" }))
                    .map_err(|e| e.to_string())?;
                std::io::copy(&mut entry, &mut out).map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())??;
    let _ = std::fs::remove_file(&archive);
    if !target.is_file() {
        return Err("Could not extract uv executable.".into());
    }
    Ok(target)
}

const TORCH_INDEX: &str = "https://download.pytorch.org/whl/cu128";
const BASE: &[&str] = &[
    "diffusers", "transformers", "accelerate", "safetensors", "pillow", "numpy", "scipy", "soundfile", "trimesh",
    "imageio", "imageio-ffmpeg", "sentencepiece", "protobuf", "torchsde", "ftfy", "peft",
];
const HUNYUAN: &[&str] = &[
    "einops", "omegaconf", "pyyaml", "scikit-image", "opencv-python-headless", "tqdm", "rembg", "onnxruntime",
    "pymeshlab", "timm", "torchdiffeq",
];
/// Tencent's shape code, pinned to a revision this app was tested with.
const HUNYUAN_REV: &str = "cb8965df64dd1b462fd77cbe86d7728e6b2e23ef";

fn feature_stamp(name: &str) -> PathBuf {
    data::py_runtime_dir().join(format!("feature-{name}-v3.ok"))
}

/// What must import for a feature to count as healthy.
fn probe(engine: &str) -> &'static str {
    match engine {
        "hunyuan3d" => "import torch, torchvision, diffusers, einops, omegaconf, skimage, cv2, rembg, pymeshlab, timm",
        _ => "import torch, torchvision, diffusers, transformers, accelerate, soundfile, trimesh",
    }
}

fn tail(bytes: &[u8]) -> String {
    let s = String::from_utf8_lossy(bytes);
    let n = s.chars().count();
    s.chars().skip(n.saturating_sub(400)).collect()
}

async fn run(exe: PathBuf, args: Vec<String>) -> Result<(), String> {
    let cache = data::py_runtime_dir().join("cache");
    tokio::task::spawn_blocking(move || {
        let out = hidden_cmd(Command::new(&exe))
            .args(&args)
            .env("UV_CACHE_DIR", cache)
            .output()
            .map_err(|e| format!("Could not start {}: {e}", exe.display()))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(tail(&out.stderr))
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

async fn pip(uv: &Path, extra: &[&str], packages: &[&str]) -> Result<(), String> {
    let mut args: Vec<String> = ["pip", "install", "--no-config", "--python"].iter().map(|s| s.to_string()).collect();
    args.push(venv_python().to_string_lossy().to_string());
    args.extend(extra.iter().chain(packages).map(|s| s.to_string()));
    run(uv.to_path_buf(), args).await.map_err(|e| format!("Package install failed: {e}"))
}

pub async fn healthy(engine: &str) -> bool {
    venv_python().is_file() && run(venv_python(), vec!["-c".into(), probe(engine).into()]).await.is_ok()
}

async fn create_venv(uv: &Path) -> Result<(), String> {
    let venv = data::py_runtime_dir().join("venv");
    let mut args: Vec<String> = ["venv", "--no-config", "--clear", "--python", "3.12"].iter().map(|s| s.to_string()).collect();
    args.push(venv.to_string_lossy().to_string());
    run(uv.to_path_buf(), args).await.map_err(|e| format!("uv venv failed: {e}"))?;
    let _ = std::fs::remove_file(stamp_path());
    for f in ["base", "hunyuan3d"] {
        let _ = std::fs::remove_file(feature_stamp(f));
    }
    Ok(())
}

async fn install_torch(uv: &Path, nvidia: bool) -> Result<(), String> {
    let index: &[&str] = if nvidia && cfg!(any(windows, target_os = "linux")) {
        &["--index-url", TORCH_INDEX, "--reinstall-package", "torch", "--reinstall-package", "torchvision"]
    } else {
        &[]
    };
    pip(uv, index, &["torch", "torchvision"]).await
}

async fn fetch_hunyuan_code(cancel: Arc<AtomicBool>) -> Result<(), String> {
    let dest = hunyuan_code_dir();
    if dest.join("hy3dshape").join("pipelines.py").is_file() {
        return Ok(());
    }
    let archive = data::py_runtime_dir().join("hunyuan.zip");
    let url = format!("https://codeload.github.com/Tencent-Hunyuan/Hunyuan3D-2.1/zip/{HUNYUAN_REV}");
    // GitHub builds these on demand without a length, which the ranged downloader needs
    let client = reqwest::Client::builder().user_agent("OpenGeneration/0.1").build().map_err(|e| e.to_string())?;
    let mut resp = client.get(url).send().await.and_then(|r| r.error_for_status()).map_err(|e| e.to_string())?;
    let mut file = std::fs::File::create(&archive).map_err(|e| e.to_string())?;
    while let Some(chunk) = resp.chunk().await.map_err(|e| e.to_string())? {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        std::io::Write::write_all(&mut file, &chunk).map_err(|e| e.to_string())?;
    }
    drop(file);
    let staging = dest.with_extension("new");
    let (a, d) = (archive.clone(), staging.clone());
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let f = std::fs::File::open(&a).map_err(|e| e.to_string())?;
        let mut zip = zip::ZipArchive::new(f).map_err(|e| e.to_string())?;
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
            let Some(name) = entry.enclosed_name() else { continue };
            // drop the archive's top folder and keep only the shape package and its licence
            let rel: PathBuf = name.components().skip(1).collect();
            let keep = rel.strip_prefix("hy3dshape").ok().filter(|p| p.starts_with("hy3dshape")).map(Path::to_path_buf);
            let keep = keep.or_else(|| (rel == Path::new("LICENSE")).then(|| rel.clone()));
            let Some(keep) = keep.filter(|_| !entry.is_dir()) else { continue };
            let out = d.join(keep);
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            let mut w = std::fs::File::create(out).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut w).map_err(|e| e.to_string())?;
        }
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())??;
    let _ = std::fs::remove_file(&archive);
    let _ = std::fs::remove_dir_all(&dest);
    std::fs::rename(&staging, &dest).map_err(|e| e.to_string())
}

pub fn hunyuan_code_dir() -> PathBuf {
    data::py_runtime_dir().join("code").join(format!("hunyuan3d-{}", &HUNYUAN_REV[..8]))
}

/// Make the runtime able to run `engine`, installing or repairing only what is wrong.
/// `force` skips the stamps and checks that everything really imports.
pub async fn ensure(
    engine: &str,
    nvidia: bool,
    force: bool,
    cancel: Arc<AtomicBool>,
    on: &mut (dyn FnMut(String, f32) + Send),
) -> Result<(), String> {
    let hunyuan = engine == "hunyuan3d";
    let ready = feature_stamp("base").is_file() && (!hunyuan || feature_stamp("hunyuan3d").is_file());
    if ready && !force && venv_python().is_file() {
        return if hunyuan { fetch_hunyuan_code(cancel).await } else { Ok(()) };
    }
    if force && healthy(engine).await {
        return if hunyuan { fetch_hunyuan_code(cancel).await } else { Ok(()) };
    }
    let uv = ensure_uv(cancel.clone(), &mut |s, p| on(s, p)).await?;
    let stop = || if cancel.load(Ordering::Relaxed) { Err("Cancelled".to_string()) } else { Ok(()) };

    // a venv whose interpreter no longer starts can only be rebuilt
    if !venv_python().is_file() || run(venv_python(), vec!["-c".into(), "pass".into()]).await.is_err() {
        on("Creating isolated Python environment…".into(), 0.25);
        create_venv(&uv).await?;
    }
    stop()?;
    let torch_ok = run(venv_python(), vec!["-c".into(), "import torch, torchvision".into()]).await.is_ok();
    if !torch_ok {
        on("Installing PyTorch (several GB the first time)…".into(), 0.40);
        let size = if nvidia { 6 << 30 } else { 1 << 30 };
        watched(install_torch(&uv, nvidia), on, "Installing PyTorch", (0.40, 0.72), size).await?;
    }
    stop()?;
    on("Installing model libraries…".into(), 0.72);
    let reinstall: &[&str] = if force { &["--reinstall"] } else { &[] };
    // a forced repair must not swap CUDA torch for the PyPI build
    watched(pip(&uv, &[], BASE), on, "Installing model libraries", (0.72, 0.85), 1 << 30).await?;
    if hunyuan {
        on("Installing 3D libraries…".into(), 0.85);
        pip(&uv, &[], HUNYUAN).await?;
    }
    if !healthy(engine).await {
        on("Repairing packages…".into(), 0.90);
        let mut all: Vec<&str> = BASE.to_vec();
        if hunyuan {
            all.extend_from_slice(HUNYUAN);
        }
        pip(&uv, reinstall, &all).await?;
        install_torch(&uv, nvidia).await?;
        if !healthy(engine).await {
            create_venv(&uv).await?;
            install_torch(&uv, nvidia).await?;
            pip(&uv, &[], &all).await?;
            if !healthy(engine).await {
                return Err("The Python runtime still fails to load after being rebuilt.".into());
            }
        }
    }
    if hunyuan {
        on("Fetching Tencent's 3D code…".into(), 0.95);
        fetch_hunyuan_code(cancel.clone()).await?;
        let _ = std::fs::write(feature_stamp("hunyuan3d"), "ok");
    }
    let _ = std::fs::write(feature_stamp("base"), "ok");
    std::fs::write(worker_path(), WORKER_PY).map_err(|e| e.to_string())?;
    std::fs::write(stamp_path(), if nvidia { "cuda" } else { "cpu" }).map_err(|e| e.to_string())?;
    on("Python runtime ready".into(), 1.0);
    Ok(())
}

/// uv reports no byte counts through a pipe, so while it works the runtimes folder is measured:
/// the text says what has really arrived, and the bar moves towards the size usually needed.
async fn watched<T>(
    work: impl std::future::Future<Output = T>,
    on: &mut (dyn FnMut(String, f32) + Send),
    what: &str,
    (from, to): (f32, f32),
    usual: u64,
) -> T {
    async fn measure() -> u64 {
        tokio::task::spawn_blocking(|| data::dir_size(&data::runtime_dir())).await.unwrap_or(0)
    }
    let before = measure().await;
    tokio::pin!(work);
    let mut every = tokio::time::interval(std::time::Duration::from_secs(2));
    loop {
        tokio::select! {
            done = &mut work => return done,
            _ = every.tick() => {
                let grown = measure().await.saturating_sub(before);
                let share = (grown as f32 / usual as f32).min(0.97);
                on(format!("{what}, {} so far…", data::fmt_bytes(grown)), from + (to - from) * share);
            }
        }
    }
}

pub async fn install(hw: Hardware, cancel: Arc<AtomicBool>, mut on_status: impl FnMut(String, f32) + Send) -> Result<(), String> {
    let nvidia = hw.gpus.iter().any(|g| g.vendor == "nvidia");
    ensure("diffusers", nvidia, true, cancel, &mut on_status).await
}

/// Upgrade the model libraries, and put the previous versions back if the new ones don't load.
pub async fn update(cancel: Arc<AtomicBool>) -> Result<(), String> {
    if !is_installed() {
        return Ok(());
    }
    let uv = ensure_uv(cancel, &mut |_, _| {}).await?;
    let py = venv_python();
    let snapshot = data::py_runtime_dir().join("before-update.txt");
    let (uv_c, py_c) = (uv.clone(), py.clone());
    let frozen = tokio::task::spawn_blocking(move || {
        hidden_cmd(Command::new(uv_c)).args(["pip", "freeze", "--no-config", "--python"]).arg(py_c).output()
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    if !frozen.status.success() {
        return Err(tail(&frozen.stderr));
    }
    std::fs::write(&snapshot, &frozen.stdout).map_err(|e| e.to_string())?;

    let hunyuan = feature_stamp("hunyuan3d").is_file();
    let upgrade = ["--upgrade-package", "diffusers", "--upgrade-package", "transformers", "--upgrade-package", "accelerate",
        "--upgrade-package", "huggingface-hub", "--upgrade-package", "safetensors", "--upgrade-package", "peft"];
    let result = pip(&uv, &upgrade, BASE).await;
    let ok = result.is_ok() && healthy("diffusers").await && (!hunyuan || healthy("hunyuan3d").await);
    if !ok {
        // the snapshot lists torch as a CUDA build, which only its own index serves
        let file = snapshot.to_string_lossy().to_string();
        pip(&uv, &["--extra-index-url", TORCH_INDEX, "--index-strategy", "unsafe-best-match", "-r"], &[&file]).await?;
    }
    result
}

pub fn run_job(mut job: PyJob, cancel: Arc<AtomicBool>, mut emit: impl FnMut(ProgressEvent)) {
    job.code_dir = hunyuan_code_dir().to_string_lossy().to_string();
    if !is_installed() {
        emit(ProgressEvent::Error("Managed Python runtime is not installed yet. Click 'Install Python runtime' in Settings.".into()));
        return;
    }
    let _ = std::fs::write(worker_path(), WORKER_PY);
    let req_path = data::py_runtime_dir().join(format!("job-{}.json", data::new_id()));
    let json = match serde_json::to_string(&job) {
        Ok(j) => j,
        Err(e) => {
            emit(ProgressEvent::Error(e.to_string()));
            return;
        }
    };
    if let Err(e) = std::fs::write(&req_path, json) {
        emit(ProgressEvent::Error(e.to_string()));
        return;
    }

    let mut cmd = hidden_cmd(Command::new(venv_python()));
    cmd.arg(worker_path()).arg(&req_path);
    if let Some(tok) = crate::og::hftoken::get() {
        cmd.env("HF_TOKEN", tok);
    }
    // caches and helper models stay inside the managed folder
    let root = data::py_runtime_dir();
    cmd.env("HF_HOME", root.join("hf-cache"))
        .env("U2NET_HOME", root.join("u2net"))
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("PYTHONUTF8", "1");
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    emit(ProgressEvent::Stage("Starting Python worker…".into()));
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_file(&req_path);
            emit(ProgressEvent::Error(format!("Failed to start Python worker: {e}")));
            return;
        }
    };

    let last_stderr = Arc::new(Mutex::new(String::new()));
    if let Some(stderr) = child.stderr.take() {
        let err_buf = last_stderr.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().flatten() {
                let t = line.trim();
                if !t.is_empty() {
                    *err_buf.lock().unwrap() = t.to_string();
                }
            }
        });
    }

    let mut finished = false;
    if let Some(stdout) = child.stdout.take() {
        for line in BufReader::new(stdout).lines().flatten() {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_file(&req_path);
                emit(ProgressEvent::Cancelled);
                return;
            }
            if let Ok(v) = serde_json::from_str::<Value>(&line) {
                if let Some(stage) = v["stage"].as_str() {
                    emit(ProgressEvent::Stage(stage.to_string()));
                } else if let (Some(cur), Some(tot)) = (v["step"].as_u64(), v["total"].as_u64()) {
                    if tot > 0 {
                        emit(ProgressEvent::Step {
                            current: cur as u32,
                            total: tot as u32,
                        });
                    }
                } else if let Some(done) = v["done"].as_str() {
                    finished = true;
                    emit(ProgressEvent::Finished(Path::new(done).to_path_buf()));
                } else if let Some(err) = v["error"].as_str() {
                    let _ = child.wait();
                    let _ = std::fs::remove_file(&req_path);
                    emit(ProgressEvent::Error(err.to_string()));
                    return;
                }
            }
        }
    }

    let status = child.wait();
    let _ = std::fs::remove_file(&req_path);
    if !finished {
        if cancel.load(Ordering::Relaxed) {
            emit(ProgressEvent::Cancelled);
        } else {
            let tail = last_stderr.lock().unwrap().clone();
            let msg = if !tail.is_empty() {
                tail
            } else {
                match status {
                    Ok(s) => format!("Python worker exited ({s})"),
                    Err(e) => e.to_string(),
                }
            };
            emit(ProgressEvent::Error(msg));
        }
    }
}
