//! One way to run a generation, used by the studio and the API alike: make sure the model and
//! its engine are whole, run, and when a failure is one that can be fixed, fix it and run again.
use super::py_env::{self, PyJob};
use super::sd_cpp::{self, ImageJob, ProgressEvent, VideoJob};
use crate::og::data;
use crate::og::store::{InstalledModel, Store};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Request {
    /// "image", "video", "audio" or "3d".
    pub kind: String,
    pub subtype: String,
    pub model: InstalledModel,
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
    pub output_path: PathBuf,
}

/// Jobs hold this for reading; updates take it for writing so nothing changes under a job.
static BUSY: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());

pub type Emit = Arc<dyn Fn(ProgressEvent) + Send + Sync>;

#[derive(Debug, PartialEq, Eq)]
enum Fix {
    Memory,
    Runtime,
    Files,
}

fn fix_for(error: &str) -> Option<Fix> {
    let e = error.to_lowercase();
    let has = |w: &[&str]| w.iter().any(|w| e.contains(w));
    if has(&["out of memory", "outofmemory", "cublas_status_alloc", "failed to allocate"]) {
        Some(Fix::Memory)
    } else if has(&["modulenotfounderror", "importerror", "dll load failed", "no module named", "failed to start sd-cli", "failed to start python"]) {
        Some(Fix::Runtime)
    } else if has(&["safetensorerror", "headertoolarge", "metadataincompletebuffer", "unpicklingerror", "failed finding central directory", "invalid magic", "unexpected end of file", "filenotfounderror"]) {
        Some(Fix::Files)
    } else {
        None
    }
}

/// Run `req` to a file, reporting progress along the way. The returned path is the result.
pub async fn generate(mut req: Request, cancel: Arc<AtomicBool>, emit: Emit) -> Result<PathBuf, String> {
    let _running = BUSY.read().await;
    let hw = tokio::task::spawn_blocking(crate::og::hardware::detect).await.unwrap_or_default();
    let nvidia = hw.gpus.iter().any(|g| g.vendor == "nvidia");

    let stage = |s: String| emit(ProgressEvent::Stage(s));
    req.model = crate::og::models::heal(req.model, cancel.clone(), |s, d, t, _| {
        emit(ProgressEvent::Setup("Model files", format!("{s} ({} of {})", data::fmt_bytes(d), data::fmt_bytes(t)), d as f32 / t.max(1) as f32))
    })
    .await?;

    // Hunyuan3D builds from a picture, so a text-only request gets one painted first
    if req.model.engine == "hunyuan3d" && req.source_image.is_empty() {
        let image = painter().ok_or("This 3D model builds from a picture. Add a source image, or install an image model to paint one from your words.")?;
        stage("Painting a reference picture…".into());
        let first = Request {
            kind: "image".into(),
            model: image,
            prompt: format!("{}, a single object, whole object in view, centered, plain white background, soft studio light", req.prompt),
            negative_prompt: String::new(),
            width: 1024,
            height: 1024,
            steps: 8,
            cfg: 1.0,
            output_path: data::gallery_dir("3d").join(format!("{}-reference.png", data::new_id())),
            ..req.clone()
        };
        let painted = Box::pin(one(first, &hw, nvidia, cancel.clone(), emit.clone())).await?;
        req.source_image = painted.to_string_lossy().to_string();
    }
    one(req, &hw, nvidia, cancel, emit).await
}

fn painter() -> Option<InstalledModel> {
    let store = Store::open().ok()?;
    let models = store.list_models(Some("image"));
    let chosen = store.load_settings().last_image_model;
    models.iter().find(|m| m.id == chosen).or_else(|| models.first()).cloned()
}

async fn one(mut req: Request, hw: &crate::og::hardware::Hardware, nvidia: bool, cancel: Arc<AtomicBool>, emit: Emit) -> Result<PathBuf, String> {
    let native = req.model.engine == "sd_cpp";
    let mut tried: Vec<Fix> = Vec::new();
    loop {
        if native {
            if sd_cpp::installed().is_none() {
                install_sd(hw, &cancel, &emit).await?;
            }
        } else {
            let e = emit.clone();
            py_env::ensure(&req.model.engine, nvidia, false, cancel.clone(), &mut move |s, p| e(ProgressEvent::Setup("Python runtime", s, p))).await?;
        }
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }

        let (r, c, e) = (req.clone(), cancel.clone(), emit.clone());
        let result = tokio::task::spawn_blocking(move || execute(r, c, e)).await.map_err(|e| e.to_string())?;
        let error = match result {
            Ok(p) => return Ok(p),
            Err(e) => e,
        };
        let Some(fix) = fix_for(&error).filter(|f| !tried.contains(f) && !cancel.load(Ordering::Relaxed)) else {
            return Err(error);
        };
        match fix {
            Fix::Memory if !req.offload_to_cpu => {
                emit(ProgressEvent::Stage("Out of video memory, retrying with less on the card…".into()));
                req.offload_to_cpu = true;
            }
            Fix::Memory => return Err(error),
            Fix::Runtime => {
                emit(ProgressEvent::Stage("The engine is damaged, repairing it…".into()));
                if native {
                    install_sd(hw, &cancel, &emit).await?;
                } else {
                    let e = emit.clone();
                    py_env::ensure(&req.model.engine, nvidia, true, cancel.clone(), &mut move |s, p| e(ProgressEvent::Setup("Python runtime", s, p))).await?;
                }
            }
            Fix::Files => {
                if !discard_damaged(&req.model).await {
                    return Err(error);
                }
                emit(ProgressEvent::Stage("A model file is damaged, fetching it again…".into()));
                let e = emit.clone();
                req.model = crate::og::models::heal(req.model, cancel.clone(), move |s, d, t, _| e(ProgressEvent::Setup("Model files", s, d as f32 / t.max(1) as f32))).await?;
            }
        }
        tried.push(fix);
    }
}

async fn install_sd(hw: &crate::og::hardware::Hardware, cancel: &Arc<AtomicBool>, emit: &Emit) -> Result<(), String> {
    let e = emit.clone();
    sd_cpp::install_latest(hw.clone(), cancel.clone(), move |s, p| e(ProgressEvent::Setup("Image and video engine", s, p))).await.map(|_| ())
}

/// Delete only files whose contents no longer match what the publisher lists.
async fn discard_damaged(model: &InstalledModel) -> bool {
    if model.repo_id == "local" || model.repo_id.is_empty() {
        return false;
    }
    crate::og::models::verify(model).await > 0
}

fn execute(req: Request, cancel: Arc<AtomicBool>, emit: Emit) -> Result<PathBuf, String> {
    let mut result: Result<PathBuf, String> = Err("Engine did not produce an output.".into());
    let mut on = |ev: ProgressEvent| match ev {
        ProgressEvent::Finished(p) => result = Ok(p),
        ProgressEvent::Error(e) => result = Err(e),
        ProgressEvent::Cancelled => result = Err("Cancelled".into()),
        other => emit(other),
    };
    let reserve = Store::open().map(|s| s.load_settings().vram_reserve_mb).unwrap_or(1536);
    if req.model.engine == "sd_cpp" {
        let Some(rt) = sd_cpp::installed() else { return Err("sd.cpp engine is not installed.".into()) };
        if req.kind == "video" {
            sd_cpp::run_video_job(
                &rt,
                VideoJob {
                    prompt: req.prompt,
                    negative_prompt: req.negative_prompt,
                    model: req.model,
                    source_image: req.source_image,
                    width: req.width,
                    height: req.height,
                    frames: req.frames,
                    fps: req.fps,
                    steps: req.steps,
                    cfg: req.cfg,
                    seed: req.seed,
                    output_path: req.output_path,
                    offload_to_cpu: req.offload_to_cpu,
                    vram_reserve_mb: reserve,
                },
                cancel,
                &mut on,
            );
        } else {
            sd_cpp::run_image_job(
                &rt,
                ImageJob {
                    prompt: req.prompt,
                    negative_prompt: req.negative_prompt,
                    model: req.model,
                    width: req.width,
                    height: req.height,
                    steps: req.steps,
                    cfg: req.cfg,
                    seed: req.seed,
                    output_path: req.output_path,
                    offload_to_cpu: req.offload_to_cpu,
                    vram_reserve_mb: reserve,
                },
                cancel,
                &mut on,
            );
        }
    } else {
        py_env::run_job(
            PyJob {
                engine: req.model.engine,
                code_dir: String::new(),
                kind: req.kind,
                subtype: req.subtype,
                repo_id: req.model.repo_id,
                model_path: req.model.file_path,
                prompt: req.prompt,
                negative_prompt: req.negative_prompt,
                source_image: req.source_image,
                width: req.width,
                height: req.height,
                frames: req.frames,
                fps: req.fps,
                steps: req.steps,
                cfg: req.cfg,
                seed: req.seed,
                duration_secs: req.duration_secs,
                offload_to_cpu: req.offload_to_cpu,
                output_path: req.output_path.to_string_lossy().to_string(),
            },
            cancel,
            &mut on,
        );
    }
    result
}

/// Once a week, while nothing is generating, bring engines and models up to date.
pub async fn auto_update() {
    let stamp = data::runtime_dir().join("updated.txt");
    let last: i64 = std::fs::read_to_string(&stamp).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    if data::now() - last < 7 * 24 * 3600 {
        return;
    }
    let _quiet = BUSY.write().await;
    let cancel = Arc::new(AtomicBool::new(false));
    let hw = tokio::task::spawn_blocking(crate::og::hardware::detect).await.unwrap_or_default();
    let engine = sd_cpp::update(hw, cancel.clone()).await;
    let libraries = py_env::update(cancel.clone()).await;
    crate::og::models::update_all(cancel).await;
    // an offline machine tries again next start
    if engine.is_ok() && libraries.is_ok() {
        let _ = std::fs::write(stamp, data::now().to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failures_map_to_the_repair_that_fits() {
        assert_eq!(fix_for("OutOfMemoryError: CUDA out of memory"), Some(Fix::Memory));
        assert_eq!(fix_for("ModuleNotFoundError: No module named 'einops'"), Some(Fix::Runtime));
        assert_eq!(fix_for("SafetensorError: Error while deserializing header: HeaderTooLarge"), Some(Fix::Files));
        assert_eq!(fix_for("ValueError: prompt too long"), None);
    }
}
