//! Native `stable-diffusion.cpp` engine manager (images & video).
//! Automatically downloads the best matching release binary + Windows CUDA runtime DLLs
//! into `runtimes/sd-cpp/`, auto-detects split DiT model families (Z-Image, FLUX, Wan, etc.),
//! fetches missing shared VAE/encoder companions automatically, and streams real errors & progress.
use crate::og::data;
use crate::og::hardware::Hardware;
use crate::og::store::InstalledModel;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const REPO_API: &str = "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuntimeInfo {
    pub tag: String,
    pub backend: String,
    pub exe: String,
}

#[derive(Clone, Debug)]
pub struct ImageJob {
    pub prompt: String,
    pub negative_prompt: String,
    pub model: InstalledModel,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    pub seed: i64,
    pub output_path: PathBuf,
    pub offload_to_cpu: bool,
    pub vram_reserve_mb: u64,
}

#[derive(Clone, Debug)]
pub struct VideoJob {
    pub prompt: String,
    pub negative_prompt: String,
    pub model: InstalledModel,
    pub source_image: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub steps: u32,
    pub cfg: f32,
    pub seed: i64,
    pub output_path: PathBuf,
    pub offload_to_cpu: bool,
    pub vram_reserve_mb: u64,
}

#[derive(Clone, Debug)]
pub enum ProgressEvent {
    Stage(String),
    /// something this PC is missing is being fetched: what, what is happening, and how far
    Setup(&'static str, String, f32),
    Step { current: u32, total: u32 },
    Finished(PathBuf),
    Error(String),
    Cancelled,
}

fn info_path() -> PathBuf {
    data::sd_runtime_dir().join("current.json")
}

pub fn installed() -> Option<RuntimeInfo> {
    let text = std::fs::read_to_string(info_path()).ok()?;
    let info: RuntimeInfo = serde_json::from_str(&text).ok()?;
    let exe_path = Path::new(&info.exe);
    if !exe_path.is_file() {
        return None;
    }
    #[cfg(windows)]
    if info.backend == "cuda" {
        let dir = exe_path.parent()?;
        let has_cudart = std::fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().to_lowercase().starts_with("cudart64_"));
        if !has_cudart {
            return None;
        }
    }
    Some(info)
}

fn choose_asset<'a>(assets: &'a [Value], hw: &Hardware) -> Option<(&'a Value, &'static str)> {
    let has_nvidia = hw.gpus.iter().any(|g| g.vendor == "nvidia");
    let has_gpu = !hw.gpus.is_empty();

    #[cfg(windows)]
    let candidates: Vec<(&str, &str)> = if has_nvidia {
        vec![("win-cuda12", "cuda"), ("win-cuda", "cuda"), ("win-vulkan", "vulkan"), ("win-cpu", "cpu")]
    } else if has_gpu {
        vec![("win-vulkan", "vulkan"), ("win-cpu", "cpu")]
    } else {
        vec![("win-cpu", "cpu")]
    };
    #[cfg(target_os = "linux")]
    let candidates: Vec<(&str, &str)> = if has_nvidia {
        vec![("ubuntu-24.04-x86_64-cuda12", "cuda"), ("cuda", "cuda"), ("vulkan", "vulkan"), ("linux", "cpu")]
    } else {
        vec![("vulkan", "vulkan"), ("linux", "cpu")]
    };
    #[cfg(target_os = "macos")]
    let candidates: Vec<(&str, &str)> = vec![("macos", "metal"), ("mac", "metal")];

    for (needle, backend) in candidates {
        if let Some(a) = assets.iter().find(|a| {
            let name = a["name"].as_str().unwrap_or("").to_lowercase();
            !name.contains("cudart") && name.contains(needle) && (name.ends_with(".zip") || name.ends_with(".tar.gz"))
        }) {
            return Some((a, backend));
        }
    }
    None
}

fn find_exe(dir: &Path) -> Option<PathBuf> {
    let names: &[&str] = if cfg!(windows) { &["sd-cli.exe", "sd.exe"] } else { &["sd-cli", "sd"] };
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if let Some(fname) = p.file_name().and_then(|n| n.to_str()) {
                if names.iter().any(|n| n.eq_ignore_ascii_case(fname)) {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn extract_zip(archive: &Path, dest: &Path) -> Result<(), String> {
    let f = std::fs::File::open(archive).map_err(|e| e.to_string())?;
    let mut zip = zip::ZipArchive::new(f).map_err(|e| e.to_string())?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let Some(out_name) = entry.enclosed_name().map(|p| p.to_owned()) else { continue };
        let out_path = dest.join(out_name);
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path).map_err(|e| e.to_string())?;
        } else {
            if let Some(p) = out_path.parent() {
                std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            let mut out_f = std::fs::File::create(&out_path).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut out_f).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub async fn install_latest(
    hw: Hardware,
    cancel: Arc<AtomicBool>,
    mut on_status: impl FnMut(String, f32),
) -> Result<RuntimeInfo, String> {
    on_status("Checking stable-diffusion.cpp releases…".into(), 0.02);
    let client = reqwest::Client::builder()
        .user_agent("OpenGeneration/0.1")
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())?;
    let resp = client
        .get(REPO_API)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| format!("Could not reach GitHub: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("GitHub returned HTTP {}", resp.status()));
    }
    let release: Value = resp.json().await.map_err(|e| e.to_string())?;
    let tag = release["tag_name"].as_str().unwrap_or("latest").to_string();
    let assets = release["assets"].as_array().ok_or("Release has no downloadable assets")?;
    let (asset, backend) =
        choose_asset(assets, &hw).ok_or("No compatible stable-diffusion.cpp binary found for this OS/GPU.")?;
    let url = asset["browser_download_url"].as_str().ok_or("Asset missing URL")?.to_string();
    let name = asset["name"].as_str().unwrap_or("sd-cpp.zip").to_string();
    let expected_sha = asset["digest"].as_str().and_then(|d| d.strip_prefix("sha256:")).map(|s| s.to_lowercase());
    let expected_size = asset["size"].as_u64().unwrap_or(0);

    let root = data::sd_runtime_dir();
    // unpack beside the current engine, which stays in use until the new one has started once
    let bin_dir = root.join(format!("bin-{}", tag.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_")));
    let previous = installed();
    if previous.as_ref().is_some_and(|p| Path::new(&p.exe).starts_with(&bin_dir)) && starts(Path::new(&previous.as_ref().unwrap().exe)) {
        return Ok(previous.unwrap());
    }
    let need_cudart = cfg!(windows) && backend == "cuda";
    let (dl_start, dl_span) = if need_cudart { (0.04, 0.42) } else { (0.05, 0.80) };

    let archive = root.join(&name);
    on_status(format!("Downloading {name} ({backend})…"), dl_start);
    crate::og::fetch::download_file(&url, &archive, None, cancel.clone(), |done, total, _speed| {
        if total > 0 {
            on_status(
                format!("Downloading {name} — {} / {}", data::fmt_bytes(done), data::fmt_bytes(total)),
                dl_start + dl_span * (done as f32 / total as f32),
            );
        }
    })
    .await?;

    if let Some(sha) = expected_sha {
        if expected_size > 0 && !crate::og::update::verify_sha256(&archive, expected_size, &sha) {
            let _ = std::fs::remove_file(&archive);
            return Err("Downloaded engine archive failed SHA-256 verification.".into());
        }
    }

    on_status("Extracting engine…".into(), dl_start + dl_span + 0.02);
    let _ = std::fs::remove_dir_all(&bin_dir);
    std::fs::create_dir_all(&bin_dir).map_err(|e| e.to_string())?;
    let archive_clone = archive.clone();
    let bin_clone = bin_dir.clone();
    tokio::task::spawn_blocking(move || extract_zip(&archive_clone, &bin_clone))
        .await
        .map_err(|e| e.to_string())??;
    let _ = std::fs::remove_file(&archive);

    if need_cudart {
        let cudart_asset = assets
            .iter()
            .find(|a| {
                let n = a["name"].as_str().unwrap_or("").to_lowercase();
                n.contains("cudart") && n.contains("win") && n.ends_with(".zip")
            })
            .ok_or("Release is missing the Windows CUDA runtime DLL archive.")?;
        let c_url = cudart_asset["browser_download_url"].as_str().ok_or("CUDA runtime asset missing URL")?.to_string();
        let c_name = cudart_asset["name"].as_str().unwrap_or("cudart.zip").to_string();
        let c_sha = cudart_asset["digest"].as_str().and_then(|d| d.strip_prefix("sha256:")).map(|s| s.to_lowercase());
        let c_size = cudart_asset["size"].as_u64().unwrap_or(0);
        let c_archive = root.join(&c_name);

        on_status(format!("Downloading {c_name}…"), 0.50);
        crate::og::fetch::download_file(&c_url, &c_archive, None, cancel, |done, total, _speed| {
            if total > 0 {
                on_status(
                    format!("Downloading CUDA runtime — {} / {}", data::fmt_bytes(done), data::fmt_bytes(total)),
                    0.50 + 0.40 * (done as f32 / total as f32),
                );
            }
        })
        .await?;

        if let Some(sha) = c_sha {
            if c_size > 0 && !crate::og::update::verify_sha256(&c_archive, c_size, &sha) {
                let _ = std::fs::remove_file(&c_archive);
                return Err("Downloaded CUDA runtime archive failed SHA-256 verification.".into());
            }
        }

        on_status("Extracting CUDA runtime DLLs…".into(), 0.92);
        let c_clone = c_archive.clone();
        let b_clone = bin_dir.clone();
        tokio::task::spawn_blocking(move || extract_zip(&c_clone, &b_clone))
            .await
            .map_err(|e| e.to_string())??;
        let _ = std::fs::remove_file(&c_archive);
    }

    let exe = find_exe(&bin_dir).ok_or("Extracted archive did not contain sd-cli or sd executable.")?;
    if !starts(&exe) {
        let _ = std::fs::remove_dir_all(&bin_dir);
        return Err(format!("stable-diffusion.cpp {tag} does not start on this PC; keeping the current engine."));
    }
    let info = RuntimeInfo { tag, backend: backend.to_string(), exe: exe.to_string_lossy().to_string() };
    std::fs::write(info_path(), serde_json::to_string_pretty(&info).unwrap()).map_err(|e| e.to_string())?;
    for old in std::fs::read_dir(&root).into_iter().flatten().flatten() {
        let p = old.path();
        if p.is_dir() && p != bin_dir {
            let _ = std::fs::remove_dir_all(p);
        }
    }
    on_status("Ready".into(), 1.0);
    Ok(info)
}

fn starts(exe: &Path) -> bool {
    let mut cmd = Command::new(exe);
    if let Some(dir) = exe.parent() {
        cmd.current_dir(dir);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    cmd.arg("--help").output().is_ok_and(|o| o.status.success())
}

/// Move to the newest release, if the engine is installed and behind.
pub async fn update(hw: Hardware, cancel: Arc<AtomicBool>) -> Result<(), String> {
    match installed() {
        Some(_) => install_latest(hw, cancel, |_, _| {}).await.map(|_| ()),
        None => Ok(()),
    }
}

pub fn shared_dir() -> PathBuf {
    let p = data::models_dir().join("shared");
    let _ = std::fs::create_dir_all(&p);
    p
}

macro_rules! hf {
    ($path:literal) => {
        concat!("https://huggingface.co/", $path)
    };
}

type Companion = (&'static str, &'static str, &'static str);

const AE: Companion = ("vae", "ae.safetensors", hf!("Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors"));
const UMT5: Companion = ("t5xxl", "umt5-xxl-encoder-Q5_K_M.gguf", hf!("city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q5_K_M.gguf"));
const WAN21_VAE: Companion = ("vae", "wan_2.1_vae.safetensors", hf!("Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors"));
const WAN22_VAE: Companion = ("vae", "wan2.2_vae.safetensors", hf!("Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan2.2_vae.safetensors"));
const GEMMA3: Companion = ("llm", "gemma-3-12b-it-Q4_K_M.gguf", hf!("unsloth/gemma-3-12b-it-GGUF/resolve/main/gemma-3-12b-it-Q4_K_M.gguf"));

macro_rules! ltx {
    ($slot:literal, $dir:literal, $file:literal) => {
        ($slot, $file, concat!("https://huggingface.co/unsloth/LTX-2.3-GGUF/resolve/main/", $dir, "/", $file))
    };
}

macro_rules! file {
    ($slot:literal, $name:literal, $path:literal) => {
        ($slot, $name, concat!("https://huggingface.co/", $path))
    };
}

const T5: Companion = file!("t5xxl", "t5-v1_1-xxl-encoder-Q4_K_M.gguf", "city96/t5-v1_1-xxl-encoder-gguf/resolve/main/t5-v1_1-xxl-encoder-Q4_K_M.gguf");
const CLIP_L: Companion = file!("clip_l", "clip_l.safetensors", "comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors");
const FLUX2_VAE: Companion = file!("vae", "flux2-vae.safetensors", "Comfy-Org/flux2-dev/resolve/main/split_files/vae/flux2-vae.safetensors");
const QWEN_VAE: Companion = file!("vae", "qwen_image_vae.safetensors", "Comfy-Org/Qwen-Image_ComfyUI/resolve/main/split_files/vae/qwen_image_vae.safetensors");
const QWEN25_VL: Companion = file!("llm", "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf", "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf");
const QWEN25_VISION: Companion = file!("llm_vision", "Qwen2.5-VL-7B-Instruct.mmproj-Q8_0.gguf", "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct.mmproj-Q8_0.gguf");
const QWEN3_4B: Companion = file!("llm", "Qwen3-4B-Q4_K_M.gguf", "unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf");

/// Companion files required for known split model families: `(slot, local filename, url)`.
pub fn companions_for_name(name: &str, repo_id: &str) -> Vec<Companion> {
    let low = format!("{name} {repo_id}").to_lowercase().replace('_', "-");
    let has = |words: &[&str]| words.iter().any(|w| low.contains(w));
    let edit = low.contains("edit");
    let mut out = if has(&["ltx-2.3", "ltx2.3"]) {
        let mut v = if low.contains("distilled") {
            vec![
                ltx!("vae", "vae", "ltx-2.3-22b-distilled_video_vae.safetensors"),
                ltx!("audio_vae", "vae", "ltx-2.3-22b-distilled_audio_vae.safetensors"),
                ltx!("connectors", "text_encoders", "ltx-2.3-22b-distilled_embeddings_connectors.safetensors"),
            ]
        } else {
            vec![
                ltx!("vae", "vae", "ltx-2.3-22b-dev_video_vae.safetensors"),
                ltx!("audio_vae", "vae", "ltx-2.3-22b-dev_audio_vae.safetensors"),
                ltx!("connectors", "text_encoders", "ltx-2.3-22b-dev_embeddings_connectors.safetensors"),
            ]
        };
        v.push(GEMMA3);
        v
    } else if has(&["qwen-image-2.1", "qwen-image-2-1"]) {
        vec![
            file!("vae", "qwen_image_2.1_vae_bf16.safetensors", "Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors"),
            file!("llm", "Qwen3VL-8B-Instruct-Q4_K_M.gguf", "Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3VL-8B-Instruct-Q4_K_M.gguf"),
            file!("llm_vision", "mmproj-Qwen3VL-8B-Instruct-F16.gguf", "Qwen/Qwen3-VL-8B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-8B-Instruct-F16.gguf"),
        ]
    } else if has(&["qwen-image", "qwenimage"]) {
        let mut v = vec![QWEN_VAE, QWEN25_VL];
        if edit {
            v.push(QWEN25_VISION);
        }
        v
    } else if has(&["longcat-image"]) {
        let mut v = vec![AE, QWEN25_VL];
        if edit {
            v.push(QWEN25_VISION);
        }
        v
    } else if has(&["z-image"]) {
        vec![AE, QWEN3_4B]
    } else if has(&["ovis-image", "ovis-u"]) {
        vec![AE, file!("llm", "ovis_2.5.safetensors", "Comfy-Org/Ovis-Image/resolve/main/split_files/text_encoders/ovis_2.5.safetensors")]
    } else if has(&["ernie-image"]) {
        vec![FLUX2_VAE, file!("llm", "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf", "unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf")]
    } else if has(&["anima"]) && !has(&["animate"]) {
        vec![QWEN_VAE, file!("llm", "qwen_3_06b_base.safetensors", "circlestone-labs/Anima/resolve/main/split_files/text_encoders/qwen_3_06b_base.safetensors")]
    } else if has(&["krea-2", "krea2"]) {
        let mut v = vec![WAN21_VAE, file!("llm", "Qwen3VL-4B-Instruct-Q4_K_M.gguf", "Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf")];
        if edit {
            v.push(file!("llm_vision", "mmproj-Qwen3VL-4B-Instruct-F16.gguf", "Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-4B-Instruct-F16.gguf"));
        }
        v
    } else if has(&["boogu"]) {
        let mut v = vec![AE, file!("llm", "Qwen3-VL-8B-Instruct-Q4_K_M.gguf", "unsloth/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3-VL-8B-Instruct-Q4_K_M.gguf")];
        if edit {
            v.push(file!("llm_vision", "mmproj-Qwen3-VL-8B-unsloth-F16.gguf", "unsloth/Qwen3-VL-8B-Instruct-GGUF/resolve/main/mmproj-F16.gguf"));
        }
        v
    } else if has(&["lens-turbo", "lens-bf16", "comfy-org/lens", "lens-gguf"]) {
        vec![
            FLUX2_VAE,
            file!("llm", "gpt-oss-20b-Q4_K_M.gguf", "unsloth/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-Q4_K_M.gguf"),
            file!("tokenizer", "gpt-oss-20b-tokenizer.json", "openai/gpt-oss-20b/resolve/main/tokenizer.json"),
        ]
    } else if has(&["flux.2", "flux-2", "flux2"]) {
        let llm = if has(&["klein-4b", "klein-base-4b"]) {
            QWEN3_4B
        } else if has(&["klein"]) {
            file!("llm", "Qwen3-8B-Q4_K_M.gguf", "unsloth/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf")
        } else {
            file!("llm", "Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf", "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF/resolve/main/Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf")
        };
        vec![FLUX2_VAE, llm]
    } else if has(&["chroma"]) && !has(&["radiance"]) {
        vec![AE, T5]
    } else if has(&["flux"]) {
        vec![AE, CLIP_L, T5]
    } else if has(&["sd3.5", "sd3-5", "stable-diffusion-3.5"]) {
        vec![
            CLIP_L,
            file!("clip_g", "clip_g.safetensors", "Comfy-Org/stable-diffusion-3.5-fp8/resolve/main/text_encoders/clip_g.safetensors"),
            file!("t5xxl", "t5xxl_fp8_e4m3fn.safetensors", "Comfy-Org/stable-diffusion-3.5-fp8/resolve/main/text_encoders/t5xxl_fp8_e4m3fn.safetensors"),
        ]
    } else if has(&["hunyuanvideo", "hunyuan-video"]) {
        vec![
            file!("vae", "hunyuanvideo15_vae_fp16.safetensors", "Comfy-Org/HunyuanVideo_1.5_repackaged/resolve/main/split_files/vae/hunyuanvideo15_vae_fp16.safetensors"),
            QWEN25_VL,
            file!("t5xxl", "byt5_small_glyphxl_fp16.safetensors", "Comfy-Org/HunyuanVideo_1.5_repackaged/resolve/main/split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors"),
        ]
    } else if has(&["wan"]) {
        // only the 5B text/image-to-video model uses the newer VAE
        let mut v = vec![if has(&["ti2v-5b"]) { WAN22_VAE } else { WAN21_VAE }, UMT5];
        if has(&["wan2.1", "wan2-1", "wan-2.1"]) && has(&["i2v", "flf2v"]) {
            v.push(file!("clip_vision", "clip_vision_h.safetensors", "Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors"));
        }
        v
    } else {
        vec![]
    };
    out.shrink_to_fit();
    out
}

/// Wan 2.2's 14B models are a pair: `(low noise, high noise)` file names.
fn noise_pair(name: &str) -> Option<(String, String)> {
    for (low, high) in [("LowNoise", "HighNoise"), ("lownoise", "highnoise"), ("low_noise", "high_noise"), ("low-noise", "high-noise"), ("Low-Noise", "High-Noise")] {
        if name.contains(low) {
            return Some((name.to_string(), name.replace(low, high)));
        }
        if name.contains(high) {
            return Some((name.replace(high, low), name.to_string()));
        }
    }
    None
}

/// Fetch whichever half of a Wan 2.2 14B pair is missing, and load the low-noise one as the model.
fn ensure_noise_pair(model: &mut InstalledModel, cancel: &Arc<AtomicBool>, emit: &mut impl FnMut(ProgressEvent)) -> Result<Option<PathBuf>, String> {
    let path = PathBuf::from(&model.file_path);
    let Some((low, high)) = path.file_name().and_then(|n| n.to_str()).filter(|n| n.to_lowercase().contains("wan")).and_then(noise_pair) else {
        return Ok(None);
    };
    for name in [&low, &high] {
        let target = path.with_file_name(name);
        if !target.is_file() {
            let rt = tokio::runtime::Handle::current();
            let (_, siblings) = rt.block_on(crate::og::hf::siblings(&model.repo_id))?;
            let found = siblings
                .iter()
                .find(|f| f.path.rsplit('/').next() == Some(name.as_str()))
                .ok_or_else(|| format!("This model needs {name} as well, and {} doesn't have it.", model.repo_id))?;
            let url = format!("https://huggingface.co/{}/resolve/main/{}", model.repo_id, found.path);
            fetch_shared(&url, &target, name, cancel, emit)?;
        }
    }
    model.file_path = path.with_file_name(&low).to_string_lossy().to_string();
    Ok(Some(path.with_file_name(&high)))
}

fn fetch_shared(url: &str, target: &Path, name: &str, cancel: &Arc<AtomicBool>, emit: &mut impl FnMut(ProgressEvent)) -> Result<(), String> {
    emit(ProgressEvent::Setup("Model files", format!("Downloading {name}…"), 0.0));
    let token = crate::og::hftoken::get();
    tokio::runtime::Handle::current().block_on(crate::og::fetch::download_file(url, target, token.as_deref(), cancel.clone(), |done, total, _| {
        if total > 0 {
            emit(ProgressEvent::Setup("Model files", format!("Downloading {name} ({} of {})", data::fmt_bytes(done), data::fmt_bytes(total)), done as f32 / total.max(1) as f32));
        }
    }))?;
    Ok(())
}

/// Flags for companions the library record has no field for.
fn extra_companion_args(model: &InstalledModel) -> Vec<(&'static str, PathBuf)> {
    companions_for_name(&model.name, &model.repo_id)
        .into_iter()
        .filter_map(|(slot, file, _)| {
            let flag = match slot {
                "connectors" => "--embeddings-connectors",
                "audio_vae" => "--audio-vae",
                "clip_g" => "--clip_g",
                "clip_vision" => "--clip_vision",
                "llm_vision" => "--llm_vision",
                "tokenizer" => "--tokenizer",
                _ => return None,
            };
            Some((flag, shared_dir().join(file)))
        })
        .collect()
}

/// What a video family needs from the settings, whatever the sliders say.
fn tune_video(job: &mut VideoJob) {
    let low = format!("{} {}", job.model.name, job.model.repo_id).to_lowercase();
    if low.contains("ltx") {
        // LTX counts frames in eights and sizes in thirty-twos
        job.frames = (job.frames.saturating_sub(1) + 4) / 8 * 8 + 1;
        job.width = (job.width / 32).max(1) * 32;
        job.height = (job.height / 32).max(1) * 32;
        if low.contains("distilled") {
            job.steps = 8;
            job.cfg = 1.0;
        }
    } else if low.contains("wan") && !["fast", "distill", "turbo", "lightning"].iter().any(|w| low.contains(w)) {
        job.steps = job.steps.max(20);
        if job.cfg <= 1.0 {
            job.cfg = 5.0;
        }
    }
}

/// Detect split DiT model family via `sd-cli --dry-run` or filename and automatically download
/// any missing shared encoder/VAE companion files so generation works out of the box.
fn ensure_companions(
    rt: &RuntimeInfo,
    model: &mut InstalledModel,
    cancel: &Arc<AtomicBool>,
    emit: &mut impl FnMut(ProgressEvent),
) -> Result<(), String> {
    let mut needed = companions_for_name(&model.name, &model.repo_id);
    let mut family = String::new();

    if needed.is_empty() && model.file_path.to_lowercase().ends_with(".gguf") {
        let mut probe = Command::new(&rt.exe);
        if let Some(dir) = Path::new(&rt.exe).parent() {
            probe.current_dir(dir);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            probe.creation_flags(0x08000000);
        }
        if let Ok(out) = probe.args(["-m", &model.file_path, "-p", "x", "--dry-run"]).output() {
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )
            .to_lowercase();
            if combined.contains("detected model family: z-image") {
                family = "z-image".into();
            } else if combined.contains("detected model family: flux") {
                family = "flux".into();
            } else if combined.contains("detected model family: wan") {
                family = "wan".into();
            }
        }
    }

    if !family.is_empty() {
        needed = companions_for_name(&family, "");
    }
    // keep what the record already has, except a VAE that can't decode this model
    needed.retain(|(slot, file, _)| {
        let current = match *slot {
            "vae" => &model.vae_path,
            "llm" => &model.llm_path,
            "t5xxl" => &model.t5xxl_path,
            "clip_l" => &model.clip_l_path,
            _ => return !shared_dir().join(file).is_file(),
        };
        !Path::new(current).is_file() || (*file == WAN22_VAE.1 && current.ends_with(WAN21_VAE.1))
    });

    if needed.is_empty() {
        return Ok(());
    }

    let dir = shared_dir();

    for (slot, fname, url) in needed {
        let target = dir.join(fname);
        if !target.is_file() {
            fetch_shared(url, &target, fname, cancel, emit)?;
        }
        let ps = target.to_string_lossy().to_string();
        match slot {
            "vae" => model.vae_path = ps,
            "llm" => model.llm_path = ps,
            "t5xxl" => model.t5xxl_path = ps,
            "clip_l" => model.clip_l_path = ps,
            _ => {}
        }
    }

    if let Ok(store) = crate::og::store::Store::open() {
        store.update_model_companions(&model.id, &model.vae_path, &model.t5xxl_path, &model.clip_l_path, &model.llm_path);
    }
    Ok(())
}

fn is_dit_model(m: &InstalledModel) -> bool {
    // SD 3.5 checkpoints hold the whole model and only borrow the text encoders
    let low = m.file_path.to_lowercase();
    if low.ends_with(".safetensors") && (low.contains("sd3.5") || low.contains("sd3_5")) {
        return false;
    }
    !m.t5xxl_path.is_empty() || !m.clip_l_path.is_empty() || !m.vae_path.is_empty() || !m.llm_path.is_empty()
}

fn spawn_line_reader<R: std::io::Read + Send + 'static>(reader: R, tx: std::sync::mpsc::Sender<String>) {
    std::thread::spawn(move || {
        let mut r = BufReader::new(reader);
        let mut buf = Vec::with_capacity(256);
        let mut byte = [0u8; 1];
        loop {
            match std::io::Read::read(&mut r, &mut byte) {
                Ok(0) => {
                    if !buf.is_empty() {
                        let _ = tx.send(String::from_utf8_lossy(&buf).to_string());
                    }
                    break;
                }
                Ok(_) => {
                    if byte[0] == b'\n' || byte[0] == b'\r' {
                        if !buf.is_empty() {
                            let _ = tx.send(String::from_utf8_lossy(&buf).to_string());
                            buf.clear();
                        }
                    } else {
                        buf.push(byte[0]);
                    }
                }
                Err(_) => break,
            }
        }
    });
}

fn run_sd_command(
    mut cmd: Command,
    output_path: PathBuf,
    cancel: Arc<AtomicBool>,
    mut emit: impl FnMut(ProgressEvent),
) {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    emit(ProgressEvent::Stage("Loading model…".into()));
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            emit(ProgressEvent::Error(format!("Failed to start sd-cli: {e}")));
            return;
        }
    };

    let (line_tx, line_rx) = std::sync::mpsc::channel::<String>();
    let last_err = Arc::new(Mutex::new(String::new()));

    if let Some(out) = child.stdout.take() {
        spawn_line_reader(out, line_tx.clone());
    }
    if let Some(err) = child.stderr.take() {
        spawn_line_reader(err, line_tx.clone());
    }
    drop(line_tx);

    let step_re = Regex::new(r"(\d+)\s*/\s*(\d+)").unwrap();
    // the engine also draws step bars while decoding; only sampling counts
    let mut sampled = false;
    for line in line_rx {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            emit(ProgressEvent::Cancelled);
            return;
        }
        let low = line.to_lowercase();
        if line.contains("[E]") || low.contains("error:") || low.contains("failed") {
            let mut g = last_err.lock().unwrap();
            if g.is_empty() || !line.contains("not in model metadata") {
                *g = line.trim().to_string();
            }
        }
        if let Some(caps) = step_re.captures(&line) {
            if let (Ok(cur), Ok(tot)) = (caps[1].parse::<u32>(), caps[2].parse::<u32>()) {
                if tot > 0 && cur <= tot {
                    if !sampled && (low.contains("it/s") || low.contains("s/it")) {
                        emit(ProgressEvent::Step { current: cur, total: tot });
                        continue;
                    } else if low.contains("mb/s") || low.contains("gb/s") {
                        emit(ProgressEvent::Stage(format!("Loading weights ({cur}/{tot})…")));
                        continue;
                    }
                }
            }
        }
        if low.contains("sample completed") || low.contains("sampling completed") {
            sampled = true;
            emit(ProgressEvent::Stage("Decoding the result…".into()));
        } else if low.contains("sampling started") {
            sampled = false;
            emit(ProgressEvent::Stage("Starting to draw…".into()));
        } else if low.contains("encode_prompt completed") {
            emit(ProgressEvent::Stage("Prompt read, preparing…".into()));
        }
    }

    match child.wait() {
        Ok(status) if status.success() && output_path.is_file() => {
            emit(ProgressEvent::Finished(output_path));
        }
        Ok(status) => {
            if cancel.load(Ordering::Relaxed) {
                emit(ProgressEvent::Cancelled);
            } else {
                let detail = last_err.lock().unwrap().clone();
                if detail.is_empty() {
                    emit(ProgressEvent::Error(format!("Engine exited with {status}")));
                } else {
                    emit(ProgressEvent::Error(detail));
                }
            }
        }
        Err(e) => emit(ProgressEvent::Error(e.to_string())),
    }
}

pub fn run_image_job(
    rt: &RuntimeInfo,
    mut job: ImageJob,
    cancel: Arc<AtomicBool>,
    mut emit: impl FnMut(ProgressEvent),
) {
    if let Some(parent) = job.output_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Err(e) = ensure_companions(rt, &mut job.model, &cancel, &mut emit) {
        emit(ProgressEvent::Error(e));
        return;
    }

    let mut cmd = Command::new(&rt.exe);
    if let Some(dir) = Path::new(&rt.exe).parent() {
        cmd.current_dir(dir);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    if is_dit_model(&job.model) {
        cmd.args(["--diffusion-model", &job.model.file_path]);
        if !job.model.vae_path.is_empty() {
            cmd.args(["--vae", &job.model.vae_path]);
        }
        if !job.model.t5xxl_path.is_empty() {
            cmd.args(["--t5xxl", &job.model.t5xxl_path]);
        }
        if !job.model.clip_l_path.is_empty() {
            cmd.args(["--clip_l", &job.model.clip_l_path]);
        }
        if !job.model.llm_path.is_empty() {
            cmd.args(["--llm", &job.model.llm_path]);
        }
    } else {
        cmd.args(["-m", &job.model.file_path]);
    }
    cmd.args([
        "-p",
        &job.prompt,
        "-n",
        &job.negative_prompt,
        "-W",
        &job.width.to_string(),
        "-H",
        &job.height.to_string(),
        "--steps",
        &job.steps.to_string(),
        "--cfg-scale",
        &format!("{:.2}", job.cfg),
        "-s",
        &job.seed.to_string(),
        "-o",
        &job.output_path.to_string_lossy(),
    ]);
    if job.vram_reserve_mb > 0 && rt.backend != "cpu" {
        let reserve_gb = (job.vram_reserve_mb as f32 / 1024.0).max(0.5);
        cmd.args(["--max-vram", &format!("-{reserve_gb:.1}")]);
    }
    for (flag, path) in extra_companion_args(&job.model) {
        cmd.arg(flag).arg(path);
    }
    if job.offload_to_cpu {
        cmd.arg("--offload-to-cpu");
    }
    run_sd_command(cmd, job.output_path, cancel, emit);
}

pub fn run_video_job(
    rt: &RuntimeInfo,
    mut job: VideoJob,
    cancel: Arc<AtomicBool>,
    mut emit: impl FnMut(ProgressEvent),
) {
    if let Some(parent) = job.output_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Err(e) = ensure_companions(rt, &mut job.model, &cancel, &mut emit) {
        emit(ProgressEvent::Error(e));
        return;
    }

    let mut cmd = Command::new(&rt.exe);
    if let Some(dir) = Path::new(&rt.exe).parent() {
        cmd.current_dir(dir);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let high_noise = match ensure_noise_pair(&mut job.model, &cancel, &mut emit) {
        Ok(p) => p,
        Err(e) => {
            emit(ProgressEvent::Error(e));
            return;
        }
    };
    // the engine writes MP4 through ffmpeg, which it looks for on the PATH
    let fetched = tokio::runtime::Handle::current().block_on(crate::og::ffmpeg::ensure(cancel.clone(), |done, total| {
        if total > 0 {
            emit(ProgressEvent::Setup("Video tool", format!("Downloading the video tool ({} of {})", data::fmt_bytes(done), data::fmt_bytes(total)), done as f32 / total as f32));
        }
    }));
    if let Err(e) = fetched {
        emit(ProgressEvent::Error(e));
        return;
    }
    let current = std::env::var_os("PATH").unwrap_or_default();
    let paths = std::iter::once(crate::og::ffmpeg::dir()).chain(std::env::split_paths(&current));
    if let Ok(path) = std::env::join_paths(paths) {
        cmd.env("PATH", path);
    }
    tune_video(&mut job);
    cmd.args(["-M", "vid_gen"]);
    if is_dit_model(&job.model) {
        cmd.args(["--diffusion-model", &job.model.file_path]);
        if !job.model.vae_path.is_empty() {
            cmd.args(["--vae", &job.model.vae_path]);
        }
        if !job.model.t5xxl_path.is_empty() {
            cmd.args(["--t5xxl", &job.model.t5xxl_path]);
        }
        if !job.model.clip_l_path.is_empty() {
            cmd.args(["--clip_l", &job.model.clip_l_path]);
        }
        if !job.model.llm_path.is_empty() {
            cmd.args(["--llm", &job.model.llm_path]);
        }
    } else {
        cmd.args(["-m", &job.model.file_path]);
    }
    let extra = extra_companion_args(&job.model);
    for (flag, path) in &extra {
        cmd.arg(flag).arg(path);
    }
    if let Some(path) = &high_noise {
        cmd.arg("--high-noise-diffusion-model").arg(path);
    }
    // video models and their encoders rarely fit on the card together
    cmd.arg("--vae-tiling");
    if !extra.is_empty() {
        job.offload_to_cpu = true;
    }
    if !job.source_image.is_empty() {
        cmd.args(["-i", &job.source_image]);
    }
    cmd.args([
        "-p",
        &job.prompt,
        "-n",
        &job.negative_prompt,
        "-W",
        &job.width.to_string(),
        "-H",
        &job.height.to_string(),
        "--video-frames",
        &job.frames.to_string(),
        "--fps",
        &job.fps.to_string(),
        "--steps",
        &job.steps.to_string(),
        "--cfg-scale",
        &format!("{:.2}", job.cfg),
        "-s",
        &job.seed.to_string(),
        "-o",
        &job.output_path.to_string_lossy(),
    ]);
    if job.vram_reserve_mb > 0 && rt.backend != "cpu" {
        let reserve_gb = (job.vram_reserve_mb as f32 / 1024.0).max(0.5);
        cmd.args(["--max-vram", &format!("-{reserve_gb:.1}")]);
    }
    if job.offload_to_cpu {
        cmd.arg("--offload-to-cpu");
    }
    run_sd_command(cmd, job.output_path, cancel, emit);
}

#[cfg(test)]
mod companion_tests {
    use super::*;

    fn files(name: &str) -> Vec<&'static str> {
        companions_for_name(name, "").iter().map(|c| c.1).collect()
    }

    #[test]
    fn each_video_family_gets_its_own_files() {
        let ltx = files("ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf");
        assert_eq!(ltx.len(), 4);
        assert!(ltx.contains(&"ltx-2.3-22b-distilled_embeddings_connectors.safetensors"));
        assert!(ltx.contains(&GEMMA3.1));
        assert!(files("Wan2.2-TI2V-5B-Q8_0.gguf").contains(&"wan2.2_vae.safetensors"));
        assert!(files("wan2.1-t2v-14b-Q4_K_M.gguf").contains(&"wan_2.1_vae.safetensors"));
        assert!(files("wan2.1-i2v-14b-480p-Q4_K_M.gguf").contains(&"clip_vision_h.safetensors"));
        assert!(files("flux-2-klein-4b-Q8_0.gguf").contains(&"flux2-vae.safetensors"));
        assert!(files("flux1-dev-q8_0.gguf").contains(&"clip_l.safetensors"));
        assert_eq!(files("Qwen_Image_Edit-Q4_K_M.gguf").len(), 3);
        let (low, high) = noise_pair("Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf").unwrap();
        assert!(low.contains("LowNoise") && high.contains("HighNoise"));
    }
}
