//! Hugging Face Hub browser. Nothing is hardcoded and no default models are pre-selected:
//! users search, inspect files/sizes, and pick any compatible model repository or local file.
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Image,
    AudioSpeech,
    AudioMusic,
    AudioSfx,
    Video,
    Model3d,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Image => "Images",
            Kind::AudioSpeech => "Speech",
            Kind::AudioMusic => "Music",
            Kind::AudioSfx => "SFX",
            Kind::Video => "Video",
            Kind::Model3d => "3D",
        }
    }

    pub fn db_key(self) -> &'static str {
        match self {
            Kind::Image => "image",
            Kind::AudioSpeech => "speech",
            Kind::AudioMusic => "music",
            Kind::AudioSfx => "sfx",
            Kind::Video => "video",
            Kind::Model3d => "3d",
        }
    }

    /// What a model file plainly is, going by its name. `None` when the name does not say.
    pub fn guess(name: &str) -> Option<Kind> {
        let n = name.to_lowercase();
        let has = |words: &[&str]| words.iter().any(|w| n.contains(w));
        if has(&["hunyuan3d", "trellis", "fast-3d", "triposr", "instantmesh"]) {
            Some(Kind::Model3d)
        } else if has(&["wan2", "ltx", "hunyuanvideo", "cogvideo", "mochi"]) {
            Some(Kind::Video)
        } else if has(&["z-image", "z_image", "flux", "sdxl", "stable-diffusion", "sd3", "qwen-image"]) {
            Some(Kind::Image)
        } else {
            None
        }
    }

    pub fn hf_filter(self) -> &'static str {
        match self {
            Kind::Image => "text-to-image",
            Kind::AudioSpeech => "text-to-speech",
            Kind::AudioMusic => "text-to-audio",
            Kind::AudioSfx => "text-to-audio",
            Kind::Video => "text-to-video",
            Kind::Model3d => "image-to-3d",
        }
    }
}

#[derive(Clone, Debug)]
pub struct HfRepo {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    /// Passive metadata reported by the repo (never used to gate or block).
    pub license: String,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HfFile {
    pub path: String,
    pub size: u64,
}

#[derive(Clone, Debug)]
pub struct RepoDetail {
    pub id: String,
    pub license: String,
    pub is_pipeline: bool,
    pub files: Vec<HfFile>,
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent("OpenGeneration/0.1")
        .timeout(std::time::Duration::from_secs(25))
        .build()
        .unwrap_or_default()
}

fn license_from(v: &Value) -> String {
    if let Some(s) = v["cardData"]["license"].as_str() {
        return s.to_string();
    }
    if let Some(tags) = v["tags"].as_array() {
        for t in tags {
            if let Some(s) = t.as_str().and_then(|s| s.strip_prefix("license:")) {
                return s.to_string();
            }
        }
    }
    String::new()
}

pub async fn search(query: String, kind: Kind) -> Result<Vec<HfRepo>, String> {
    let mut url = reqwest::Url::parse("https://huggingface.co/api/models").map_err(|e| e.to_string())?;
    {
        let mut q = url.query_pairs_mut();
        let trimmed = query.trim();
        if !trimmed.is_empty() {
            q.append_pair("search", trimmed);
        }
        q.append_pair("filter", kind.hf_filter())
            .append_pair("sort", "downloads")
            .append_pair("direction", "-1")
            .append_pair("limit", "40");
    }
    let resp = crate::og::hftoken::authorize(client().get(url))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("Hugging Face returned HTTP {}", resp.status()));
    }
    let v: Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(v.as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .filter(|m| is_runnable(m, kind))
        .map(|m| HfRepo {
            id: m["id"].as_str().unwrap_or("").to_string(),
            downloads: m["downloads"].as_u64().unwrap_or(0),
            likes: m["likes"].as_u64().unwrap_or(0),
            license: license_from(m),
        })
        .filter(|r| !r.id.is_empty())
        .collect())
}

/// Strict filter so each tab displays ONLY models our engines can actually run.
fn is_runnable(m: &Value, kind: Kind) -> bool {
    let lib = m["library_name"].as_str().unwrap_or("").to_lowercase();
    let tag = m["pipeline_tag"].as_str().unwrap_or("").to_lowercase();
    let tags: Vec<String> = m["tags"]
        .as_array()
        .map(|arr| arr.iter().filter_map(|t| t.as_str().map(|s| s.to_lowercase())).collect())
        .unwrap_or_default();
    let has_tag = |t: &str| tags.iter().any(|x| x == t);
    let is_gated_unsupported = has_tag("onnx") && matches!(kind, Kind::Image | Kind::Video);
    if is_gated_unsupported {
        return false;
    }
    match kind {
        Kind::Image => {
            (tag == "text-to-image" || has_tag("text-to-image"))
                && (lib == "diffusers" || has_tag("diffusers") || has_tag("gguf") || has_tag("safetensors"))
        }
        Kind::Video => {
            (tag == "text-to-video" || tag == "image-to-video" || has_tag("text-to-video") || has_tag("image-to-video"))
                && (lib == "diffusers" || has_tag("diffusers") || has_tag("gguf") || has_tag("safetensors"))
        }
        Kind::AudioSpeech => {
            (tag == "text-to-speech" || has_tag("text-to-speech"))
                && (lib == "transformers" || has_tag("transformers") || has_tag("safetensors"))
        }
        Kind::AudioMusic | Kind::AudioSfx => {
            (tag == "text-to-audio" || has_tag("text-to-audio"))
                && (lib == "diffusers" || lib == "transformers" || has_tag("diffusers") || has_tag("transformers"))
        }
        Kind::Model3d => {
            (tag == "image-to-3d" || tag == "text-to-3d" || has_tag("image-to-3d") || has_tag("text-to-3d"))
                && (lib == "diffusers" || has_tag("diffusers") || has_tag("safetensors"))
        }
    }
}

/// What the Models screen offers for a repository: single files to choose between, or the
/// whole model, or the reason nothing here can run it.
pub async fn repo_detail(repo_id: String, kind: Kind) -> Result<RepoDetail, String> {
    let id = repo_id.trim().to_string();
    let license = license_from(&model_info(&id).await?);
    let (_, all) = siblings(&id).await?;
    let pickable = matches!(kind, Kind::Image | Kind::Video) && !all.iter().any(|f| f.path == "model_index.json");
    let mut files: Vec<HfFile> = all
        .iter()
        .filter(|f| {
            let low = f.path.to_lowercase();
            matches!(kind, Kind::Image | Kind::Video)
                && (low.ends_with(".gguf") || (pickable && low.ends_with(".safetensors")))
        })
        .cloned()
        .collect();
    files.sort_by(|a, b| a.path.cmp(&b.path));
    let mut is_pipeline = false;
    if files.is_empty() {
        crate::og::catalog::plan(&id, kind, &all, None)?;
        is_pipeline = true;
    }
    Ok(RepoDetail { id, license, is_pipeline, files })
}

/// Every file a repository holds, with the commit they belong to.
pub async fn siblings(repo_id: &str) -> Result<(String, Vec<HfFile>), String> {
    let v = model_info(repo_id).await?;
    let files = v["siblings"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|s| {
                    let path = s["rfilename"].as_str()?.to_string();
                    let size = s["size"].as_u64().or_else(|| s["lfs"]["size"].as_u64()).unwrap_or(0);
                    Some(HfFile { path, size })
                })
                .collect()
        })
        .unwrap_or_default();
    Ok((v["sha"].as_str().unwrap_or("").to_string(), files))
}

/// Size and SHA-256 of the large files a repository holds.
pub async fn checksums(repo_id: &str) -> Result<std::collections::HashMap<String, (u64, String)>, String> {
    let v = model_info(repo_id).await?;
    Ok(v["siblings"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|s| {
                    let sha = s["lfs"]["sha256"].as_str()?.to_string();
                    Some((s["rfilename"].as_str()?.to_string(), (s["lfs"]["size"].as_u64()?, sha)))
                })
                .collect()
        })
        .unwrap_or_default())
}

async fn model_info(repo_id: &str) -> Result<Value, String> {
    let mut url = reqwest::Url::parse(&format!("https://huggingface.co/api/models/{repo_id}")).map_err(|e| e.to_string())?;
    url.query_pairs_mut().append_pair("blobs", "true");
    let resp = crate::og::hftoken::authorize(client().get(url)).send().await.map_err(|e| e.to_string())?;
    if resp.status() == reqwest::StatusCode::UNAUTHORIZED || resp.status() == reqwest::StatusCode::FORBIDDEN {
        return Err("Access refused. Add a Hugging Face token in Settings if this repo is gated.".into());
    }
    if !resp.status().is_success() {
        return Err(format!("Hugging Face returned HTTP {}", resp.status()));
    }
    resp.json().await.map_err(|e| e.to_string())
}

pub fn resolve_url(repo_id: &str, file_path: &str) -> String {
    format!("https://huggingface.co/{repo_id}/resolve/main/{file_path}")
}

/// Human-friendly model name from a repo/file/path string (matching Nightperch's `hf::pretty`):
/// e.g. `"z-image-turbo-Q4_K_M.gguf"` -> `("Z Image Turbo", "Q4_K_M")`.
pub fn pretty(raw: &str) -> (String, String) {
    let mut t = raw.rsplit(" · ").next().unwrap_or(raw).trim().to_string();
    if let Some(i) = t.rfind(['/', '\\']) {
        t = t[i + 1..].to_string();
    }
    let low = t.to_lowercase();
    for ext in [".safetensors", ".gguf", ".onnx", ".ckpt", ".bin", ".pt"] {
        if low.ends_with(ext) {
            t.truncate(t.len() - ext.len());
            break;
        }
    }
    static PART_RE: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"(?i)[-_.]\d{5}[-_. ]of[-_. ]\d{5}$").unwrap());
    if let Some(m) = PART_RE.find(&t) {
        t.truncate(m.start());
    }
    let mut quant = String::new();
    static QRE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?i)[-_.]((?:UD-)?(?:IQ|Q)\d(?:_[A-Z0-9]+)*|BF16|F16|F32|FP16|FP8|MXFP4)$").unwrap()
    });
    if let Some(c) = QRE.captures(&t) {
        quant = c[1].to_uppercase();
        let n = c.get(0).unwrap().start();
        t.truncate(n);
    }
    for suf in ["-GGUF", "-gguf", "_GGUF", "_gguf"] {
        if let Some(x) = t.strip_suffix(suf) {
            t = x.to_string();
        }
    }
    static SIZE_RE: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"^(\d+(\.\d+)?[bkm]|[ae]\d+(\.\d+)?b)$").unwrap());
    let words: Vec<String> = t
        .split(['-', '_'])
        .filter(|w| !w.is_empty() && !w.eq_ignore_ascii_case("gguf"))
        .map(|w| {
            let l = w.to_lowercase();
            if SIZE_RE.is_match(&l) {
                return w.to_uppercase();
            }
            match l.as_str() {
                "sdxl" | "sd3" | "flux" | "tts" | "sfx" | "ti2v" | "t2v" | "i2v" | "3d" | "xl" | "vae" | "llm" | "ai" => {
                    return w.to_uppercase();
                }
                "moe" => return "MoE".into(),
                _ => {}
            }
            if w.chars().any(|c| c.is_uppercase()) {
                return w.to_string();
            }
            let mut ch = w.chars();
            match ch.next() {
                Some(f) if f.is_alphabetic() => f.to_uppercase().collect::<String>() + ch.as_str(),
                _ => w.to_string(),
            }
        })
        .collect();
    (if words.is_empty() { raw.to_string() } else { words.join(" ") }, quant)
}

/// Human-friendly model name that falls back to `repo_id` whenever the filename itself is generic
/// (e.g. `model.safetensors`, `diffusion_pytorch_model.safetensors`, `pytorch_model.bin`).
pub fn pretty_model(file_name: &str, repo_id: &str) -> (String, String) {
    let (fname_pretty, quant) = pretty(file_name);
    let low = fname_pretty.trim().to_lowercase();
    let generic = low.is_empty()
        || low.len() < 3
        || matches!(
            low.as_str(),
            "model"
                | "models"
                | "diffusion pytorch model"
                | "pytorch model"
                | "weights"
                | "checkpoint"
                | "transformer"
                | "unet"
                | "vae"
                | "text encoder"
                | "consolidated"
        )
        || low.starts_with("model ")
        || low.starts_with("diffusion pytorch model")
        || low.starts_with("pytorch model");
    if generic && !repo_id.is_empty() && repo_id != "local" {
        let (repo_pretty, repo_quant) = pretty(repo_id);
        let q = if quant.is_empty() { repo_quant } else { quant };
        return (repo_pretty, q);
    }
    (fname_pretty, quant)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretty_formats_filenames_and_repos_cleanly() {
        assert_eq!(pretty("z-image-turbo-Q4_K_M.gguf"), ("Z Image Turbo".into(), "Q4_K_M".into()));
        assert_eq!(pretty("black-forest-labs/FLUX.1-schnell"), ("FLUX.1 Schnell".into(), "".into()));
        assert_eq!(
            pretty_model("model.safetensors", "stabilityai/stable-audio-open-1.0"),
            ("Stable Audio Open 1.0".into(), "".into())
        );
        assert_eq!(
            pretty_model("diffusion_pytorch_model.fp16.safetensors", "black-forest-labs/FLUX.1-dev"),
            ("FLUX.1 Dev".into(), "FP16".into())
        );
    }
}
