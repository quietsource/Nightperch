//! Decides, from a repository's file list alone, how a model runs and exactly which files it
//! needs. Anything no engine here can run is refused before a byte is downloaded.
use crate::og::hf::{HfFile, Kind};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// "sd_cpp", "diffusers", "transformers" or "hunyuan3d".
    pub engine: &'static str,
    pub files: Vec<HfFile>,
}

fn weights(path: &str) -> bool {
    [".safetensors", ".bin", ".ckpt", ".pt", ".pth"].iter().any(|e| path.ends_with(e))
}

/// Repositories that need their own code, which no engine here carries.
fn needs_other_code(repo_id: &str) -> Option<&'static str> {
    let r = repo_id.to_lowercase();
    if r.contains("fast-3d") || r.contains("sf3d") || r.contains("spar3d") || r.contains("stable-point-aware") {
        Some("Stable Fast 3D models need C++ extensions compiled on your PC, which Open Generation can't do")
    } else if r.contains("trellis") {
        Some("TRELLIS models need Microsoft's CUDA extensions, which Open Generation can't build")
    } else if r.contains("triposr") || r.contains("instantmesh") {
        Some("This 3D model needs its own research code, which Open Generation doesn't include")
    } else {
        None
    }
}

fn refuse(why: &str) -> Result<Plan, String> {
    Err(format!("{why}. For 3D, use Hunyuan3D (tencent/Hunyuan3D-2.1) or Shap-E (openai/shap-e)."))
}

/// Keep one copy of each set of weights: safetensors over pickles, fp16 over full precision.
fn one_of_each(files: Vec<HfFile>) -> Vec<HfFile> {
    fn stem(path: &str) -> (String, u8) {
        let (dir, name) = path.rsplit_once('/').unwrap_or(("", path));
        let (name, ext) = name.rsplit_once('.').unwrap_or((name, ""));
        let fp16 = name.contains(".fp16");
        let base = name.replace(".fp16", "").replace("diffusion_pytorch_model", "m").replace("pytorch_model", "model");
        let rank = if ext == "safetensors" { 2 } else { 0 } + u8::from(fp16);
        (format!("{dir}/{base}"), rank)
    }
    let mut best: std::collections::HashMap<String, u8> = Default::default();
    for f in files.iter().filter(|f| weights(&f.path)) {
        let (s, rank) = stem(&f.path);
        let slot = best.entry(s).or_insert(rank);
        *slot = (*slot).max(rank);
    }
    files.into_iter().filter(|f| !weights(&f.path) || best.get(&stem(&f.path).0) == Some(&stem(&f.path).1)).collect()
}

fn useful(path: &str) -> bool {
    let skip_dir = ["assets/", "images/", "samples/", "examples/", "onnx/", "openvino/", "flax/", "comfyui/"];
    let skip_ext = [".md", ".png", ".jpg", ".jpeg", ".gif", ".mp4", ".wav", ".mp3", ".onnx", ".msgpack", ".h5", ".ot", ".gitattributes", ".onnx_data"];
    !skip_dir.iter().any(|d| path.to_lowercase().starts_with(d)) && !skip_ext.iter().any(|e| path.ends_with(e))
}

/// `chosen` is the single file the person picked, when they picked one.
pub fn plan(repo_id: &str, kind: Kind, siblings: &[HfFile], chosen: Option<&str>) -> Result<Plan, String> {
    if let Some(why) = needs_other_code(repo_id) {
        return refuse(why);
    }
    let has = |name: &str| siblings.iter().any(|f| f.path == name);
    let single = |p: &str| -> Result<Plan, String> {
        let files = siblings.iter().filter(|f| f.path == p).cloned().collect::<Vec<_>>();
        if files.is_empty() {
            return Err(format!("{p} is no longer in {repo_id}."));
        }
        Ok(Plan { engine: "sd_cpp", files })
    };

    // Hunyuan3D keeps one all-in-one checkpoint beside its config, one folder per variant.
    if kind == Kind::Model3d && repo_id.to_lowercase().contains("hunyuan3d") {
        let mut dirs: Vec<&str> = siblings
            .iter()
            .filter_map(|f| f.path.strip_suffix("/config.yaml"))
            .filter(|d| d.contains("-dit-") && !d.contains("turbo") && !d.contains("fast"))
            .collect();
        dirs.sort_by_key(|d| (d.contains("mini") || d.contains("-mv"), d.len()));
        for dir in dirs {
            let file = |n: &str| siblings.iter().find(|f| f.path == format!("{dir}/{n}"));
            let ckpt = ["model.fp16.safetensors", "model.fp16.ckpt", "model.safetensors", "model.ckpt"]
                .iter()
                .find_map(|n| file(n));
            if let (Some(c), Some(cfg)) = (ckpt, file("config.yaml")) {
                return Ok(Plan { engine: "hunyuan3d", files: vec![cfg.clone(), c.clone()] });
            }
        }
        return refuse("This repository has no Hunyuan3D shape model in it");
    }

    if let Some(p) = chosen.filter(|p| p.to_lowercase().ends_with(".gguf")) {
        return match kind {
            Kind::Image | Kind::Video => single(p),
            _ => Err("GGUF files run for images and video only. Pick the repository's full model instead.".into()),
        };
    }

    if has("model_index.json") {
        let nested: Vec<HfFile> = siblings
            .iter()
            .filter(|f| useful(&f.path) && (f.path.contains('/') || !weights(&f.path)))
            .cloned()
            .collect();
        if nested.iter().any(|f| weights(&f.path)) {
            return Ok(Plan { engine: "diffusers", files: one_of_each(nested) });
        }
    }

    // A lone checkpoint for images or video is what sd.cpp is for.
    if matches!(kind, Kind::Image | Kind::Video) {
        if let Some(p) = chosen {
            return single(p);
        }
        if siblings.iter().any(|f| f.path.to_lowercase().ends_with(".gguf")) {
            return Err("Pick one of the GGUF files to install.".into());
        }
    }

    if has("config.json") && kind != Kind::Model3d {
        let root: Vec<HfFile> = siblings.iter().filter(|f| !f.path.contains('/') && useful(&f.path)).cloned().collect();
        if root.iter().any(|f| weights(&f.path)) {
            if siblings.iter().any(|f| !f.path.contains('/') && f.path.ends_with(".py")) {
                return Err("This model runs its own Python code from the repository, which Open Generation won't execute.".into());
            }
            return Ok(Plan { engine: "transformers", files: one_of_each(root) });
        }
    }

    if kind == Kind::Model3d {
        return refuse("This 3D model isn't in a format any engine here can load");
    }
    Err("This repository isn't a complete model that any engine here can load (it may be a LoRA, a single component, or need its own code).".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(names: &[&str]) -> Vec<HfFile> {
        names.iter().map(|n| HfFile { path: n.to_string(), size: 1 }).collect()
    }
    fn names(p: &Plan) -> Vec<&str> {
        p.files.iter().map(|f| f.path.as_str()).collect()
    }

    #[test]
    fn hunyuan_takes_the_shape_model_and_its_config() {
        let s = files(&[
            "hunyuan3d-dit-v2-1/config.yaml",
            "hunyuan3d-dit-v2-1/model.fp16.ckpt",
            "hunyuan3d-vae-v2-1/config.yaml",
            "hunyuan3d-vae-v2-1/model.fp16.ckpt",
        ]);
        let p = plan("tencent/Hunyuan3D-2.1", Kind::Model3d, &s, None).unwrap();
        assert_eq!(p.engine, "hunyuan3d");
        assert_eq!(names(&p), ["hunyuan3d-dit-v2-1/config.yaml", "hunyuan3d-dit-v2-1/model.fp16.ckpt"]);
    }

    #[test]
    fn a_pipeline_gets_one_copy_of_each_component() {
        let s = files(&[
            "model_index.json",
            "v1-5.safetensors",
            "unet/config.json",
            "unet/diffusion_pytorch_model.bin",
            "unet/diffusion_pytorch_model.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "README.md",
        ]);
        let p = plan("a/b", Kind::Image, &s, None).unwrap();
        assert_eq!(p.engine, "diffusers");
        assert_eq!(names(&p), ["model_index.json", "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors"]);
    }

    #[test]
    fn what_cannot_run_is_refused_up_front() {
        let s = files(&["config.yaml", "model.safetensors"]);
        assert!(plan("stabilityai/stable-fast-3d", Kind::Model3d, &s, None).is_err());
        assert!(plan("a/some-lora", Kind::Image, &files(&["README.md"]), None).is_err());
        assert!(plan("a/custom", Kind::AudioMusic, &files(&["config.json", "model.safetensors", "modeling.py"]), None).is_err());
    }
}
