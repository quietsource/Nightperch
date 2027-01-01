pub mod py_env;
pub mod run;
pub mod sd_cpp;

use crate::og::hf::Kind;

/// The engine for a file imported from disk. Downloads get theirs from `catalog::plan`.
pub fn default_engine_for(kind: Kind, file_path: &str) -> &'static str {
    let low = file_path.to_lowercase();
    match kind {
        Kind::Image | Kind::Video if low.ends_with(".gguf") || low.ends_with(".safetensors") || low.ends_with(".ckpt") => "sd_cpp",
        Kind::AudioSpeech | Kind::AudioMusic | Kind::AudioSfx => "transformers",
        Kind::Model3d => "hunyuan3d",
        _ => "diffusers",
    }
}

pub fn engine_label(id: &str) -> &'static str {
    match id {
        "sd_cpp" => "sd.cpp (native)",
        "diffusers" => "diffusers (Python)",
        "transformers" => "transformers (Python)",
        "hunyuan3d" => "Hunyuan3D (Python)",
        _ => "custom",
    }
}
