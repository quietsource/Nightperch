//! ffmpeg, fetched the first time a video is made or shown. It comes from the `imageio-ffmpeg`
//! wheel on PyPI, which carries one static build per platform.
use crate::og::data;
use std::path::PathBuf;
use std::sync::{atomic::AtomicBool, Arc};

pub fn dir() -> PathBuf {
    data::home().join("runtimes").join("ffmpeg")
}

fn exe() -> PathBuf {
    dir().join(if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" })
}

fn fits(wheel: &str) -> bool {
    let arm = cfg!(target_arch = "aarch64");
    wheel.ends_with(".whl")
        && if cfg!(windows) {
            wheel.ends_with(if arm { "win_arm64.whl" } else { "win_amd64.whl" })
        } else if cfg!(target_os = "macos") {
            wheel.contains("macosx") && wheel.contains(if arm { "arm64" } else { "x86_64" })
        } else {
            wheel.contains("manylinux") && wheel.contains(if arm { "aarch64" } else { "x86_64" })
        }
}

/// The path to ffmpeg, downloading it if this PC has none yet.
pub async fn ensure(cancel: Arc<AtomicBool>, on: impl FnMut(u64, u64)) -> Result<PathBuf, String> {
    static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _turn = ONE_AT_A_TIME.lock().await;
    let exe = exe();
    if exe.is_file() {
        return Ok(exe);
    }
    let fail = |e: String| format!("Couldn't get the video tool (ffmpeg): {e}");
    let info: serde_json::Value = reqwest::Client::new()
        .get("https://pypi.org/pypi/imageio-ffmpeg/json")
        .header("User-Agent", "OpenGeneration")
        .send()
        .await
        .map_err(|e| fail(e.to_string()))?
        .json()
        .await
        .map_err(|e| fail(e.to_string()))?;
    let url = info["urls"]
        .as_array()
        .and_then(|a| a.iter().find(|u| u["filename"].as_str().is_some_and(fits)))
        .and_then(|u| u["url"].as_str())
        .ok_or_else(|| fail("no build for this computer".into()))?
        .to_string();
    std::fs::create_dir_all(dir()).map_err(|e| fail(e.to_string()))?;
    let wheel = dir().join("ffmpeg.whl");
    let mut on = on;
    crate::og::fetch::download_file(&url, &wheel, None, cancel, move |d, t, _| on(d, t)).await.map_err(fail)?;
    let out = exe.clone();
    let from = wheel.clone();
    let unpacked = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let mut zip = zip::ZipArchive::new(std::fs::File::open(&from).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let name = zip
            .file_names()
            .find(|n| n.starts_with("imageio_ffmpeg/binaries/ffmpeg"))
            .map(str::to_string)
            .ok_or("the package holds no ffmpeg")?;
        // unpacked beside the target so a half-written file is never run
        let part = out.with_extension("part");
        let mut entry = zip.by_name(&name).map_err(|e| e.to_string())?;
        std::io::copy(&mut entry, &mut std::fs::File::create(&part).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&part, std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
        }
        std::fs::rename(&part, &out).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| fail(e.to_string()))?;
    let _ = std::fs::remove_file(&wheel);
    unpacked.map_err(fail)?;
    Ok(exe)
}
