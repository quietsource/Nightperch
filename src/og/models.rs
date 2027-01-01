//! Installing models and keeping them whole. Each downloaded repository gets its own folder with
//! a manifest of the files it needs, so anything missing or damaged can be fetched again.
use crate::og::catalog::{self, Plan};
use crate::og::data;
use crate::og::hf::{self, HfFile, Kind};
use crate::og::store::{InstalledModel, Store};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const MANIFEST: &str = "studio.json";

#[derive(Serialize, Deserialize, Default)]
struct Manifest {
    revision: String,
    engine: String,
    files: Vec<HfFile>,
}

pub fn dir_for(kind: &str, repo_id: &str) -> PathBuf {
    data::models_dir().join(kind).join(repo_id.replace('/', "__"))
}

pub fn kind_of(key: &str) -> Kind {
    match key {
        "video" => Kind::Video,
        "speech" => Kind::AudioSpeech,
        "music" => Kind::AudioMusic,
        "sfx" => Kind::AudioSfx,
        "3d" => Kind::Model3d,
        _ => Kind::Image,
    }
}

fn read_manifest(dir: &Path) -> Option<Manifest> {
    let bytes = std::fs::read(dir.join(MANIFEST)).or_else(|_| std::fs::read(dir.join(data::OLD_MANIFEST))).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// A path from a repository listing that stays inside the model's folder.
fn safe(path: &str) -> bool {
    !path.is_empty()
        && !path.contains('\\')
        && !path.contains(':')
        && path.split('/').all(|p| !p.is_empty() && p != "." && p != "..")
}

fn whole(dir: &Path, f: &HfFile) -> bool {
    std::fs::metadata(dir.join(&f.path)).is_ok_and(|m| f.size == 0 || m.len() == f.size)
}

/// Fetch whatever in `files` is absent or the wrong size.
async fn fetch_missing(
    repo_id: &str,
    dir: &Path,
    files: &[HfFile],
    cancel: &Arc<AtomicBool>,
    on: &mut (dyn FnMut(String, u64, u64, u64) + Send),
) -> Result<(), String> {
    let token = crate::og::hftoken::get();
    let total: u64 = files.iter().map(|f| f.size).sum();
    let mut before = 0u64;
    for f in files {
        if !safe(&f.path) {
            return Err(format!("{repo_id} lists an unsafe file name."));
        }
        if !whole(dir, f) {
            let target = dir.join(&f.path);
            let label = format!("Fetching {}", f.path);
            crate::og::fetch::download_file(&hf::resolve_url(repo_id, &f.path), &target, token.as_deref(), cancel.clone(), |d, _, sp| {
                on(label.clone(), before + d, total, sp)
            })
            .await?;
        }
        before += f.size;
    }
    Ok(())
}

/// Download a model in full and describe it for the library.
pub async fn install(
    repo_id: String,
    kind: Kind,
    chosen: Option<String>,
    license: String,
    cancel: Arc<AtomicBool>,
    mut on: impl FnMut(String, u64, u64, u64) + Send,
) -> Result<InstalledModel, String> {
    let (revision, siblings) = hf::siblings(&repo_id).await?;
    let Plan { engine, files } = catalog::plan(&repo_id, kind, &siblings, chosen.as_deref())?;
    let dir = dir_for(kind.db_key(), &repo_id);
    let need: u64 = files.iter().filter(|f| !whole(&dir, f)).map(|f| f.size).sum();
    if let Some(free) = free_space(&dir) {
        if need > free {
            return Err(format!("Not enough disk space: {} needed, {} free.", data::fmt_bytes(need), data::fmt_bytes(free)));
        }
    }

    let mut model = InstalledModel {
        id: data::new_id(),
        name: repo_id.clone(),
        kind: kind.db_key().into(),
        engine: engine.into(),
        repo_id: repo_id.clone(),
        file_path: dir.to_string_lossy().to_string(),
        vae_path: String::new(),
        t5xxl_path: String::new(),
        clip_l_path: String::new(),
        llm_path: String::new(),
        size_bytes: files.iter().map(|f| f.size).sum(),
        license,
        added_at: data::now(),
    };

    fetch_missing(&repo_id, &dir, &files, &cancel, &mut on).await?;

    if engine == "sd_cpp" {
        let rel = files[0].path.clone();
        let fname = rel.rsplit('/').next().unwrap_or(&rel).to_string();
        model.file_path = dir.join(&rel).to_string_lossy().to_string();
        model.name = fname.clone();
        for (slot, c_name, url) in crate::og::engines::sd_cpp::companions_for_name(&fname, &repo_id) {
            let target = crate::og::engines::sd_cpp::shared_dir().join(c_name);
            if !target.is_file() {
                let label = format!("Fetching {c_name}");
                crate::og::fetch::download_file(url, &target, crate::og::hftoken::get().as_deref(), cancel.clone(), |d, t, sp| on(label.clone(), d, t, sp)).await?;
            }
            let p = target.to_string_lossy().to_string();
            match slot {
                "vae" => model.vae_path = p,
                "llm" => model.llm_path = p,
                "t5xxl" => model.t5xxl_path = p,
                "clip_l" => model.clip_l_path = p,
                _ => {}
            }
        }
    } else {
        let m = Manifest { revision, engine: engine.into(), files };
        std::fs::write(dir.join(MANIFEST), serde_json::to_vec_pretty(&m).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    }
    Ok(model)
}

fn free_space(dir: &Path) -> Option<u64> {
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks.iter().filter(|d| dir.starts_with(d.mount_point())).max_by_key(|d| d.mount_point().as_os_str().len()).map(|d| d.available_space())
}

/// Make a library entry runnable, repairing what can be repaired: missing files, a changed
/// repository, or a record written by an older version that kept only one file.
pub async fn heal(
    mut model: InstalledModel,
    cancel: Arc<AtomicBool>,
    mut on: impl FnMut(String, u64, u64, u64) + Send,
) -> Result<InstalledModel, String> {
    let kind = kind_of(&model.kind);
    let local = model.repo_id.is_empty() || model.repo_id == "local";
    let path = PathBuf::from(&model.file_path);
    if local {
        if path.exists() {
            return Ok(model);
        }
        return Err(format!("{} is gone from {}. Import it again.", model.name, model.file_path));
    }
    if model.engine == "sd_cpp" {
        if path.is_file() {
            return Ok(model);
        }
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or(&model.name).to_string();
        let (_, siblings) = hf::siblings(&model.repo_id).await?;
        let found = siblings
            .iter()
            .find(|f| f.path.rsplit('/').next() == Some(fname.as_str()))
            .ok_or_else(|| format!("{fname} is no longer published in {}.", model.repo_id))?
            .path
            .clone();
        let fresh = install(model.repo_id.clone(), kind, Some(found), model.license.clone(), cancel, on).await?;
        model.file_path = fresh.file_path;
        save(&model);
        return Ok(model);
    }

    let dir = if path.is_dir() { path.clone() } else { dir_for(&model.kind, &model.repo_id) };
    let manifest = match read_manifest(&dir) {
        Some(m) => m,
        None => {
            let (revision, siblings) = hf::siblings(&model.repo_id).await?;
            let plan = catalog::plan(&model.repo_id, kind, &siblings, None)?;
            adopt(&dir, &path, &plan.files);
            let m = Manifest { revision, engine: plan.engine.into(), files: plan.files };
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            std::fs::write(dir.join(MANIFEST), serde_json::to_vec_pretty(&m).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
            m
        }
    };
    fetch_missing(&model.repo_id, &dir, &manifest.files, &cancel, &mut on).await?;
    let dir_s = dir.to_string_lossy().to_string();
    if model.engine != manifest.engine || model.file_path != dir_s {
        model.engine = manifest.engine.clone();
        model.file_path = dir_s;
        model.size_bytes = manifest.files.iter().map(|f| f.size).sum();
        save(&model);
    }
    Ok(model)
}

/// Older versions saved one file loose in the folder; move it where the full layout expects it.
fn adopt(dir: &Path, old: &Path, files: &[HfFile]) {
    let Ok(meta) = std::fs::metadata(old) else { return };
    if !old.is_file() {
        return;
    }
    for f in files {
        let same_name = old.file_name() == Path::new(&f.path).file_name();
        let to = dir.join(&f.path);
        if same_name && meta.len() == f.size && to != old && !to.exists() {
            if let Some(p) = to.parent() {
                let _ = std::fs::create_dir_all(p);
            }
            let _ = std::fs::rename(old, to);
            return;
        }
    }
}

fn save(model: &InstalledModel) {
    if let Ok(store) = Store::open() {
        store.add_model(model);
    }
}

/// Check each file against the publisher's checksum and delete the ones that differ.
/// Returns how many were removed, so they can be fetched again.
pub async fn verify(model: &InstalledModel) -> usize {
    let Ok(hashes) = hf::checksums(&model.repo_id).await else { return 0 };
    let path = PathBuf::from(&model.file_path);
    let local: Vec<(String, PathBuf)> = if path.is_file() {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
        hashes.keys().filter(|k| k.rsplit('/').next() == Some(name.as_str())).map(|k| (k.clone(), path.clone())).collect()
    } else {
        read_manifest(&path).map(|m| m.files.iter().map(|f| (f.path.clone(), path.join(&f.path))).collect()).unwrap_or_default()
    };
    tokio::task::spawn_blocking(move || {
        let mut removed = 0;
        for (name, file) in local {
            let (Some((size, sha)), true) = (hashes.get(&name), file.is_file()) else { continue };
            if !crate::og::update::verify_sha256(&file, *size, sha) && std::fs::remove_file(&file).is_ok() {
                removed += 1;
            }
        }
        removed
    })
    .await
    .unwrap_or(0)
}

/// Bring installed repositories up to the publisher's current revision.
pub async fn update_all(cancel: Arc<AtomicBool>) {
    let Ok(store) = Store::open() else { return };
    for model in store.list_models(None) {
        let dir = PathBuf::from(&model.file_path);
        let Some(old) = read_manifest(&dir) else { continue };
        let Ok((revision, siblings)) = hf::siblings(&model.repo_id).await else { continue };
        if revision == old.revision {
            continue;
        }
        let Ok(plan) = catalog::plan(&model.repo_id, kind_of(&model.kind), &siblings, None) else { continue };
        // a file that changed keeps its old copy until the new one has fully arrived
        let mut ok = true;
        for f in plan.files.iter().filter(|f| !whole(&dir, f)) {
            if fetch_missing(&model.repo_id, &dir, std::slice::from_ref(f), &cancel, &mut |_, _, _, _| {}).await.is_err() {
                ok = false;
                break;
            }
        }
        if ok {
            let m = Manifest { revision, engine: plan.engine.into(), files: plan.files };
            if let Ok(bytes) = serde_json::to_vec_pretty(&m) {
                let _ = std::fs::write(dir.join(MANIFEST), bytes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repository_paths_cannot_climb_out() {
        assert!(safe("unet/config.json"));
        for bad in ["../x", "a/../../x", "/etc/x", "C:/x", "a\\b", ""] {
            assert!(!safe(bad), "{bad}");
        }
    }

    #[test]
    fn a_loose_file_moves_into_the_full_layout() {
        let dir = std::env::temp_dir().join(format!("og-adopt-{}", data::new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let old = dir.join("model.ckpt");
        std::fs::write(&old, b"abc").unwrap();
        adopt(&dir, &old, &[HfFile { path: "dit/model.ckpt".into(), size: 3 }]);
        assert!(dir.join("dit/model.ckpt").is_file() && !old.exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
