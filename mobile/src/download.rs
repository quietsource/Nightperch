//! Model downloads: the desktop's downloader, then a check of the whole file.
use crate::core::{emit, Event};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

static STOPS: Mutex<Option<HashMap<String, Arc<AtomicBool>>>> = Mutex::new(None);

pub struct File {
    pub url: String,
    pub save_as: String,
    pub size: u64,
    pub sha256: String,
}

pub fn file(repo: &str, revision: &str, path: &str, save_as: &str, size: u64, sha256: &str) -> File {
    File {
        url: format!("https://huggingface.co/{repo}/resolve/{revision}/{path}"),
        save_as: save_as.to_string(),
        size,
        sha256: sha256.to_string(),
    }
}

pub fn cancel(name: &str) {
    if let Some(stop) = STOPS.lock().unwrap_or_else(|p| p.into_inner()).as_ref().and_then(|m| m.get(name)) {
        stop.store(true, Ordering::SeqCst);
    }
}

/// Fetch a model and what goes with it, reporting under `name`.
pub fn start(name: String, files: Vec<File>) {
    let stop = Arc::new(AtomicBool::new(false));
    STOPS.lock().unwrap_or_else(|p| p.into_inner()).get_or_insert_with(HashMap::new).insert(name.clone(), stop.clone());
    let core = crate::core::get();
    core.rt.spawn(async move {
        let total: u64 = files.iter().map(|f| f.size).sum();
        let mut before = 0;
        let token = crate::hftoken::get();
        let mut failed = None;
        let _ = crate::bridge::call("busy", serde_json::json!({ "on": true }));
        for f in files {
            let target = crate::local::models_dir().join(&f.save_as);
            if !target.is_file() {
                let mut last = std::time::Instant::now();
                let got = crate::fetch::file(&f.url, token.as_deref(), f.size, &target, &stop, &mut |n| {
                    if last.elapsed().as_millis() > 400 {
                        last = std::time::Instant::now();
                        emit(Event::Progress { file: name.clone(), done: before + n, total });
                    }
                })
                .await;
                let checked = match got {
                    Ok(()) if !f.sha256.is_empty() => crate::fetch::require_sha256(&target, &f.sha256).await,
                    other => other,
                };
                if let Err(e) = checked {
                    failed = Some(e);
                    break;
                }
            }
            before += f.size;
        }
        let _ = crate::bridge::call("busy", serde_json::json!({ "on": false }));
        emit(Event::Downloaded { file: name, error: failed });
    });
}

/// Search Hugging Face for models in the format the phone runs.
pub async fn search(query: String) -> Result<Vec<String>, String> {
    let url = reqwest::Url::parse_with_params(
        "https://huggingface.co/api/models",
        &[("search", query.as_str()), ("filter", "gguf"), ("sort", "downloads"), ("limit", "20")],
    )
    .map_err(|e| e.to_string())?;
    let v = get(url.as_str()).await?;
    Ok(v.as_array().into_iter().flatten().filter_map(|m| m["id"].as_str().map(String::from)).collect())
}

/// The model files of a repository, smallest first, with its vision projector if it has one.
pub async fn files(repo: String) -> Result<Vec<(String, Vec<(String, u64, String)>)>, String> {
    let v = get(&format!("https://huggingface.co/api/models/{repo}/tree/main")).await?;
    let all: Vec<(String, u64, String)> = v
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|f| {
            let path = f["path"].as_str()?;
            (path.ends_with(".gguf") && !path.contains("-of-"))
                .then(|| (path.to_string(), f["size"].as_u64().unwrap_or(0), f["lfs"]["oid"].as_str().unwrap_or("").to_string()))
        })
        .collect();
    let projector = all.iter().filter(|f| f.0.contains("mmproj")).min_by_key(|f| f.1).cloned();
    let mut models: Vec<_> = all
        .into_iter()
        .filter(|f| !f.0.contains("mmproj"))
        .map(|f| {
            let mut set = vec![f.clone()];
            set.extend(projector.clone());
            (f.0, set)
        })
        .collect();
    models.sort_by_key(|m| m.1[0].1);
    Ok(models)
}

async fn get(url: &str) -> Result<Value, String> {
    let r = crate::hftoken::authorize(crate::llm::http().get(url).header("User-Agent", "Nightperch"))
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !r.status().is_success() {
        return Err(format!("Hugging Face answered HTTP {}", r.status()));
    }
    r.json().await.map_err(|e| e.to_string())
}
