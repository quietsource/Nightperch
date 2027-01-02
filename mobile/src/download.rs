//! Model downloads: the desktop's downloader, then a check of the whole file.
use crate::core::{emit, Event};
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
        let mut failed = None;
        let _ = crate::bridge::call("busy", serde_json::json!({ "on": true }));
        for f in files {
            let target = crate::local::models_dir().join(&f.save_as);
            if !target.is_file() {
                let mut last = std::time::Instant::now();
                let got = crate::fetch::file(&f.url, None, f.size, &target, &stop, &mut |n| {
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
