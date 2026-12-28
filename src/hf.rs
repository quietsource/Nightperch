//! Hugging Face browser + resumable downloader with quantization picking.
use crate::data;
use futures::SinkExt;
use regex::Regex;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::{atomic::AtomicBool, Arc};

#[derive(Clone, Debug)]
pub struct HfModel {
    pub id: String,
    pub downloads: u64,
}

#[derive(Clone, Debug)]
pub struct Variant {
    pub quant: String,
    pub files: Vec<(String, u64)>,
    pub size: u64,
}
impl Variant {
    pub fn bits_hint(&self) -> &'static str {
        let q = self.quant.to_uppercase();
        if q.starts_with("F32") {
            "lossless"
        } else if q.starts_with("F16") || q.starts_with("BF16") {
            "near-lossless"
        } else if q.starts_with("Q8") {
            "excellent"
        } else if q.starts_with("Q6") {
            "very high"
        } else if q.starts_with("Q5") {
            "high"
        } else if q.starts_with("Q4") || q.starts_with("IQ4") || q.starts_with("MXFP4") {
            "balanced"
        } else if q.starts_with("Q3") || q.starts_with("IQ3") {
            "compact"
        } else {
            "tiny"
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Detail {
    pub id: String,
    pub variants: Vec<Variant>,
    pub context_length: Option<u64>,
    pub arch: Option<String>,
    pub params: Option<u64>,
}

pub fn quant_of(path: &str) -> Option<String> {
    static RE_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
        Regex::new(r"(?i)(IQ\d_[A-Z0-9]+(?:_[A-Z0-9]+)?|MXFP4|Q\d_K_[SML]|Q\d_K|Q\d_\d|BF16|F16|F32|Q\d)").unwrap()
    });
    let re = &*RE_RE;
    let name = path.rsplit('/').next().unwrap_or(path);
    re.find(name).or_else(|| re.find(path)).map(|m| m.as_str().to_uppercase())
}

pub async fn search(query: String) -> Result<Vec<HfModel>, String> {
    let mut url = reqwest::Url::parse("https://huggingface.co/api/models").unwrap();
    {
        let mut q = url.query_pairs_mut();
        if !query.trim().is_empty() {
            q.append_pair("search", query.trim());
        }
        q.append_pair("filter", "gguf")
            .append_pair("sort", "downloads")
            .append_pair("direction", "-1")
            .append_pair("limit", "30");
    }
    let v: Value = crate::hftoken::authorize(reqwest::Client::new().get(url))
        .header("User-Agent", "Nightperch/0.1")
        .send()
        .await
        .map_err(|e| e.to_string())?
        .error_for_status()
        .map_err(refused)?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    Ok(v.as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|m| HfModel { id: m["id"].as_str().unwrap_or("").into(), downloads: m["downloads"].as_u64().unwrap_or(0) })
        .filter(|m| !m.id.is_empty())
        .collect())
}

/// The vision projector a repository offers, if its model can see: (file, bytes).
fn projector_in(v: &Value) -> Option<(String, u64)> {
    v["siblings"]
        .as_array()?
        .iter()
        .filter_map(|s| {
            let f = s["rfilename"].as_str()?;
            let low = f.to_lowercase();
            (low.ends_with(".gguf") && low.contains("mmproj"))
                .then(|| (f.to_string(), s["size"].as_u64().or_else(|| s["lfs"]["size"].as_u64()).unwrap_or(0)))
            // half precision is as good as it needs to be; otherwise the smallest
        })
        .min_by_key(|(f, size)| {
            let low = f.to_lowercase();
            (!(low.contains("f16") || low.contains("bf16")), *size)
        })
}

/// Vision files missing beside models that are already downloaded: (repository, file, bytes).
/// An error means the list could not be checked and is worth asking again another time.
pub async fn missing_projectors() -> Result<Vec<(String, String, u64)>, String> {
    let installed = tokio::task::spawn_blocking(installed).await.map_err(|e| e.to_string())?;
    let mut repos: Vec<String> = installed
        .iter()
        .filter(|(_, p, _)| crate::attach::mmproj_for(&p.to_string_lossy()).is_none())
        .filter_map(|(_, p, _)| repo_of(p))
        .collect();
    repos.sort();
    repos.dedup();
    let mut out = vec![];
    for repo in repos {
        let url = format!("https://huggingface.co/api/models/{repo}?blobs=true");
        let r = crate::hftoken::authorize(reqwest::Client::new().get(url))
            .header("User-Agent", "Nightperch/0.2")
            .send()
            .await
            .map_err(|e| e.to_string())?;
        // a folder that is not a repository after all
        if r.status().is_client_error() {
            continue;
        }
        let v: Value = r.json().await.map_err(|e| e.to_string())?;
        if let Some((file, size)) = projector_in(&v) {
            out.push((repo, file, size));
        }
    }
    Ok(out)
}

/// "owner/name" for a model kept in a folder named after its repository.
fn repo_of(model: &std::path::Path) -> Option<String> {
    let dir = model.parent()?;
    let name = dir.file_name()?.to_str()?;
    if let Some((owner, repo)) = name.split_once("__") {
        return Some(format!("{owner}/{repo}"));
    }
    let owner = dir.parent()?.file_name()?.to_str()?;
    let root = dir.parent()?.parent()?;
    (root == data::models_dir() || root == data::default_models_dir()).then(|| format!("{owner}/{name}"))
}

pub async fn detail(id: String) -> Result<Detail, String> {
    let url = format!("https://huggingface.co/api/models/{id}?blobs=true");
    let v: Value = crate::hftoken::authorize(reqwest::Client::new().get(url))
        .header("User-Agent", "Nightperch/0.1")
        .send()
        .await
        .map_err(|e| e.to_string())?
        .error_for_status()
        .map_err(refused)?
        .json()
        .await
        .map_err(|e| e.to_string())?;
    let mut by: std::collections::BTreeMap<String, Variant> = Default::default();
    let projector = projector_in(&v);
    for s in v["siblings"].as_array().cloned().unwrap_or_default() {
        let f = s["rfilename"].as_str().unwrap_or("");
        if !f.to_lowercase().ends_with(".gguf") || f.to_lowercase().contains("mmproj") {
            continue;
        }
        let size = s["size"].as_u64().or_else(|| s["lfs"]["size"].as_u64()).unwrap_or(0);
        let q = quant_of(f).unwrap_or_else(|| "GGUF".into());
        let e = by.entry(q.clone()).or_insert(Variant { quant: q, files: vec![], size: 0 });
        e.files.push((f.to_string(), size));
        e.size += size;
    }
    let mut variants: Vec<Variant> = by.into_values().collect();
    for v in variants.iter_mut() {
        v.files.sort();
        // last, so the first file stays the model itself
        if let Some(p) = &projector {
            v.files.push(p.clone());
            v.size += p.1;
        }
    }
    variants.sort_by_key(|v| v.size);
    Ok(Detail {
        id,
        variants,
        context_length: v["gguf"]["context_length"].as_u64(),
        arch: v["gguf"]["architecture"].as_str().map(String::from),
        params: v["gguf"]["total"].as_u64(),
    })
}

pub fn system_ram() -> u64 {
    let mut s = sysinfo::System::new();
    s.refresh_memory();
    s.total_memory()
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Fit {
    Gpu,
    Partial,
    Cpu,
    TooBig,
}

/// Rough working-set estimate: weights plus ~12% overhead plus room for context/KV cache.
fn need(v: &Variant) -> f64 {
    v.size as f64 * 1.12 + 1.2e9
}

/// How a quant would run on this PC. `vram`/`ram` in bytes (vram 0 = no usable GPU).
pub fn fit(v: &Variant, vram: u64, ram: u64) -> Fit {
    if v.size == 0 {
        return Fit::TooBig;
    }
    if vram > 0 && need(v) <= vram as f64 * 0.94 {
        return Fit::Gpu;
    }
    if need(v) <= ram as f64 * 0.75 {
        return if vram > 0 { Fit::Partial } else { Fit::Cpu };
    }
    Fit::TooBig
}

/// Best-quality quant that runs fully on the GPU; otherwise a balanced one that fits in RAM.
pub fn recommend(variants: &[Variant], ram: u64, vram: u64) -> Option<String> {
    let quality = [
        "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "IQ4_XS", "Q4_0", "Q3_K_L", "Q3_K_M", "IQ3_M",
        "Q3_K_S", "Q2_K",
    ];
    let balanced = ["Q4_K_M", "Q4_K_S", "IQ4_XS", "Q4_0", "Q5_K_M", "Q3_K_M", "Q3_K_S", "Q2_K"];
    for p in quality {
        if let Some(v) = variants.iter().find(|v| v.quant == p && fit(v, vram, ram) == Fit::Gpu) {
            return Some(v.quant.clone());
        }
    }
    if let Some(v) = variants.iter().filter(|v| fit(v, vram, ram) == Fit::Gpu).max_by_key(|v| v.size) {
        return Some(v.quant.clone());
    }
    for p in balanced {
        if let Some(v) = variants.iter().find(|v| v.quant == p && matches!(fit(v, vram, ram), Fit::Partial | Fit::Cpu))
        {
            return Some(v.quant.clone());
        }
    }
    variants.iter().filter(|v| v.size > 0).min_by_key(|v| v.size).map(|v| v.quant.clone())
}

pub fn human(b: u64) -> String {
    let b = b as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else {
        format!("{:.0} KB", b / 1e3)
    }
}
pub fn short_num(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1000 {
        format!("{:.1}K", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

#[derive(Clone, Debug)]
pub enum DlEvent {
    Progress { done: u64, total: u64 },
    Done(PathBuf),
    Error(String),
}

/// Hugging Face's refusals, said in a way that says what to do.
fn refused(e: reqwest::Error) -> String {
    match e.status().map(|s| s.as_u16()) {
        Some(401 | 403) => "Hugging Face refused the request. Check the token in Settings.".into(),
        Some(429) => {
            "Hugging Face is limiting requests. Wait a little, or add a token in Settings to raise the limit.".into()
        }
        _ => e.to_string(),
    }
}

/// The last part of a repository path. Anything Windows reads as a folder or drive is cut too, so a
/// repository cannot choose where its file lands.
fn file_name(f: &str) -> &str {
    f.rsplit(['/', '\\', ':']).next().unwrap_or(f)
}

/// Bytes of a model's files already on disk, finished or partial.
pub fn on_disk(repo: &str, files: &[(String, u64)]) -> u64 {
    let dir = dest_dir(repo);
    files
        .iter()
        .map(|(f, _)| {
            let p = dir.join(file_name(f));
            std::fs::metadata(&p).map(|m| m.len()).unwrap_or_else(|_| crate::fetch::downloaded(&p))
        })
        .sum()
}

/// Remove what a cancelled download left unfinished.
pub fn discard(repo: &str, files: &[(String, u64)]) {
    let dir = dest_dir(repo);
    for (f, _) in files {
        crate::fetch::discard(&dir.join(file_name(f)));
    }
}

pub fn dest_dir(repo: &str) -> PathBuf {
    // a repository already on disk keeps its folder, whichever way it is laid out
    for root in [data::models_dir(), data::default_models_dir()] {
        for d in [root.join(repo.replace('/', "__")), root.join(repo)] {
            if std::fs::read_dir(&d)
                .is_ok_and(|r| r.flatten().any(|f| f.file_name().to_string_lossy().to_lowercase().ends_with(".gguf")))
            {
                return d;
            }
        }
    }
    let d = data::models_dir().join(repo.replace('/', "__"));
    let _ = std::fs::create_dir_all(&d);
    d
}

pub fn download(
    repo: String,
    files: Vec<(String, u64)>,
    cancel: Arc<AtomicBool>,
) -> impl futures::Stream<Item = DlEvent> {
    let dir = dest_dir(&repo);
    let items = files
        .iter()
        .map(|(file, size)| Item {
            url: format!("https://huggingface.co/{repo}/resolve/main/{file}"),
            repo: repo.clone(),
            name: file_name(file).to_string(),
            target: dir.join(file_name(file)),
            size: *size,
            have: false,
        })
        .collect();
    fetch_all(items, cancel)
}

struct Item {
    url: String,
    repo: String,
    name: String,
    target: PathBuf,
    size: u64,
    have: bool,
}

fn fetch_all(files: Vec<Item>, cancel: Arc<AtomicBool>) -> impl futures::Stream<Item = DlEvent> {
    iced::stream::channel(32, async move |mut out: futures::channel::mpsc::Sender<DlEvent>| {
        let total: u64 = files.iter().map(|f| f.size).sum();
        let mut done_prev: u64 = 0;
        let token = crate::hftoken::get();
        let first = files.first().map(|f| f.target.clone()).unwrap_or_default();
        for Item { url, repo, name, target, size, have } in &files {
            if *have || (*size > 0 && std::fs::metadata(target).is_ok_and(|m| m.len() == *size)) {
                done_prev += size;
                continue;
            }
            if let Some(dir) = target.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let mut told = out.clone();
            // a full channel drops a progress report, never the download
            let mut progress = move |got: u64| {
                let _ = told.try_send(DlEvent::Progress { done: done_prev + got, total });
            };
            if let Err(e) = crate::fetch::file(url, token.as_deref(), *size, target, &cancel, &mut progress).await {
                let e = match (e.starts_with("access refused"), token.is_some()) {
                    (true, false) => format!("{repo} is gated or private. Accept its terms on huggingface.co, then add your token in Settings."),
                    (true, true) => format!("Your token has no access to {repo}. Accept its terms on huggingface.co with the same account."),
                    _ => format!("{name}: {e}"),
                };
                let _ = out.send(DlEvent::Error(e)).await;
                return;
            }
            done_prev += std::fs::metadata(target).map(|m| m.len()).unwrap_or(*size);
        }
        let _ = out.send(DlEvent::Progress { done: total, total }).await;
        let _ = out.send(DlEvent::Done(first)).await;
    })
}

// ------------------------------------------------- Nightperch Engine models
// The app downloads these into the engine's own store, under the names the engine looks for, so
// that all the engine is left to do is check them.

/// One file of an engine model.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EngFile {
    pub repo: String,
    pub rev: String,
    pub path: String,
    pub size: u64,
    pub sha: String,
}
impl EngFile {
    fn repo_dir(&self) -> PathBuf {
        crate::engine::engine_models_dir().join("hub").join(format!("models--{}", self.repo.replace('/', "--")))
    }
    fn target(&self) -> PathBuf {
        self.repo_dir().join("blobs").join(format!("lfs-sha256-{}", self.sha))
    }
    /// Whether the engine already keeps this file in a snapshot.
    fn published(&self) -> bool {
        std::fs::read_dir(self.repo_dir().join("snapshots")).is_ok_and(|d| {
            d.flatten().any(|s| std::fs::metadata(s.path().join(&self.path)).is_ok_and(|m| m.len() == self.size))
        })
    }
}

/// Which of a repository's files `path` stands for: itself, or every shard of a split model.
fn wanted(path: &str, file: &str) -> bool {
    if path == file {
        return true;
    }
    let Some((stem, of)) = path.strip_suffix(".gguf").and_then(|p| p.rsplit_once("-00001-of-")) else { return false };
    file.strip_suffix(".gguf")
        .and_then(|f| f.strip_prefix(stem))
        .and_then(|f| f.strip_prefix('-'))
        .and_then(|f| f.split_once("-of-"))
        .is_some_and(|(n, m)| m == of && n.len() == of.len() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// The sizes and checksums of `want`, each a (repository, revision, path).
pub async fn engine_files(want: Vec<(String, String, String)>) -> Result<Vec<EngFile>, String> {
    let client = reqwest::Client::builder()
        .user_agent("Nightperch")
        .connect_timeout(std::time::Duration::from_secs(20))
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .map_err(|e| e.to_string())?;
    let mut out: Vec<EngFile> = vec![];
    for (repo, rev, path) in want {
        let folder = path.rsplit_once('/').map(|p| format!("/{}", p.0)).unwrap_or_default();
        let mut found = false;
        // a pinned revision that has gone is looked for on main, as the engine does
        for rev in [rev.as_str(), "main"] {
            let mut next = Some(format!("https://huggingface.co/api/models/{repo}/tree/{rev}{folder}"));
            while let Some(url) = next.take() {
                let r = crate::hftoken::authorize(client.get(url))
                    .send()
                    .await
                    .map_err(|e| format!("couldn't reach Hugging Face: {e}"))?;
                if r.status() == reqwest::StatusCode::NOT_FOUND {
                    break;
                }
                let r = r.error_for_status().map_err(refused)?;
                next = r
                    .headers()
                    .get(reqwest::header::LINK)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|l| l.split(',').find(|p| p.contains("rel=\"next\"")))
                    .and_then(|p| Some(p.split_once('<')?.1.split_once('>')?.0.to_string()));
                let v: Value = r.json().await.map_err(|e| e.to_string())?;
                for f in v.as_array().into_iter().flatten() {
                    let (Some(p), Some(sha), Some(size)) =
                        (f["path"].as_str(), f["lfs"]["oid"].as_str(), f["lfs"]["size"].as_u64())
                    else {
                        continue;
                    };
                    if !wanted(&path, p) {
                        continue;
                    }
                    found = true;
                    if !out.iter().any(|o| o.sha == sha && o.repo == repo) {
                        out.push(EngFile {
                            repo: repo.clone(),
                            rev: rev.to_string(),
                            path: p.to_string(),
                            size,
                            sha: sha.to_string(),
                        });
                    }
                }
            }
            if found {
                break;
            }
        }
        if !found {
            return Err(format!("{repo} no longer has {path}"));
        }
    }
    Ok(out)
}

pub fn engine_download(files: Vec<EngFile>, cancel: Arc<AtomicBool>) -> impl futures::Stream<Item = DlEvent> {
    let items = files
        .iter()
        .map(|f| Item {
            url: format!("https://huggingface.co/{}/resolve/{}/{}", f.repo, f.rev, f.path),
            repo: f.repo.clone(),
            name: file_name(&f.path).to_string(),
            target: f.target(),
            size: f.size,
            have: f.published(),
        })
        .collect();
    fetch_all(items, cancel)
}

/// Take over what the engine's own downloader had fetched of these files: the part it vouches for
/// is a plain start of the file, which the downloader carries on from (and checks at the end).
pub fn engine_adopt(files: &[EngFile]) {
    for f in files {
        let target = f.target();
        let beside = |s: &str| {
            let mut p = target.clone().into_os_string();
            p.push(s);
            PathBuf::from(p)
        };
        let (partial, record) = (beside(".incomplete"), beside(".integrity"));
        if target.exists() || crate::fetch::partial(&target).exists() {
            continue;
        }
        let Some(done) = std::fs::read(&record)
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .and_then(|v| v["completed_bytes"].as_u64())
        else {
            continue;
        };
        let Ok(file) = std::fs::OpenOptions::new().write(true).open(&partial) else { continue };
        if done == 0
            || done >= f.size
            || file.metadata().map(|m| m.len()).unwrap_or(0) < done
            || file.set_len(done).is_err()
        {
            continue;
        }
        drop(file);
        if std::fs::rename(&partial, beside(".part")).is_ok() {
            let _ = std::fs::remove_file(&record);
        }
    }
}

pub fn engine_on_disk(files: &[EngFile]) -> u64 {
    files
        .iter()
        .map(|f| {
            if f.published() {
                f.size
            } else {
                std::fs::metadata(f.target()).map(|m| m.len()).unwrap_or_else(|_| crate::fetch::downloaded(&f.target()))
            }
        })
        .sum()
}

/// Remove what a cancelled engine download left: unfinished files, and whole ones the engine has
/// not taken in (those it has keep a record beside them).
pub fn engine_discard(files: &[EngFile]) {
    for f in files {
        let target = f.target();
        crate::fetch::discard(&target);
        let mut record = target.clone().into_os_string();
        record.push(".integrity");
        if !std::path::Path::new(&record).exists() {
            let _ = std::fs::remove_file(&target);
        }
    }
}

/// Models already on disk: (display name, first-file path, bytes). Indexes the chosen models
/// folder recursively (HF-style, LM Studio-style `publisher/repo/file.gguf`, or loose files),
/// plus the built-in folder so earlier downloads stay usable.
pub fn installed() -> Vec<(String, PathBuf, u64)> {
    let mut roots = vec![data::models_dir()];
    let def = data::default_models_dir();
    if !roots.contains(&def) {
        roots.push(def);
    }
    static SPLIT_RE: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"-(\d{5})-of-\d{5}\.gguf$").unwrap());
    let split = &*SPLIT_RE;
    let mut out: Vec<(String, PathBuf, u64)> = vec![];
    for root in roots {
        for e in walkdir::WalkDir::new(&root).follow_links(true).into_iter().filter_map(|e| e.ok()) {
            let p = e.path();
            if !e.file_type().is_file() {
                continue;
            }
            if p.components()
                .any(|c| ["perchcore", "nightperch-engine", "cypher-engine"].iter().any(|n| c.as_os_str() == *n))
            {
                continue;
            }
            let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
            let low = n.to_lowercase();
            if !low.ends_with(".gguf") || low.contains("mmproj") {
                continue;
            }
            if out.iter().any(|(_, q, _)| q == p) {
                continue;
            }
            // for split models only list the first shard
            if let Some(c) = split.captures(&n) {
                if &c[1] != "00001" {
                    continue;
                }
            }
            let mut size = e.metadata().map(|m| m.len()).unwrap_or(0);
            if n.contains("-00001-of-") {
                let prefix = n.split("-00001-of-").next().unwrap();
                size = std::fs::read_dir(p.parent().unwrap())
                    .map(|d| {
                        d.filter_map(|x| x.ok())
                            .filter(|x| x.file_name().to_string_lossy().starts_with(prefix))
                            .map(|x| x.metadata().map(|m| m.len()).unwrap_or(0))
                            .sum()
                    })
                    .unwrap_or(size);
            }
            let rel: Vec<String> = p
                .strip_prefix(&root)
                .ok()
                .map(|r| r.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect())
                .unwrap_or_default();
            let owner = match rel.len() {
                0 | 1 => String::new(),
                2 => rel[0].replace("__", "/"),
                _ => format!("{}/{}", rel[0], rel[1]),
            };
            let stem = n.trim_end_matches(".gguf").trim_end_matches(".GGUF");
            out.push((
                if owner.is_empty() { stem.to_string() } else { format!("{owner} · {stem}") },
                p.to_path_buf(),
                size,
            ));
        }
    }
    out.sort_by_key(|a| a.0.to_lowercase());
    out
}

/// Human-friendly model name from a repo/file/path string: ("Qwen2.5 3B Instruct", "Q4_K_M").
pub fn pretty(raw: &str) -> (String, String) {
    let mut t = raw.rsplit(" · ").next().unwrap_or(raw).trim().to_string();
    if let Some(i) = t.rfind(['/', '\\']) {
        t = t[i + 1..].to_string();
    }
    if t.to_lowercase().ends_with(".gguf") {
        t.truncate(t.len() - 5);
    }
    // split downloads: "…-00001-of-00004" is not part of the name
    static PART_RE: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"(?i)[-_.]\d{5}[-_. ]of[-_. ]\d{5}$").unwrap());
    if let Some(m) = PART_RE.find(&t) {
        t.truncate(m.start());
    }
    let mut quant = String::new();
    static QRE_RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
        Regex::new(r"(?i)[-_.]((?:UD-)?(?:IQ|Q)\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4)$").unwrap()
    });
    let qre = &*QRE_RE;
    if let Some(c) = qre.captures(&t) {
        quant = c[1].to_uppercase();
        let n = c.get(0).unwrap().start();
        t.truncate(n);
    }
    for suf in ["-GGUF", "-gguf", "_GGUF", "_gguf"] {
        if let Some(x) = t.strip_suffix(suf) {
            t = x.to_string();
        }
    }
    static SIZE_RE: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"^(\d+(\.\d+)?[bkm]|[ae]\d+(\.\d+)?b)$").unwrap());
    let size = &*SIZE_RE;
    let words: Vec<String> = t
        .split(['-', '_'])
        .filter(|w| !w.is_empty() && !w.eq_ignore_ascii_case("gguf"))
        .map(|w| {
            let l = w.to_lowercase();
            if size.is_match(&l) {
                return w.to_uppercase();
            }
            match l.as_str() {
                "gpt" | "oss" | "it" | "vl" | "llm" | "glm" | "ai" | "ocr" | "tts" | "moe" => {
                    return if l == "moe" { "MoE".into() } else { w.to_uppercase() }
                }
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

#[cfg(test)]
mod engine_tests {
    #[test]
    fn a_split_model_stands_for_all_its_shards_and_nothing_else() {
        let first = "Q4/big-00001-of-00003.gguf";
        for n in ["00001", "00002", "00003"] {
            assert!(super::wanted(first, &format!("Q4/big-{n}-of-00003.gguf")));
        }
        assert!(!super::wanted(first, "Q4/big-00001-of-00004.gguf"));
        assert!(!super::wanted(first, "Q4/bigger-00001-of-00003.gguf"));
        assert!(!super::wanted("small.gguf", "small-mmproj.gguf"));
    }
}
