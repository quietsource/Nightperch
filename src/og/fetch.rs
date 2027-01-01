//! Multi-connection resumable downloader.
//! The Bearer token is sent ONLY to the original host (huggingface.co), never to storage redirects.
use futures::{stream::FuturesUnordered, StreamExt};
use reqwest::{header, StatusCode, Url};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

const CONNECTIONS: u64 = 16;
const PIECE: u64 = 32 << 20;
const SPLIT: u64 = 8 << 20;
const WRITE: usize = 1 << 20;
const PATIENCE: u32 = 12;

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Piece {
    pos: u64,
    end: u64,
    #[serde(skip)]
    users: u8,
}

#[derive(Serialize, Deserialize)]
struct Saved {
    size: u64,
    etag: String,
    pieces: Vec<Piece>,
}

struct State {
    pieces: Vec<Piece>,
    url: Url,
    failures: u32,
}

pub fn partial(target: &Path) -> PathBuf {
    beside(target, ".chunks")
}
fn map(target: &Path) -> PathBuf {
    beside(target, ".chunks.map")
}
fn beside(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}
fn saved(target: &Path) -> Option<Saved> {
    serde_json::from_slice(&std::fs::read(map(target)).ok()?).ok()
}

#[cfg(windows)]
fn write_at(f: &File, mut data: &[u8], mut at: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !data.is_empty() {
        let n = f.seek_write(data, at)?;
        if n == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        data = &data[n..];
        at += n as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn write_at(f: &File, data: &[u8], at: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(f, data, at)
}

#[cfg(windows)]
fn sparse(f: &File) {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::{Ioctl::FSCTL_SET_SPARSE, IO::DeviceIoControl};
    let mut returned = 0u32;
    unsafe {
        DeviceIoControl(
            f.as_raw_handle() as _,
            FSCTL_SET_SPARSE,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            &mut returned,
            std::ptr::null_mut(),
        );
    }
}

#[cfg(not(windows))]
fn sparse(_: &File) {}

fn same_origin(a: &Url, b: &Url) -> bool {
    a.origin() == b.origin()
}

struct Origin<'a> {
    client: reqwest::Client,
    url: Url,
    token: Option<&'a str>,
}

async fn resolve(o: &Origin<'_>) -> Result<(Url, u64, String), String> {
    let (mut url, mut etag, mut linked) = (o.url.clone(), String::new(), 0u64);
    for _ in 0..8 {
        let mut req = o.client.get(url.clone()).header(header::RANGE, "bytes=0-0");
        if let (Some(t), true) = (o.token, same_origin(&url, &o.url)) {
            req = req.bearer_auth(t);
        }
        let r = req.send().await.map_err(|e| e.to_string())?;
        let text = |k: &str| r.headers().get(k).and_then(|v| v.to_str().ok()).map(str::to_string);
        if etag.is_empty() {
            etag = text("x-linked-etag").unwrap_or_default();
        }
        if linked == 0 {
            linked = text("x-linked-size").and_then(|s| s.parse().ok()).unwrap_or(0);
        }
        let status = r.status();
        if status.is_redirection() {
            let to = text("location").ok_or("a redirect that leads nowhere")?;
            url = url.join(&to).map_err(|e| e.to_string())?;
            continue;
        }
        if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
            return Err(format!("access refused ({status})"));
        }
        if !status.is_success() {
            return Err(format!("HTTP {status}"));
        }
        let total = text("content-range")
            .and_then(|c| c.rsplit('/').next()?.parse().ok())
            .or_else(|| r.content_length())
            .unwrap_or(linked);
        if etag.is_empty() {
            etag = text("etag").unwrap_or_default();
        }
        return Ok((url, total, etag));
    }
    Err("too many redirects".into())
}

fn take(pieces: &mut Vec<Piece>) -> Option<usize> {
    let left = |p: &Piece| p.end.saturating_sub(p.pos);
    if let Some(i) = pieces.iter().position(|p| p.users == 0 && left(p) > 0) {
        pieces[i].users = 1;
        return Some(i);
    }
    let i = (0..pieces.len()).max_by_key(|&i| left(&pieces[i]))?;
    if left(&pieces[i]) >= SPLIT {
        let (mid, end) = (pieces[i].pos + left(&pieces[i]) / 2, pieces[i].end);
        pieces[i].end = mid;
        pieces.push(Piece { pos: mid, end, users: 1 });
        return Some(pieces.len() - 1);
    }
    None
}

fn save_map(target: &Path, size: u64, etag: &str, state: &State) {
    let s = Saved {
        size,
        etag: etag.to_string(),
        pieces: state.pieces.iter().filter(|p| p.end > p.pos).copied().collect(),
    };
    if let Ok(bytes) = serde_json::to_vec(&s) {
        let tmp = beside(target, ".chunks.map.tmp");
        if std::fs::write(&tmp, bytes).is_ok() {
            let _ = std::fs::rename(&tmp, map(target));
        }
    }
}

/// Download `url` into `target` with resume support.
/// `on_progress(downloaded_bytes, total_bytes, bytes_per_sec)` is invoked periodically.
pub async fn download_file<F>(
    url_str: &str,
    target: &Path,
    token: Option<&str>,
    cancel: Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<u64, String>
where
    F: FnMut(u64, u64, u64),
{
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .user_agent("OpenGeneration/0.1")
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| e.to_string())?;
    let origin_url = Url::parse(url_str).map_err(|e| e.to_string())?;
    let origin = Origin { client: client.clone(), url: origin_url.clone(), token };
    let (resolved_url, total, etag) = resolve(&origin).await?;
    if total == 0 {
        return Err("remote server did not report file size".into());
    }

    let part_path = partial(target);
    let pieces = match saved(target) {
        Some(s) if s.size == total && (etag.is_empty() || s.etag == etag) && part_path.exists() => {
            s.pieces.into_iter().filter(|p| p.end > p.pos).map(|mut p| { p.users = 0; p }).collect()
        }
        _ => {
            let mut ps = Vec::new();
            let mut at = 0u64;
            while at < total {
                let end = (at + PIECE).min(total);
                ps.push(Piece { pos: at, end, users: 0 });
                at = end;
            }
            ps
        }
    };

    if pieces.is_empty() && part_path.exists() {
        std::fs::rename(&part_path, target).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(map(target));
        return Ok(total);
    }

    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .open(&part_path)
        .map_err(|e| e.to_string())?;
    sparse(&file);
    let file = Arc::new(file);
    let state = Arc::new(Mutex::new(State { pieces, url: resolved_url, failures: 0 }));

    let workers = CONNECTIONS.min(((total + PIECE - 1) / PIECE).max(1)) as usize;
    let (tx, mut rx) = tokio::sync::mpsc::channel::<u64>(256);
    let mut futs = FuturesUnordered::new();

    for _ in 0..workers {
        let state = state.clone();
        let file = file.clone();
        let client = client.clone();
        let cancel = cancel.clone();
        let tx = tx.clone();
        let origin_url = origin_url.clone();
        let token = token.map(str::to_string);
        let etag = etag.clone();
        let target = target.to_path_buf();

        futs.push(tokio::spawn(async move {
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".to_string());
                }
                let (idx, start, end, cur_url) = {
                    let mut st = state.lock().unwrap();
                    let Some(i) = take(&mut st.pieces) else { break };
                    (i, st.pieces[i].pos, st.pieces[i].end, st.url.clone())
                };
                if start >= end {
                    continue;
                }
                let mut req = client.get(cur_url.clone()).header(header::RANGE, format!("bytes={start}-{}", end - 1));
                if let (Some(t), true) = (token.as_deref(), same_origin(&cur_url, &origin_url)) {
                    req = req.bearer_auth(t);
                }
                let resp = match req.send().await {
                    Ok(r) if r.status().is_success() || r.status() == StatusCode::PARTIAL_CONTENT => r,
                    Ok(r) => {
                        let mut st = state.lock().unwrap();
                        st.pieces[idx].users = st.pieces[idx].users.saturating_sub(1);
                        st.failures += 1;
                        if st.failures > PATIENCE {
                            save_map(&target, total, &etag, &st);
                            return Err(format!("HTTP {}", r.status()));
                        }
                        continue;
                    }
                    Err(e) => {
                        let mut st = state.lock().unwrap();
                        st.pieces[idx].users = st.pieces[idx].users.saturating_sub(1);
                        st.failures += 1;
                        if st.failures > PATIENCE {
                            save_map(&target, total, &etag, &st);
                            return Err(e.to_string());
                        }
                        continue;
                    }
                };

                let mut stream = resp.bytes_stream();
                let mut buf = Vec::with_capacity(WRITE);
                let mut offset = start;
                while let Some(chunk) = stream.next().await {
                    if cancel.load(Ordering::Relaxed) {
                        let mut st = state.lock().unwrap();
                        st.pieces[idx].pos = offset.min(st.pieces[idx].end);
                        st.pieces[idx].users = 0;
                        save_map(&target, total, &etag, &st);
                        return Err("Cancelled".to_string());
                    }
                    let chunk = match chunk {
                        Ok(c) => c,
                        Err(e) => {
                            let mut st = state.lock().unwrap();
                            st.pieces[idx].pos = offset.min(st.pieces[idx].end);
                            st.pieces[idx].users = st.pieces[idx].users.saturating_sub(1);
                            st.failures += 1;
                            save_map(&target, total, &etag, &st);
                            if st.failures > PATIENCE {
                                return Err(e.to_string());
                            }
                            break;
                        }
                    };
                    let cur_end = state.lock().unwrap().pieces[idx].end;
                    if offset >= cur_end {
                        break;
                    }
                    let rem = (cur_end - offset) as usize;
                    let take_len = chunk.len().min(rem);
                    buf.extend_from_slice(&chunk[..take_len]);
                    if buf.len() >= WRITE || offset + buf.len() as u64 >= cur_end {
                        let data = std::mem::take(&mut buf);
                        let len = data.len() as u64;
                        let f = file.clone();
                        let at = offset;
                        tokio::task::spawn_blocking(move || write_at(&f, &data, at))
                            .await
                            .map_err(|e| e.to_string())?
                            .map_err(|e| e.to_string())?;
                        offset += len;
                        let mut st = state.lock().unwrap();
                        st.pieces[idx].pos = offset.min(st.pieces[idx].end);
                        let _ = tx.try_send(len);
                    }
                    if offset >= cur_end {
                        break;
                    }
                }
                if !buf.is_empty() {
                    let cur_end = state.lock().unwrap().pieces[idx].end;
                    if offset < cur_end {
                        let keep = ((cur_end - offset) as usize).min(buf.len());
                        buf.truncate(keep);
                        let len = buf.len() as u64;
                        let f = file.clone();
                        let at = offset;
                        tokio::task::spawn_blocking(move || write_at(&f, &buf, at))
                            .await
                            .map_err(|e| e.to_string())?
                            .map_err(|e| e.to_string())?;
                        offset += len;
                        let mut st = state.lock().unwrap();
                        st.pieces[idx].pos = offset.min(st.pieces[idx].end);
                        save_map(&target, total, &etag, &st);
                        let _ = tx.try_send(len);
                    }
                }
                let mut st = state.lock().unwrap();
                st.pieces[idx].users = st.pieces[idx].users.saturating_sub(1);
                save_map(&target, total, &etag, &st);
            }
            Ok::<(), String>(())
        }));
    }
    drop(tx);

    let t0 = Instant::now();
    let mut initial = {
        let st = state.lock().unwrap();
        total.saturating_sub(st.pieces.iter().map(|p| p.end.saturating_sub(p.pos)).sum())
    };
    let mut received = 0u64;
    let mut last_tick = Instant::now();
    while let Some(n) = rx.recv().await {
        received += n;
        if last_tick.elapsed() >= Duration::from_millis(120) {
            let elapsed = t0.elapsed().as_secs_f64().max(0.001);
            let speed = (received as f64 / elapsed) as u64;
            on_progress((initial + received).min(total), total, speed);
            last_tick = Instant::now();
        }
    }
    initial = initial.saturating_add(received);
    on_progress(initial.min(total), total, 0);

    let mut first_err = None;
    while let Some(res) = futs.next().await {
        match res {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e.to_string());
                }
            }
        }
    }
    drop(file);
    let remaining: u64 = state.lock().unwrap().pieces.iter().map(|p| p.end.saturating_sub(p.pos)).sum();
    if remaining == 0 && !cancel.load(Ordering::Relaxed) {
        if target.exists() {
            let _ = std::fs::remove_file(target);
        }
        std::fs::rename(&part_path, target).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_file(map(target));
        return Ok(total);
    }
    if let Some(e) = first_err {
        return Err(e);
    }
    if target.exists() {
        let _ = std::fs::remove_file(target);
    }
    std::fs::rename(&part_path, target).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(map(target));
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_origin_check_blocks_redirects() {
        let hf = Url::parse("https://huggingface.co/repo/resolve/main/model.gguf").unwrap();
        let hf_api = Url::parse("https://huggingface.co/api/models").unwrap();
        let cdn = Url::parse("https://cdn-lfs.huggingface.co/blob/123").unwrap();
        assert!(same_origin(&hf, &hf_api));
        assert!(!same_origin(&hf, &cdn));
    }

    #[test]
    fn take_splits_large_remaining_piece() {
        let mut pieces = vec![Piece { pos: 0, end: 64 << 20, users: 1 }];
        let i = take(&mut pieces).unwrap();
        assert_eq!(i, 1);
        assert_eq!(pieces[0].end, 32 << 20);
        assert_eq!(pieces[1].pos, 32 << 20);
        assert_eq!(pieces[1].end, 64 << 20);
    }
}
