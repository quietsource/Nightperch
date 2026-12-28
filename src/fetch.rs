//! Downloading one large file over many connections.
//!
//! The file is a list of byte ranges still wanted. Each connection takes the next one; a
//! connection with nothing left to take splits the range with the most still to go and takes
//! its far half, and near the end it fetches a lagging one's remainder as well, whichever
//! arrives first, so one slow connection never decides when the file is done. What is still
//! wanted is saved beside the partial file, after the data itself has reached the disk, so a
//! download picks up where it stopped. The token is sent to the origin only, never to the
//! storage server it redirects to.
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
/// The ranges a new download is cut into.
const PIECE: u64 = 32 << 20;
/// A range with less than this to go is left to the connection that has it.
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

/// How much of an unfinished file is here, counting what a single-connection download left.
pub fn downloaded(target: &Path) -> u64 {
    match saved(target) {
        Some(s) if partial(target).exists() => {
            s.size.saturating_sub(s.pieces.iter().map(|p| p.end.saturating_sub(p.pos)).sum())
        }
        _ => std::fs::metadata(beside(target, ".part")).map(|m| m.len()).unwrap_or(0),
    }
}

/// Throw away everything unfinished.
pub fn discard(target: &Path) {
    for p in [partial(target), map(target), beside(target, ".part")] {
        let _ = std::fs::remove_file(p);
    }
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

/// Writing far into a new file makes NTFS write zeros over everything before it first, which
/// stops every connection for seconds. A sparse file has no such gap to fill.
#[cfg(windows)]
fn sparse(f: &File) {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::{Ioctl::FSCTL_SET_SPARSE, IO::DeviceIoControl};
    let mut returned = 0u32;
    // SAFETY: no buffers are passed, and the handle outlives the call. A filesystem without
    // sparse files refuses, and the download works as before.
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

struct Origin<'a> {
    client: reqwest::Client,
    url: Url,
    token: Option<&'a str>,
}

/// Where the file really is, how big, and what names this version of it.
async fn resolve(o: &Origin<'_>) -> Result<(Url, u64, String), String> {
    let (mut url, mut etag, mut linked) = (o.url.clone(), String::new(), 0u64);
    for _ in 0..8 {
        let mut req = o.client.get(url.clone()).header(header::RANGE, "bytes=0-0");
        if let (Some(t), true) = (o.token, url.origin() == o.url.origin()) {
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

/// The next range for a connection with nothing to do.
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
    // too little to split: fetch it a second time alongside the connection that has it
    let i = (0..pieces.len())
        .filter(|&i| pieces[i].users == 1 && left(&pieces[i]) > 0)
        .max_by_key(|&i| left(&pieces[i]))?;
    pieces[i].users = 2;
    Some(i)
}

enum Fail {
    Retry(String, Duration),
    Fatal(String),
}

async fn one_range(
    o: &Origin<'_>,
    state: &Mutex<State>,
    i: usize,
    file: &Arc<File>,
    size: u64,
    cancel: &AtomicBool,
) -> Result<(), Fail> {
    let (url, from, to) = {
        let s = state.lock().unwrap();
        (s.url.clone(), s.pieces[i].pos, s.pieces[i].end)
    };
    let soon = Duration::from_secs(1);
    let mut req = o.client.get(url.clone()).header(header::RANGE, format!("bytes={from}-{}", to - 1));
    if let (Some(t), true) = (o.token, url.origin() == o.url.origin()) {
        req = req.bearer_auth(t);
    }
    let r = tokio::time::timeout(Duration::from_secs(60), req.send())
        .await
        .map_err(|_| Fail::Retry("no answer".into(), soon))?
        .map_err(|e| Fail::Retry(e.to_string(), soon))?;
    match r.status() {
        StatusCode::PARTIAL_CONTENT => {
            let range = r.headers().get(header::CONTENT_RANGE).and_then(|v| v.to_str().ok()).unwrap_or("");
            if !range.starts_with(&format!("bytes {from}-")) || !range.ends_with(&format!("/{size}")) {
                return Err(Fail::Fatal("the server sent a different part than was asked for".into()));
            }
        }
        StatusCode::OK if from == 0 && to == size => {}
        // the storage link is signed for a limited time
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN | StatusCode::GONE => {
            let (url, total, _) = resolve(o).await.map_err(Fail::Fatal)?;
            if total != size {
                return Err(Fail::Fatal("the file changed on the server; start it again".into()));
            }
            state.lock().unwrap().url = url;
            return Err(Fail::Retry("the link expired".into(), soon));
        }
        StatusCode::TOO_MANY_REQUESTS => {
            let wait = r
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse().ok())
                .unwrap_or(10);
            return Err(Fail::Retry(
                "Hugging Face is limiting requests; a token in Settings raises the limit".into(),
                Duration::from_secs(u64::min(wait, 60)),
            ));
        }
        s if s.is_server_error() => return Err(Fail::Retry(format!("HTTP {s}"), Duration::from_secs(3))),
        s => return Err(Fail::Fatal(format!("HTTP {s}"))),
    }
    let mut body = r.bytes_stream();
    // how far this connection has written; a second one on the same range keeps its own
    let mut at = from;
    let mut held: Vec<u8> = Vec::with_capacity(WRITE * 2);
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(Fail::Fatal("cancelled".into()));
        }
        let next = tokio::time::timeout(Duration::from_secs(60), body.next())
            .await
            .map_err(|_| Fail::Retry("the connection went quiet".into(), soon))?;
        let ended = next.is_none();
        if let Some(chunk) = next {
            held.extend_from_slice(&chunk.map_err(|e| Fail::Retry(e.to_string(), soon))?);
        }
        let (done, end) = {
            let s = state.lock().unwrap();
            (s.pieces[i].pos, s.pieces[i].end)
        };
        if done >= end {
            return Ok(());
        }
        // `end` may have moved closer: the rest belongs to another connection now
        let want = end.saturating_sub(at);
        if held.len() >= WRITE || held.len() as u64 >= want || ended {
            let n = u64::min(held.len() as u64, want) as usize;
            let mut data = std::mem::replace(&mut held, Vec::with_capacity(WRITE * 2));
            data.truncate(n);
            let f = file.clone();
            tokio::task::spawn_blocking(move || write_at(&f, &data, at))
                .await
                .map_err(|e| Fail::Fatal(e.to_string()))?
                .map_err(|e| Fail::Fatal(format!("couldn't save: {e}")))?;
            let mut s = state.lock().unwrap();
            at += n as u64;
            // everything from where this connection started up to `at` is written
            s.pieces[i].pos = s.pieces[i].pos.max(at);
            if n > 0 {
                s.failures = 0;
            }
            if s.pieces[i].pos >= s.pieces[i].end {
                return Ok(());
            }
        }
        if ended {
            return Err(Fail::Retry("the connection closed early".into(), soon));
        }
    }
}

async fn connection(
    o: &Origin<'_>,
    state: &Mutex<State>,
    file: &Arc<File>,
    size: u64,
    cancel: &AtomicBool,
) -> Result<(), String> {
    loop {
        let Some(i) = take(&mut state.lock().unwrap().pieces) else { return Ok(()) };
        let got = one_range(o, state, i, file, size, cancel).await;
        let wait = {
            let mut s = state.lock().unwrap();
            s.pieces[i].users = s.pieces[i].users.saturating_sub(1);
            match got {
                Ok(()) => continue,
                Err(Fail::Fatal(e)) => return Err(e),
                Err(Fail::Retry(e, wait)) => {
                    s.failures += 1;
                    if s.failures > PATIENCE * CONNECTIONS as u32 / 4 {
                        return Err(format!("{e}; start it again to continue"));
                    }
                    wait
                }
            }
        };
        tokio::time::sleep(wait).await;
    }
}

/// The list of what is still wanted. It isn't flushed to disk while connections are writing, as
/// Windows holds every write up until a flush ends. The data is in the system's cache, so it
/// survives the app ending; after a power cut the list could be ahead of the disk, which is why a
/// resumed download is checked against the file's SHA-256.
fn save(target: &Path, state: &Mutex<State>, size: u64, etag: &str) -> Result<(), String> {
    let pieces: Vec<Piece> = state.lock().unwrap().pieces.iter().copied().filter(|p| p.pos < p.end).collect();
    let (path, text) =
        (map(target), serde_json::to_vec(&Saved { size, etag: etag.into(), pieces }).map_err(|e| e.to_string())?);
    let new = beside(&path, ".new");
    std::fs::write(&new, text).and_then(|_| std::fs::rename(new, path)).map_err(|e| format!("couldn't save: {e}"))
}

/// Remove a finished download that is not the file it was meant to be.
pub async fn require_sha256(path: &Path, want: &str) -> Result<(), String> {
    let p = path.to_path_buf();
    let got = tokio::task::spawn_blocking(move || sha256(&p))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("couldn't check the file: {e}"))?;
    if got.eq_ignore_ascii_case(want) {
        return Ok(());
    }
    let _ = std::fs::remove_file(path);
    Err("the download is not the file that was expected, so it was removed".into())
}

fn sha256(path: &Path) -> std::io::Result<String> {
    use std::io::Read;
    let (mut f, mut hash, mut buf) =
        (File::open(path)?, ring::digest::Context::new(&ring::digest::SHA256), vec![0u8; 4 << 20]);
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(hash.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect());
        }
        hash.update(&buf[..n]);
    }
}

/// Fetch `url` into `target`. `progress` is told how many bytes of it are on disk.
pub async fn file(
    url: &str,
    token: Option<&str>,
    expected: u64,
    target: &Path,
    cancel: &AtomicBool,
    progress: &mut (dyn FnMut(u64) + Send),
) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .user_agent("Nightperch")
        .connect_timeout(Duration::from_secs(20))
        // separate connections: sharing one would share its speed
        .http1_only()
        .build()
        .map_err(|e| e.to_string())?;
    let o = Origin { client, url: Url::parse(url).map_err(|e| e.to_string())?, token };
    let (found, total, etag) = resolve(&o).await?;
    let size = if expected > 0 { expected } else { total };
    if size == 0 || (total > 0 && total != size) {
        return Err("the file on the server is not the size that was listed; open the model again".into());
    }

    let (part, old) = (partial(target), beside(target, ".part"));
    let kept = saved(target)
        .filter(|s| part.exists() && s.size == size && (s.etag.is_empty() || etag.is_empty() || s.etag == etag));
    // anything from an earlier run is checked at the end
    let resumed = kept.is_some() || old.exists();
    let ranges: Vec<(u64, u64)> = match kept {
        Some(s) => s.pieces.iter().map(|p| (p.pos, p.end.min(size))).collect(),
        None => {
            discard_new(target);
            // carry on from what a single-connection download left
            let have = std::fs::metadata(&old).map(|m| m.len()).unwrap_or(0);
            let have = if have > 0 && have < size && std::fs::rename(&old, &part).is_ok() { have } else { 0 };
            vec![(have, size)]
        }
    };
    let pieces = ranges
        .into_iter()
        .flat_map(|(a, b)| {
            (a..b).step_by(PIECE as usize).map(move |p| Piece { pos: p, end: b.min(p + PIECE), users: 0 })
        })
        .collect::<Vec<_>>();
    let file = Arc::new(
        std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&part)
            .map_err(|e| format!("couldn't save: {e}"))?,
    );
    sparse(&file);
    let state = Mutex::new(State { pieces, url: found, failures: 0 });

    let count = size.div_ceil(SPLIT).clamp(1, CONNECTIONS);
    let mut running: FuturesUnordered<_> = (0..count).map(|_| connection(&o, &state, &file, size, cancel)).collect();
    let left = || state.lock().unwrap().pieces.iter().map(|p| p.end.saturating_sub(p.pos)).sum::<u64>();
    let mut tick = tokio::time::interval(Duration::from_millis(150));
    let mut stored = Instant::now();
    let failed = loop {
        tokio::select! {
            done = running.next() => match done {
                Some(Ok(())) => {}
                Some(Err(e)) => break Some(e),
                None => break None,
            },
            _ = tick.tick() => {
                // whoever is still waiting on a range another has finished is dropped
                if left() == 0 { break None; }
                progress(size - left().min(size));
                if stored.elapsed() > Duration::from_secs(2) { save(target, &state, size, &etag)?; stored = Instant::now(); }
            }
        }
    };
    drop(running);
    save(target, &state, size, &etag)?;
    if let Some(e) = failed {
        return Err(e);
    }
    if left() > 0 || file.metadata().map(|m| m.len()).unwrap_or(0) != size {
        return Err("the download is incomplete; start it again to continue".into());
    }
    drop(file);
    let listed = etag.trim_matches('"').to_ascii_lowercase();
    if resumed && listed.len() == 64 && listed.bytes().all(|b| b.is_ascii_hexdigit()) {
        let p = part.clone();
        let got = tokio::task::spawn_blocking(move || sha256(&p))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("couldn't check the file: {e}"))?;
        if got != listed {
            discard(target);
            return Err("the resumed download did not match its checksum, so it was removed; start it again".into());
        }
    }
    std::fs::rename(&part, target).map_err(|e| format!("couldn't save: {e}"))?;
    discard(target);
    progress(size);
    Ok(())
}
fn discard_new(target: &Path) {
    for p in [partial(target), map(target)] {
        let _ = std::fs::remove_file(p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// A small stand-in for the Hub and its storage: the origin redirects to another host,
    /// and the storage cuts some answers short. Returns the origin's URL.
    async fn server(data: Arc<Vec<u8>>, leaked: Arc<AtomicBool>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let mut n = 0u32;
            while let Ok((mut s, _)) = listener.accept().await {
                n += 1;
                let (data, leaked) = (data.clone(), leaked.clone());
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let mut got = 0;
                    while !buf[..got].windows(4).any(|w| w == b"\r\n\r\n") {
                        match s.read(&mut buf[got..]).await {
                            Ok(0) | Err(_) => return,
                            Ok(k) => got += k,
                        }
                    }
                    let req = String::from_utf8_lossy(&buf[..got]).to_lowercase();
                    let range = req
                        .lines()
                        .find_map(|l| l.strip_prefix("range: bytes="))
                        .and_then(|r| r.trim().split_once('-'))
                        .map(|(a, b)| (a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()));
                    if req.starts_with("get /origin") {
                        assert!(req.contains("authorization: bearer secret"));
                        let _ = s.write_all(format!("HTTP/1.1 302 Found\r\nlocation: http://localhost:{port}/store\r\nx-linked-etag: \"v1\"\r\ncontent-length: 0\r\nconnection: close\r\n\r\n").as_bytes()).await;
                        return;
                    }
                    if req.contains("authorization:") {
                        leaked.store(true, Ordering::Relaxed);
                    }
                    let (a, b) = range.unwrap();
                    let body = &data[a..=b];
                    let _ = s.write_all(format!("HTTP/1.1 206 Partial Content\r\ncontent-range: bytes {a}-{b}/{}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", data.len(), body.len()).as_bytes()).await;
                    let cut = if n.is_multiple_of(5) && body.len() > 1 { body.len() / 2 } else { body.len() };
                    let _ = s.write_all(&body[..cut]).await;
                });
            }
        });
        format!("http://127.0.0.1:{port}/origin")
    }

    #[tokio::test]
    async fn parts_arrive_in_any_order_and_a_stopped_download_resumes() {
        let data: Arc<Vec<u8>> = Arc::new((0..90u32 << 20).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect());
        let leaked = Arc::new(AtomicBool::new(false));
        let url = server(data.clone(), leaked.clone()).await;
        let dir = std::env::temp_dir().join(format!("np-fetch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("m.gguf");
        discard(&target);
        // the first 3 MB were fetched by the old single-connection downloader
        std::fs::write(beside(&target, ".part"), &data[..3 << 20]).unwrap();
        let stop = AtomicBool::new(false);
        let size = data.len() as u64;
        let first = file(&url, Some("secret"), size, &target, &stop, &mut |done| {
            if done > 30 << 20 {
                stop.store(true, Ordering::Relaxed)
            }
        })
        .await;
        if first.is_err() {
            let have = downloaded(&target);
            assert!(have >= 3 << 20 && have < size, "{have}");
            stop.store(false, Ordering::Relaxed);
            file(&url, Some("secret"), size, &target, &stop, &mut |_| {}).await.unwrap();
        }
        assert!(std::fs::read(&target).unwrap() == *data);
        assert!(!partial(&target).exists() && !map(&target).exists() && !leaked.load(Ordering::Relaxed));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// By hand: `NP_FETCH_URL=… NP_FETCH_TO=… cargo test --release live_download -- --ignored --nocapture`
    #[tokio::test]
    #[ignore]
    async fn live_download() {
        let (url, to) = (std::env::var("NP_FETCH_URL").unwrap(), PathBuf::from(std::env::var("NP_FETCH_TO").unwrap()));
        let started = Instant::now();
        let (mut at, mut had) = (started, 0u64);
        file(&url, None, 0, &to, &AtomicBool::new(false), &mut |done| {
            if at.elapsed() >= Duration::from_secs(1) {
                println!(
                    "t={:.0} {:.0}",
                    started.elapsed().as_secs_f32(),
                    done.saturating_sub(had) as f64 / 1e6 / at.elapsed().as_secs_f64()
                );
                (at, had) = (Instant::now(), done);
            }
        })
        .await
        .unwrap();
        let n = std::fs::metadata(&to).unwrap().len();
        println!("{} MB at {:.0} MB/s", n / 1_000_000, n as f64 / 1e6 / started.elapsed().as_secs_f64());
    }

    #[test]
    fn an_idle_connection_takes_half_of_the_largest_range_and_then_helps() {
        let mut p = vec![Piece { pos: 0, end: 100 << 20, users: 1 }];
        let i = take(&mut p).unwrap();
        assert_eq!((p[0].end, p[i].pos, p[i].end), (50 << 20, 50 << 20, 100 << 20));
        let mut small = vec![Piece { pos: 0, end: 1 << 20, users: 1 }];
        assert_eq!((take(&mut small), small[0].users), (Some(0), 2));
        assert!(take(&mut small).is_none());
    }
}
