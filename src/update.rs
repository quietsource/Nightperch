//! Updating from inside the app. Once, when Nightperch starts, it asks GitHub for the newest
//! release of the official repository. Nothing about this PC or its use is sent. A download is
//! checked against the SHA-256 GitHub publishes for it before it is run.
use futures::{channel::mpsc::Sender, SinkExt, StreamExt};
use serde_json::Value;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const REPO: &str = "quietsource/Nightperch";
const LATEST: &str = "https://api.github.com/repos/quietsource/Nightperch/releases/latest";
/// Installers are only ever fetched from the official repository's releases.
const DOWNLOADS: &str = "https://github.com/quietsource/Nightperch/releases/download/";
pub const CURRENT: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Debug)]
pub struct Release {
    pub version: String,
    pub notes: String,
    pub url: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Clone, Debug)]
pub enum Event {
    Progress(f32),
    Ready(PathBuf),
    Failed(String),
}

fn numbers(v: &str) -> Option<[u32; 3]> {
    let mut it = v.trim().trim_start_matches('v').split('.').map(|p| p.parse::<u32>().ok());
    let out = [it.next()??, it.next()??, it.next()??];
    it.next().is_none().then_some(out)
}
pub fn newer(found: &str, have: &str) -> bool {
    matches!((numbers(found), numbers(have)), (Some(a), Some(b)) if a > b)
}

/// The release in GitHub's answer, if it is one that can be installed and checked.
fn read(v: &Value, have: &str) -> Option<Release> {
    if v["draft"] == true || v["prerelease"] == true {
        return None;
    }
    let version = v["tag_name"].as_str()?.trim_start_matches('v').to_string();
    if !newer(&version, have) {
        return None;
    }
    let name = format!("Nightperch-Setup-{version}.exe");
    let asset = v["assets"].as_array()?.iter().find(|a| a["name"] == name.as_str())?;
    let url = asset["browser_download_url"].as_str()?.to_string();
    let sha256 = asset["digest"].as_str()?.strip_prefix("sha256:")?.to_lowercase();
    if !url.starts_with(DOWNLOADS) || sha256.len() != 64 {
        return None;
    }
    Some(Release {
        version,
        notes: v["body"].as_str().unwrap_or("").replace('\r', ""),
        url,
        size: asset["size"].as_u64()?,
        sha256,
    })
}

/// A copy put there by the installer. One built from source is left to whoever built it.
pub fn installed_copy() -> bool {
    std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("unins000.exe").is_file())).unwrap_or(false)
}

/// `None` when this is the newest, and also when GitHub can't be reached: a start is not the
/// moment to complain about the network.
pub async fn check() -> Option<Release> {
    let client = reqwest::Client::builder().timeout(std::time::Duration::from_secs(20)).build().ok()?;
    let reply = client
        .get(LATEST)
        .header("User-Agent", "Nightperch")
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    read(&reply.json::<Value>().await.ok()?, CURRENT)
}

fn folder() -> PathBuf {
    crate::data::home().join("updates")
}
/// Installers are not kept once they have run.
pub fn clean() {
    let _ = std::fs::remove_dir_all(folder());
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A file's SHA-256 in hex, and its length.
pub(crate) fn sha256(file: &Path) -> Option<(String, u64)> {
    let mut f = std::fs::File::open(file).ok()?;
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    let (mut buf, mut total) = (vec![0u8; 1 << 20], 0u64);
    loop {
        match f.read(&mut buf).ok()? {
            0 => return Some((hex(hash.finish().as_ref()), total)),
            n => {
                hash.update(&buf[..n]);
                total += n as u64;
            }
        }
    }
}

/// Whether the file is exactly what the release said it would be.
fn verify(file: &Path, size: u64, sha256_hex: &str) -> bool {
    sha256(file).is_some_and(|(got, len)| len == size && got == sha256_hex)
}

async fn fetch(r: &Release, into: &Path, out: &mut Sender<Event>) -> Result<PathBuf, String> {
    std::fs::create_dir_all(into).map_err(|e| format!("couldn't make the download folder: {e}"))?;
    let part = into.join("download.part");
    let done = into.join(format!("Nightperch-Setup-{}.exe", r.version));
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(20))
        .read_timeout(std::time::Duration::from_secs(60))
        .build()
        .map_err(|e| e.to_string())?;
    let reply = client
        .get(&r.url)
        .header("User-Agent", "Nightperch")
        .send()
        .await
        .and_then(|x| x.error_for_status())
        .map_err(|e| format!("The download failed: {e}"))?;
    let mut file = std::fs::File::create(&part).map_err(|e| format!("couldn't save the update: {e}"))?;
    let (mut got, mut told) = (0u64, 0.0f32);
    let mut bytes = reply.bytes_stream();
    while let Some(chunk) = bytes.next().await {
        let chunk = chunk.map_err(|e| format!("The download was interrupted: {e}"))?;
        got += chunk.len() as u64;
        if got > r.size {
            return Err("The download is larger than the release says it is.".into());
        }
        file.write_all(&chunk).map_err(|e| format!("couldn't save the update: {e}"))?;
        let at = got as f32 / r.size.max(1) as f32;
        if at - told >= 0.005 {
            told = at;
            let _ = out.send(Event::Progress(at)).await;
        }
    }
    drop(file);
    if !verify(&part, r.size, &r.sha256) {
        let _ = std::fs::remove_file(&part);
        return Err("The download didn't match the release's checksum, so it was thrown away.".into());
    }
    std::fs::rename(&part, &done).map_err(|e| format!("couldn't save the update: {e}"))?;
    Ok(done)
}

pub fn download(r: Release) -> impl futures::Stream<Item = Event> {
    iced::stream::channel(32, move |mut out: Sender<Event>| async move {
        let end = match fetch(&r, &folder(), &mut out).await {
            Ok(p) => Event::Ready(p),
            Err(e) => Event::Failed(e),
        };
        let _ = out.send(end).await;
    })
}

/// Start the installer over this copy. The app then closes; the installer waits for that,
/// replaces the files and opens the new version.
pub fn install(file: &Path, r: &Release) -> Result<(), String> {
    // once more, right before running it
    if !verify(file, r.size, &r.sha256) {
        return Err("The downloaded installer has changed, so it was not run.".into());
    }
    let here = std::env::current_exe().map_err(|e| e.to_string())?.parent().ok_or("no app folder")?.to_path_buf();
    let for_all = std::env::var_os("ProgramFiles").is_some_and(|p| here.starts_with(p));
    let mut c = std::process::Command::new(file);
    c.args([
        "/SILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/CLOSEAPPLICATIONS",
        "/UPDATE=1",
        if for_all { "/ALLUSERS" } else { "/CURRENTUSER" },
    ])
    .arg(format!("/DIR={}", here.display()));
    // outside the app's job, or closing the app would take the installer with it
    crate::contain::open_outside(&mut c).map(|_| ()).map_err(|e| format!("couldn't start the installer: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn reply(tag: &str, url: &str, digest: Value) -> Value {
        let version = tag.trim_start_matches('v');
        json!({"tag_name": tag, "body": "New things", "assets": [{"name": format!("Nightperch-Setup-{version}.exe"), "browser_download_url": url, "size": 3, "digest": digest}]})
    }

    #[test]
    fn only_newer_checkable_official_releases_are_offered() {
        assert!(newer("0.2.2", "0.2.1") && newer("0.10.0", "0.9.9") && newer("v1.0.0", "0.9.0"));
        assert!(!newer("0.2.1", "0.2.1") && !newer("0.2.0", "0.2.1") && !newer("nightly", "0.2.1"));
        let good = format!("sha256:{}", "a".repeat(64));
        let url = format!("{DOWNLOADS}v0.2.2/Nightperch-Setup-0.2.2.exe");
        assert_eq!(read(&reply("v0.2.2", &url, json!(good)), "0.2.1").map(|r| r.version).as_deref(), Some("0.2.2"));
        assert!(read(&reply("v0.2.1", &url, json!(good)), "0.2.1").is_none());
        // without a checksum, or from anywhere else, nothing is offered
        assert!(read(&reply("v0.2.2", &url, Value::Null), "0.2.1").is_none());
        assert!(
            read(&reply("v0.2.2", "https://example.com/Nightperch-Setup-0.2.2.exe", json!(good)), "0.2.1").is_none()
        );
    }

    /// Serve `body` once on this machine.
    fn serve(body: &'static [u8]) -> String {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/x.exe", l.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let _ = s.read(&mut [0u8; 2048]);
            let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = s.write_all(body);
        });
        url
    }

    #[tokio::test]
    async fn a_download_is_kept_only_if_its_checksum_matches() {
        const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let dir = std::env::temp_dir().join(format!("np-update-{}", std::process::id()));
        let (mut tx, _rx) = futures::channel::mpsc::channel(64);
        let mut r =
            Release { version: "9.9.9".into(), notes: String::new(), url: serve(b"abc"), size: 3, sha256: ABC.into() };
        let file = fetch(&r, &dir, &mut tx).await.unwrap();
        assert!(verify(&file, 3, ABC));
        std::fs::remove_file(&file).unwrap();
        (r.url, r.sha256) = (serve(b"abd"), ABC.into());
        assert!(fetch(&r, &dir, &mut tx).await.unwrap_err().contains("checksum"));
        assert!(!file.exists() && !dir.join("download.part").exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    #[ignore = "asks GitHub"]
    async fn the_real_releases_read() {
        let client = reqwest::Client::new();
        let v: Value =
            client.get(LATEST).header("User-Agent", "Nightperch").send().await.unwrap().json().await.unwrap();
        let r = read(&v, "0.0.1").expect("the latest release has an installer with a checksum");
        println!("{} {} {}", r.version, r.size, r.sha256);
    }
}
