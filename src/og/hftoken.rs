//! The Hugging Face access token. Encrypted with Windows DPAPI on Windows or owner-only AES-256-GCM
//! elsewhere. Never placed in settings or SQLite, never logged, and sent to huggingface.co alone.
use std::path::PathBuf;
use std::sync::RwLock;

static TOKEN: RwLock<Option<Option<String>>> = RwLock::new(None);

fn path() -> PathBuf {
    crate::og::data::home().join("hf_token.bin")
}

pub fn get() -> Option<String> {
    if let Some(t) = TOKEN.read().unwrap().as_ref() {
        return t.clone();
    }
    // one typed into Nightperch's own settings does as well
    let found = read(&path()).or_else(crate::hftoken::get);
    *TOKEN.write().unwrap() = Some(found.clone());
    found
}

pub fn set(token: Option<&str>) -> Result<(), String> {
    match token.map(str::trim).filter(|t| !t.is_empty()) {
        Some(t) => write(&path(), t)?,
        None => match std::fs::remove_file(path()) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.to_string()),
            _ => {}
        },
    }
    *TOKEN.write().unwrap() = Some(token.map(str::trim).filter(|t| !t.is_empty()).map(str::to_string));
    Ok(())
}

/// Authorize a request strictly to huggingface.co.
pub fn authorize(request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    match get() {
        Some(t) => request.bearer_auth(t),
        None => request,
    }
}

pub async fn account(token: String) -> Result<String, bool> {
    let r = reqwest::Client::new()
        .get("https://huggingface.co/api/whoami-v2")
        .header("User-Agent", "OpenGeneration")
        .bearer_auth(token.trim())
        .timeout(std::time::Duration::from_secs(20))
        .send()
        .await
        .map_err(|_| false)?;
    if r.status() == reqwest::StatusCode::UNAUTHORIZED {
        return Err(true);
    }
    let v: serde_json::Value = r.error_for_status().map_err(|_| false)?.json().await.map_err(|_| false)?;
    v["name"].as_str().map(str::to_string).ok_or(false)
}

fn read(path: &std::path::Path) -> Option<String> {
    let plain = unprotect(&std::fs::read(path).ok()?)?;
    String::from_utf8(plain).ok().filter(|t| !t.is_empty())
}

#[cfg(windows)]
fn write(path: &std::path::Path, token: &str) -> Result<(), String> {
    let sealed = crate::og::secret::protect(token.as_bytes()).ok_or("Windows could not encrypt the token")?;
    std::fs::write(path, sealed).map_err(|e| e.to_string())
}
#[cfg(windows)]
fn unprotect(data: &[u8]) -> Option<Vec<u8>> {
    crate::og::secret::unprotect(data)
}

#[cfg(unix)]
fn write(path: &std::path::Path, token: &str) -> Result<(), String> {
    use std::io::Write;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let sealed = crate::og::secret::protect(token.as_bytes()).ok_or("could not encrypt the token")?;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| e.to_string())?;
    f.set_permissions(std::fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())?;
    f.write_all(&sealed).map_err(|e| e.to_string())
}
#[cfg(unix)]
fn unprotect(data: &[u8]) -> Option<Vec<u8>> {
    crate::og::secret::unprotect(data)
}

#[cfg(test)]
mod tests {
    #[test]
    fn token_is_encrypted_at_rest() {
        let p = std::env::temp_dir().join(format!("og-token-{}", std::process::id()));
        super::write(&p, "hf_exampletokenvalue").unwrap();
        assert!(!std::fs::read(&p).unwrap().windows(10).any(|w| w == b"hf_example"));
        assert_eq!(super::read(&p).as_deref(), Some("hf_exampletokenvalue"));
        let _ = std::fs::remove_file(&p);
    }
}
