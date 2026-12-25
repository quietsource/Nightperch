//! The Hugging Face access token. On Windows it is encrypted with the user's own Windows
//! credentials (DPAPI), so the file is useless to another account or on another PC; elsewhere it
//! is a file only the owner can read. It is kept out of the settings and the database, is never
//! logged, and is sent to huggingface.co alone.
use std::path::PathBuf;
use std::sync::RwLock;

static TOKEN: RwLock<Option<Option<String>>> = RwLock::new(None);

fn path() -> PathBuf { crate::data::home().join("hf_token.bin") }

pub fn get() -> Option<String> {
    if let Some(t) = TOKEN.read().unwrap().as_ref() { return t.clone(); }
    let found = read(&path());
    *TOKEN.write().unwrap() = Some(found.clone());
    found
}

/// `None` removes it.
pub fn set(token: Option<&str>) -> Result<(), String> {
    match token {
        Some(t) => write(&path(), t)?,
        None => match std::fs::remove_file(path()) { Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.to_string()), _ => {} },
    }
    *TOKEN.write().unwrap() = Some(token.map(str::to_string));
    Ok(())
}

/// For a request to huggingface.co.
pub fn authorize(request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    match get() { Some(t) => request.bearer_auth(t), None => request }
}

/// The account a token belongs to. `Err(true)`: Hugging Face refused it; `Err(false)`: it
/// couldn't be asked.
pub async fn account(token: String) -> Result<String, bool> {
    let r = reqwest::Client::new().get("https://huggingface.co/api/whoami-v2").header("User-Agent", "Nightperch").bearer_auth(token)
        .timeout(std::time::Duration::from_secs(20)).send().await.map_err(|_| false)?;
    if r.status() == reqwest::StatusCode::UNAUTHORIZED { return Err(true); }
    let v: serde_json::Value = r.error_for_status().map_err(|_| false)?.json().await.map_err(|_| false)?;
    v["name"].as_str().map(str::to_string).ok_or(false)
}

fn read(path: &std::path::Path) -> Option<String> {
    let plain = unprotect(&std::fs::read(path).ok()?)?;
    String::from_utf8(plain).ok().filter(|t| !t.is_empty())
}

#[cfg(windows)]
fn write(path: &std::path::Path, token: &str) -> Result<(), String> {
    let sealed = dpapi(token.as_bytes(), true).ok_or("Windows could not encrypt the token")?;
    std::fs::write(path, sealed).map_err(|e| e.to_string())
}
#[cfg(windows)]
fn unprotect(data: &[u8]) -> Option<Vec<u8>> { dpapi(data, false) }

#[cfg(windows)]
fn dpapi(data: &[u8], seal: bool) -> Option<Vec<u8>> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB};
    let input = CRYPT_INTEGER_BLOB { cbData: data.len() as u32, pbData: data.as_ptr() as *mut u8 };
    let mut out = CRYPT_INTEGER_BLOB { cbData: 0, pbData: std::ptr::null_mut() };
    // SAFETY: `input` points at `data` for the length of the call; `out` is allocated by Windows,
    // copied, and freed here.
    unsafe {
        let ok = if seal { CryptProtectData(&input, std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), CRYPTPROTECT_UI_FORBIDDEN, &mut out) }
            else { CryptUnprotectData(&input, std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), std::ptr::null(), CRYPTPROTECT_UI_FORBIDDEN, &mut out) };
        if ok == 0 || out.pbData.is_null() { return None; }
        let bytes = std::slice::from_raw_parts(out.pbData, out.cbData as usize).to_vec();
        LocalFree(out.pbData as _);
        Some(bytes)
    }
}

#[cfg(unix)]
fn write(path: &std::path::Path, token: &str) -> Result<(), String> {
    use std::io::Write;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let mut f = std::fs::OpenOptions::new().create(true).write(true).truncate(true).mode(0o600).open(path).map_err(|e| e.to_string())?;
    f.set_permissions(std::fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())?;
    f.write_all(token.as_bytes()).map_err(|e| e.to_string())
}
#[cfg(unix)]
fn unprotect(data: &[u8]) -> Option<Vec<u8>> { Some(data.to_vec()) }

#[cfg(test)]
mod tests {
    #[test]
    fn a_stored_token_reads_back_and_is_not_stored_in_the_clear() {
        let p = std::env::temp_dir().join(format!("np-token-{}", std::process::id()));
        super::write(&p, "hf_exampleexample").unwrap();
        if cfg!(windows) { assert!(!std::fs::read(&p).unwrap().windows(10).any(|w| w == b"hf_example")); }
        assert_eq!(super::read(&p).as_deref(), Some("hf_exampleexample"));
        let _ = std::fs::remove_file(&p);
    }
}
