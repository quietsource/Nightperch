//! Secrets at rest: API keys and tool-server settings. On Windows they are encrypted with the
//! user's own Windows credentials (DPAPI); elsewhere with AES-256-GCM under a key kept in a file
//! only the owner can read.

/// `text` as it should be stored. Empty text stays empty.
pub fn seal(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    // if it cannot be encrypted it is still kept, rather than the user's setup being lost
    match protect(text.as_bytes()) {
        Some(sealed) => format!("{PREFIX}{}", sealed.iter().map(|b| format!("{b:02x}")).collect::<String>()),
        None => text.to_string(),
    }
}

/// The text of a stored value. One saved before secrets were encrypted comes back as it is; one
/// that cannot be decrypted (another user or another PC) comes back empty.
pub fn open(stored: &str) -> String {
    let Some(hex) = stored.strip_prefix(PREFIX) else { return stored.to_string() };
    let bytes: Option<Vec<u8>> = (0..hex.len())
        .step_by(2)
        .map(|i| hex.get(i..i + 2).and_then(|pair| u8::from_str_radix(pair, 16).ok()))
        .collect();
    bytes.and_then(|b| unprotect(&b)).and_then(|b| String::from_utf8(b).ok()).unwrap_or_default()
}

pub fn is_sealed(stored: &str) -> bool {
    stored.is_empty() || stored.starts_with(PREFIX)
}

/// `#[serde(with = "crate::secret::field")]`: plain in memory, encrypted when saved.
pub mod field {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(value: &str, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&super::seal(value))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
        Ok(super::open(&String::deserialize(d)?))
    }
}

#[cfg(windows)]
const PREFIX: &str = "enc:dpapi:";
#[cfg(not(windows))]
const PREFIX: &str = "enc:aes:";

#[cfg(windows)]
pub fn protect(data: &[u8]) -> Option<Vec<u8>> {
    dpapi(data, true)
}

#[cfg(windows)]
pub fn unprotect(data: &[u8]) -> Option<Vec<u8>> {
    dpapi(data, false)
}

#[cfg(windows)]
fn dpapi(data: &[u8], seal: bool) -> Option<Vec<u8>> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };
    let input = CRYPT_INTEGER_BLOB { cbData: data.len() as u32, pbData: data.as_ptr() as *mut u8 };
    let mut out = CRYPT_INTEGER_BLOB { cbData: 0, pbData: std::ptr::null_mut() };
    // SAFETY: `input` points at `data` for the length of the call; `out` is allocated by Windows,
    // copied, and freed here.
    unsafe {
        let ok = if seal {
            CryptProtectData(
                &input,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        } else {
            CryptUnprotectData(
                &input,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        };
        if ok == 0 || out.pbData.is_null() {
            return None;
        }
        let bytes = std::slice::from_raw_parts(out.pbData, out.cbData as usize).to_vec();
        LocalFree(out.pbData as _);
        Some(bytes)
    }
}

#[cfg(not(windows))]
fn key() -> Option<ring::aead::LessSafeKey> {
    key_at(&crate::data::home().join("secret.key"))
}

/// Read a secret another of our apps sealed, with that app's key file.
#[cfg(not(windows))]
pub fn open_with_key_file(stored: &str, path: &std::path::Path) -> String {
    let Some(hex) = stored.strip_prefix(PREFIX) else { return stored.to_string() };
    let bytes: Option<Vec<u8>> = (0..hex.len())
        .step_by(2)
        .map(|i| hex.get(i..i + 2).and_then(|pair| u8::from_str_radix(pair, 16).ok()))
        .collect();
    bytes
        .filter(|_| path.is_file())
        .and_then(|b| unprotect_with(&b, key_at(path)?))
        .and_then(|b| String::from_utf8(b).ok())
        .unwrap_or_default()
}

#[cfg(not(windows))]
fn key_at(path: &std::path::Path) -> Option<ring::aead::LessSafeKey> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    if !path.exists() {
        let mut fresh = [0u8; 32];
        ring::rand::SecureRandom::fill(&ring::rand::SystemRandom::new(), &mut fresh).ok()?;
        // create_new: whoever gets there first decides the key
        if let Ok(mut f) = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(path) {
            f.write_all(&fresh).ok()?;
        }
    }
    let bytes = std::fs::read(path).ok()?;
    ring::aead::UnboundKey::new(&ring::aead::AES_256_GCM, &bytes).ok().map(ring::aead::LessSafeKey::new)
}

#[cfg(not(windows))]
pub fn protect(data: &[u8]) -> Option<Vec<u8>> {
    use ring::aead::{Aad, Nonce, NONCE_LEN};
    let mut nonce = [0u8; NONCE_LEN];
    ring::rand::SecureRandom::fill(&ring::rand::SystemRandom::new(), &mut nonce).ok()?;
    let mut sealed = data.to_vec();
    key()?.seal_in_place_append_tag(Nonce::assume_unique_for_key(nonce), Aad::empty(), &mut sealed).ok()?;
    Some([nonce.as_slice(), &sealed].concat())
}

#[cfg(not(windows))]
pub fn unprotect(data: &[u8]) -> Option<Vec<u8>> {
    unprotect_with(data, key()?)
}

#[cfg(not(windows))]
fn unprotect_with(data: &[u8], key: ring::aead::LessSafeKey) -> Option<Vec<u8>> {
    use ring::aead::{Aad, Nonce, NONCE_LEN};
    if data.len() < NONCE_LEN {
        return None;
    }
    let (nonce, sealed) = data.split_at(NONCE_LEN);
    let mut sealed = sealed.to_vec();
    let nonce = Nonce::try_assume_unique_for_key(nonce).ok()?;
    let plain = key.open_in_place(nonce, Aad::empty(), &mut sealed).ok()?;
    Some(plain.to_vec())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_secret_is_unreadable_in_storage_and_reads_back() {
        let stored = super::seal("TOKEN=abc123secret");
        assert!(super::is_sealed(&stored) && !stored.contains("abc123"));
        assert_eq!(super::open(&stored), "TOKEN=abc123secret");
        assert_eq!(super::open("saved before encryption"), "saved before encryption");
        assert_eq!(super::seal(""), "");
    }
}
