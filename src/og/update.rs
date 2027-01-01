//! SHA-256 verification helper used by release/engine downloads.
use std::io::Read;
use std::path::Path;

pub fn verify_sha256(file: &Path, expected_size: u64, expected_hex: &str) -> bool {
    let Ok(mut f) = std::fs::File::open(file) else { return false };
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    let (mut buf, mut total) = (vec![0u8; 1 << 20], 0u64);
    loop {
        match f.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                ctx.update(&buf[..n]);
                total += n as u64;
            }
            Err(_) => return false,
        }
    }
    let hex: String = ctx.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect();
    total == expected_size && hex == expected_hex.to_lowercase()
}
