use std::path::{Path, PathBuf};

use perchcore_service_contracts::{ContentId, ContentIdentity, InventoryEntryId, ModelComponent};
use sha2::{Digest, Sha256};

/// The one resolved form of a path, which the crate identifies and compares paths in: its deepest
/// existing ancestor canonicalized (verbatim on Windows, `\\?\C:\…`, as every canonical path
/// there), with the rest appended. A location so has the same form before and after it is created
/// (a snapshot published only after its entry id is assigned, a configured location not made
/// yet), and as watch events name it.
pub(crate) fn stable_path(path: &Path) -> PathBuf {
    let mut existing = path;
    let mut missing = Vec::new();
    loop {
        if let Ok(canonical) = existing.canonicalize() {
            return missing
                .iter()
                .rev()
                .fold(canonical, |path, component| path.join(component));
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                missing.push(name);
                existing = parent;
            }
            _ => return path.to_path_buf(),
        }
    }
}

pub fn inventory_entry_id(
    source_kind: &str,
    source_location: &Path,
    content_id: &ContentId,
) -> InventoryEntryId {
    let canonical = stable_path(source_location);
    let mut digest = Sha256::new();
    digest.update(b"perchcore-model-id-v1\0");
    digest.update(source_kind.as_bytes());
    digest.update(b"\0");
    digest.update(canonical.to_string_lossy().as_bytes());
    digest.update(b"\0");
    digest.update(content_id.0.as_bytes());
    InventoryEntryId(format!("mdl_{:x}", digest.finalize()))
}

/// Normalizes a relative path into canonical POSIX `/`-joined UTF-8 form so Windows and Unix
/// produce identical component paths and content identities.
pub(crate) fn normalize_relative_posix(path: &Path) -> String {
    path.components()
        .filter_map(|component| match component {
            std::path::Component::CurDir => None,
            other => Some(other.as_os_str().to_string_lossy().replace('\\', "/")),
        })
        .collect::<Vec<_>>()
        .join("/")
}

pub fn content_id(components: &[ModelComponent]) -> ContentId {
    let mut ordered = components
        .iter()
        .map(|component| (normalize_relative_posix(&component.path), component))
        .collect::<Vec<_>>();
    ordered.sort_by(|(left, _), (right, _)| left.cmp(right));
    let mut digest = Sha256::new();
    digest.update(b"perchcore-content-id-v1\0");
    for (normalized_path, component) in ordered {
        digest.update(normalized_path.as_bytes());
        digest.update(b"\0");
        digest.update(format!("{:?}", component.role).as_bytes());
        digest.update(b"\0");
        digest.update(component.size_bytes.to_le_bytes());
        digest.update(b"\0");
        match &component.content {
            ContentIdentity::Sha256 { value } => {
                digest.update(b"sha256\0");
                digest.update(value.as_bytes());
            }
            ContentIdentity::GitOid { value } => {
                digest.update(b"git-oid\0");
                digest.update(value.as_bytes());
            }
            ContentIdentity::Xet { value } => {
                digest.update(b"xet\0");
                digest.update(value.as_bytes());
            }
            ContentIdentity::FileIdentity { value } => {
                digest.update(b"file-identity\0");
                digest.update(value.as_bytes());
            }
            ContentIdentity::Unknown => digest.update(b"unknown"),
        }
        digest.update(b"\0");
        digest.update(component.shard_index.unwrap_or(u32::MAX).to_le_bytes());
        digest.update(b"\0");
    }
    ContentId(format!("content_{:x}", digest.finalize()))
}

pub fn fingerprint(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}
