//! A catalog model's resolved local paths, as catalog acquisition reports
//! them (contract "Model reference"). The drafter and projector are always
//! the catalog's own.

use serde::Deserialize;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// The fields of the acquisition object the harness loads from; the record
/// keeps the whole object.
#[derive(Clone, Debug, Deserialize)]
pub struct Artifacts {
    pub model: String,
    pub target: PathBuf,
    /// All target GGUF shard paths in shard order; defaults to `[target]` when
    /// absent (older acquisition objects).
    #[serde(default)]
    pub target_files: Vec<PathBuf>,
    pub target_sha256: String,
    /// The catalog drafter, `null` when the catalog declares none.
    pub drafter: Option<Drafter>,
}

impl Artifacts {
    /// The target GGUF shard paths in shard order (always non-empty).
    pub fn target_shards(&self) -> Vec<PathBuf> {
        if self.target_files.is_empty() {
            vec![self.target.clone()]
        } else {
            self.target_files.clone()
        }
    }

    /// The separate draft GGUF path, or `None` when the catalog declares no
    /// drafter or an embedded drafter (`drafter.path == target`).
    pub fn separate_drafter(&self) -> Option<&Path> {
        self.drafter
            .as_ref()
            .map(|drafter| drafter.path.as_path())
            .filter(|path| *path != self.target.as_path())
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Drafter {
    pub path: PathBuf,
}

/// The acquisition object as read, kept verbatim for the result record.
pub struct ArtifactsFile {
    pub artifacts: Artifacts,
    pub raw: Value,
}

impl ArtifactsFile {
    pub fn read(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("artifacts {}: {error}", path.display()))?;
        let raw: Value = serde_json::from_str(&text)
            .map_err(|error| format!("artifacts {}: {error}", path.display()))?;
        let artifacts = serde_json::from_value(raw.clone())
            .map_err(|error| format!("artifacts {}: {error}", path.display()))?;
        Ok(Self { artifacts, raw })
    }
}
