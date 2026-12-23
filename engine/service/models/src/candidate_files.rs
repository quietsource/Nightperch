//! The files of a candidate (a Hugging Face repository at a commit, or a local folder) grouped
//! into versions and companions. A file's role comes from its header, never its name; names
//! only group shards and label versions for presentation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use perchcore_artifacts::gguf::{Directory, PROJECTOR_ARCHITECTURE, Value};
use perchcore_service_contracts::InventoryError;
use serde::{Deserialize, Serialize};

/// The `general.architecture` values the engine recognizes as targets and as separate drafters,
/// and the target architectures whose family is withheld from serving, each with why. The service
/// holds no list of its own; the server supplies the engine's.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecognizedArchitectures {
    pub targets: BTreeSet<String>,
    pub drafters: BTreeSet<String>,
    pub withheld: BTreeMap<String, String>,
}

impl RecognizedArchitectures {
    /// A stable key for these sets, the withheld ones and their reasons among them, for caches of
    /// results that depend on them.
    #[must_use]
    pub fn key(&self) -> String {
        format!(
            "{}|{}|{}",
            self.targets.iter().cloned().collect::<Vec<_>>().join(","),
            self.drafters.iter().cloned().collect::<Vec<_>>().join(","),
            self.withheld
                .iter()
                .map(|(architecture, reason)| format!("{architecture}={reason}"))
                .collect::<Vec<_>>()
                .join(",")
        )
    }

    #[must_use]
    pub fn new<'a>(
        targets: impl IntoIterator<Item = &'a str>,
        drafters: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        Self {
            targets: targets.into_iter().map(ToOwned::to_owned).collect(),
            drafters: drafters.into_iter().map(ToOwned::to_owned).collect(),
            withheld: BTreeMap::new(),
        }
    }

    /// These sets with `withheld` target architectures, each with why its family is withheld.
    #[must_use]
    pub fn withholding<'a>(
        mut self,
        withheld: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Self {
        self.withheld = withheld
            .into_iter()
            .map(|(architecture, reason)| (architecture.to_owned(), reason.to_owned()))
            .collect();
        self
    }

    /// Why a model declaring `architecture` is withheld from serving, when it is.
    #[must_use]
    pub fn withheld(&self, architecture: &str) -> Option<&str> {
        self.withheld.get(architecture).map(String::as_str)
    }

    /// Whether the service serves a model declaring `architecture`: one the engine runs as a
    /// target, of a family not withheld.
    #[must_use]
    pub fn serves(&self, architecture: &str) -> bool {
        self.targets.contains(architecture) && self.withheld(architecture).is_none()
    }

    /// Whether search lists a repository whose Hub-level architecture is `architecture` as
    /// supported: one the service serves. The Hub describes one file it picks, sometimes a
    /// projector, so `clip` and an absent architecture stay for the per-file check.
    #[must_use]
    pub fn admits_repository(&self, architecture: Option<&str>) -> bool {
        match architecture {
            None | Some(PROJECTOR_ARCHITECTURE) => true,
            Some(architecture) => self.serves(architecture),
        }
    }

    /// Whether a GGUF declaring `architecture` is a separate drafter by its architecture alone:
    /// one the engine binds only as a drafter. An architecture the engine also runs as a target (a
    /// prediction head) is told apart by its tensors.
    #[must_use]
    pub fn is_separate_drafter(&self, architecture: &str) -> bool {
        self.drafters.contains(architecture) && !self.targets.contains(architecture)
    }

    /// Whether a GGUF header declares a drafter: an architecture the engine binds only as a
    /// drafter, or an architecture the engine doesn't run as a target whose `general.tags` mark
    /// it for speculative decoding (a drafter architecture the engine doesn't know yet, such as
    /// a community DFlash conversion). An architecture the engine runs as a target is told apart
    /// by its tensors.
    #[must_use]
    pub fn declares_drafter(&self, architecture: &str, tags: &[String]) -> bool {
        self.is_separate_drafter(architecture)
            || (!self.targets.contains(architecture) && speculative_decoding_tags(tags))
    }
}

/// Whether tags (a Hub repository's, or a GGUF header's `general.tags`) mark a drafter for
/// speculative decoding.
#[must_use]
pub fn speculative_decoding_tags(tags: &[String]) -> bool {
    tags.iter().any(|tag| {
        matches!(
            tag.to_ascii_lowercase().as_str(),
            "speculative-decoding" | "speculative-decoding-draft" | "draft-model" | "speculator"
        )
    })
}

/// What a GGUF is for, read from its header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CandidateFileRole {
    Target {
        architecture: Option<String>,
    },
    Projector,
    Drafter {
        architecture: String,
    },
    /// A file that is not a model: quantization data such as an importance matrix, or a GGUF that
    /// holds no weights.
    Auxiliary,
}

/// The GGUF split header fields that identify a file's slot in a multi-part split GGUF.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SplitMetadata {
    /// Zero-based shard index (`split.no`).
    pub index: u32,
    /// Total shard count (`split.count`).
    pub count: u32,
    /// Optional total tensor count across all shards (`split.tensors.count`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensors_count: Option<u64>,
}

impl SplitMetadata {
    /// Extract `(split.no, split.count, split.tensors.count)` from a GGUF header when the file
    /// belongs to a multi-part split (`split.count > 1` and `split.no < split.count`).
    #[must_use]
    pub fn of(directory: &Directory) -> Option<Self> {
        let index = directory
            .value("split.no")
            .and_then(Value::unsigned)
            .and_then(|value| u32::try_from(value).ok())?;
        let count = directory
            .value("split.count")
            .and_then(Value::unsigned)
            .and_then(|value| u32::try_from(value).ok())?;
        (count > 1 && index < count).then(|| Self {
            index,
            count,
            tensors_count: directory
                .value("split.tensors.count")
                .and_then(Value::unsigned),
        })
    }
}

impl CandidateFileRole {
    /// The role of the file with this header directory and its `general.tags`
    /// ([`crate::gguf::header_tags`]).
    #[must_use]
    pub fn of(
        directory: &Directory,
        tags: &[String],
        architectures: &RecognizedArchitectures,
    ) -> Self {
        if directory.value("general.type").and_then(Value::string) == Some("imatrix") {
            return Self::Auxiliary;
        }
        // A later shard (`split.no > 0`) is never a standalone model, drafter, or projector.
        if SplitMetadata::of(directory).is_some_and(|split| split.index > 0) {
            return Self::Auxiliary;
        }
        // A split's first shard may hold only metadata; any other file without tensors holds no
        // weights.
        let split = directory
            .value("split.count")
            .and_then(Value::unsigned)
            .is_some_and(|count| count > 1);
        if directory.tensors.is_empty() && !split {
            return Self::Auxiliary;
        }
        let architecture = directory
            .value("general.architecture")
            .and_then(Value::string)
            .map(ToOwned::to_owned);
        let tensors = crate::gguf::GgufTensors::of(directory, architecture.as_deref());
        match crate::gguf::role(architecture.as_deref(), tags, tensors, architectures) {
            crate::gguf::GgufRole::Projector => Self::Projector,
            crate::gguf::GgufRole::Drafter => match architecture {
                Some(architecture) => Self::Drafter { architecture },
                None => Self::Target { architecture: None },
            },
            crate::gguf::GgufRole::Model { .. } => Self::Target { architecture },
        }
    }
}

/// Inspect one GGUF header held in memory for both its directory and its catalog-facing metadata
/// (the `general.file_type` quantization among them). The header is parsed once, and its bytes
/// become the directory's: its arrays' payloads are spans of them.
pub fn header_inspection(
    header: Vec<u8>,
) -> Result<(Directory, crate::gguf::GgufInspection), InventoryError> {
    use sha2::Digest;
    let digest = format!("{:x}", sha2::Sha256::digest(&header));
    let length = header.len() as u64;
    let (directory, unknown_types) =
        crate::gguf::known_tensors_and_unknown_types(perchcore_artifacts::gguf::read_header(header))
            .and_then(|(directory, unknown)| {
                directory.require_execution_byte_order().map(|()| (directory, unknown))
            })
            .map_err(|error| InventoryError::Integrity(error.to_string()))?;
    let header_bytes = crate::gguf::header_extent(&directory, length);
    let inspection = crate::gguf::interpret(&directory, &unknown_types, digest, header_bytes)
        .map_err(|error| InventoryError::Integrity(error.to_string()))?;
    Ok((directory, inspection))
}

/// What one GGUF header says about its file, which a candidate needs to group, label and match
/// it. It is a function of the header bytes and the recognized architectures, so it is cached by
/// both.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeaderClassification {
    pub role: CandidateFileRole,
    pub base_repositories: BTreeSet<String>,
    pub quantization: Option<String>,
    pub declared_bytes: u64,
    pub embedded_mtp: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<SplitMetadata>,
}

impl HeaderClassification {
    /// This header's classification for a file of `size_bytes`. A file shorter than the tensor
    /// data its header declares, such as a shard set's skeleton whose directory describes weights
    /// stored in other files, holds no weights: it is auxiliary, never a version, drafter or
    /// projector.
    #[must_use]
    pub fn for_file(mut self, size_bytes: u64) -> Self {
        if size_bytes < self.declared_bytes {
            self.role = CandidateFileRole::Auxiliary;
        }
        self
    }
}

/// Classify one GGUF header held in memory.
pub fn classify_header(
    header: Vec<u8>,
    architectures: &RecognizedArchitectures,
) -> Result<HeaderClassification, InventoryError> {
    let (directory, inspection) = header_inspection(header)?;
    Ok(classify(&directory, &inspection, architectures))
}

/// Classify the GGUF header with this directory and inspection.
pub(crate) fn classify(
    directory: &Directory,
    inspection: &crate::gguf::GgufInspection,
    architectures: &RecognizedArchitectures,
) -> HeaderClassification {
    let architecture = directory
        .value("general.architecture")
        .and_then(Value::string);
    HeaderClassification {
        embedded_mtp: matches!(
            crate::gguf::GgufTensors::of(directory, architecture),
            crate::gguf::GgufTensors::Model { embedded_mtp: true }
        ),
        role: CandidateFileRole::of(directory, &inspection.tags, architectures),
        base_repositories: header_base_repositories(directory),
        quantization: inspection.quantization.clone(),
        declared_bytes: crate::gguf::declared_length(directory),
        split: SplitMetadata::of(directory),
    }
}

/// The header directory of a GGUF on disk (every shard's, for a split file's first shard).
pub fn local_directory(path: &Path) -> Result<Directory, InventoryError> {
    crate::gguf::known_tensors(perchcore_artifacts::gguf::inspect_header(path))
        .map_err(|error| InventoryError::Integrity(format!("{}: {error}", path.display())))
}

/// The lowercase hex sha256 of a GGUF's header bytes on disk, through the aligned tensor-data
/// offset: what assessments and drafter bytes are matched by.
pub fn local_header_digest(path: &Path) -> Result<String, InventoryError> {
    crate::gguf::file_header_digest(path)
        .map_err(|error| InventoryError::Integrity(format!("{}: {error}", path.display())))
}

/// The `local:` digest of a model on disk, from its shards first shard first (see
/// [`crate::gguf::local_model_digest`]).
pub fn local_model_digest(shards: &[PathBuf]) -> Result<String, InventoryError> {
    crate::gguf::local_model_digest_of(shards)
        .map_err(|error| InventoryError::Integrity(error.to_string()))
}

/// The Hugging Face repositories a GGUF names as its base models: `general.base_model.N.repo_url`,
/// or else the repository its organization and name spell (`Qwen` and `Qwen3.5 4B` give
/// `qwen/qwen3.5-4b`), lowercased for lineage comparison.
#[must_use]
pub fn header_base_repositories(directory: &Directory) -> BTreeSet<String> {
    base_model_repositories(&crate::gguf::base_models(directory))
}

/// The repositories `general.base_model.N.*` entries name, lowercased: each one's repository URL,
/// else its organization and name.
#[must_use]
pub fn base_model_repositories(base_models: &[crate::gguf::GgufBaseModel]) -> BTreeSet<String> {
    let field = |value: &Option<String>| {
        value
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(ToOwned::to_owned)
    };
    base_models
        .iter()
        .filter_map(|base| {
            field(&base.repo_url)
                .as_deref()
                .and_then(hugging_face_repository_from_url)
                .or_else(|| {
                    let organization = field(&base.organization)?;
                    let name = field(&base.name)?;
                    let repository = format!("{organization}/{}", name.replace(' ', "-"));
                    (!organization.contains(['/', ' ']) && !name.contains('/'))
                        .then(|| repository.to_lowercase())
                })
        })
        .collect()
}

/// `owner/repository` from a Hugging Face model URL, lowercased for lineage comparison.
#[must_use]
pub fn hugging_face_repository_from_url(url: &str) -> Option<String> {
    let url = url.trim();
    let url = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    let url = url.strip_prefix("www.").unwrap_or(url);
    let rest = url
        .strip_prefix("huggingface.co/")
        .or_else(|| url.strip_prefix("hf.co/"))?;
    let mut parts = rest.split(['/', '?', '#']).filter(|part| !part.is_empty());
    let owner = parts.next()?;
    let repository = parts.next()?;
    Some(format!("{owner}/{repository}").to_lowercase())
}

/// One GGUF of a candidate: its path relative to the candidate root and its size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateGguf {
    pub path: PathBuf,
    pub size_bytes: u64,
}

/// One complete GGUF: a standalone file, or every shard of a split file in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufGroup {
    pub files: Vec<CandidateGguf>,
}

impl GgufGroup {
    #[must_use]
    pub fn primary(&self) -> &CandidateGguf {
        &self.files[0]
    }

    #[must_use]
    pub fn size_bytes(&self) -> u64 {
        self.files
            .iter()
            .map(|file| file.size_bytes)
            .fold(0_u64, u64::saturating_add)
    }
}

/// A stem-matched split set (`<prefix>-NNNNN-of-MMMMM.gguf`) that is missing at least one shard
/// under that naming pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncompleteShardSet {
    pub parent: PathBuf,
    pub prefix: String,
    pub total: u32,
    pub present: BTreeMap<u32, CandidateGguf>,
}

impl IncompleteShardSet {
    /// A present shard whose header is cheap to inspect for `split.tensors.count` (prefers a later
    /// shard since shard 1 carries the tokenizer before `split.*`, falling back to the first
    /// present shard).
    #[must_use]
    pub fn probe_shard(&self) -> Option<&CandidateGguf> {
        self.present
            .iter()
            .find(|(index, _)| **index > 1)
            .or_else(|| self.present.iter().next())
            .map(|(_, file)| file)
    }
}

/// The stem-based partition of a repository or directory's `.gguf` files before header-based
/// completion of any incomplete split sets.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PartitionedGgufs {
    pub complete_splits: Vec<GgufGroup>,
    pub incomplete_splits: Vec<IncompleteShardSet>,
    pub unstemmed: Vec<CandidateGguf>,
}

/// Partition GGUFs by `<prefix>-NNNNN-of-MMMMM.gguf` stem: complete sets (`1..=total`), incomplete
/// sets missing one or more slots, and unstemmed files.
#[must_use]
pub fn partition_ggufs(files: &[CandidateGguf]) -> PartitionedGgufs {
    let mut unstemmed = Vec::new();
    let mut shard_sets = BTreeMap::<(PathBuf, String, u32), BTreeMap<u32, CandidateGguf>>::new();
    for file in files {
        match split_shard(&file.path) {
            Some((prefix, index, total)) => {
                let parent = file
                    .path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_default();
                shard_sets
                    .entry((parent, prefix, total))
                    .or_default()
                    .insert(index, file.clone());
            }
            None => unstemmed.push(file.clone()),
        }
    }
    let mut complete_splits = Vec::new();
    let mut incomplete_splits = Vec::new();
    for ((parent, prefix, total), present) in shard_sets {
        if (1..=total).all(|index| present.contains_key(&index)) {
            complete_splits.push(GgufGroup {
                files: present.into_values().collect(),
            });
        } else {
            incomplete_splits.push(IncompleteShardSet {
                parent,
                prefix,
                total,
                present,
            });
        }
    }
    PartitionedGgufs {
        complete_splits,
        incomplete_splits,
        unstemmed,
    }
}

/// Resolve complete GGUF groups using GGUF split header metadata (`split.no`, `split.count`,
/// `split.tensors.count`) as the single authority for missing/shared shards:
/// - Unstemmed files whose header declares `split.no > 0` are later shards, never standalone
///   models.
/// - For each incomplete stem-matched set, every missing slot `k` (`1..=total`) is matched against
///   the unique unstemmed later shard in the set's directory, else nearest ancestor directory,
///   else descendant directories, whose header declares `split.no == k - 1`, `split.count == total`,
///   and matching `split.tensors.count` when both declare it.
/// - Incomplete or ambiguous sets are dropped rather than guessed.
#[must_use]
pub fn resolve_split_groups(
    partitioned: PartitionedGgufs,
    headers: &BTreeMap<PathBuf, Option<SplitMetadata>>,
) -> Vec<GgufGroup> {
    let mut groups = partitioned.complete_splits;
    let mut stray_later_shards = Vec::<(CandidateGguf, SplitMetadata)>::new();
    for file in partitioned.unstemmed {
        match headers.get(&file.path).copied().flatten() {
            Some(meta) if meta.index > 0 => stray_later_shards.push((file, meta)),
            _ => groups.push(GgufGroup { files: vec![file] }),
        }
    }
    for incomplete in partitioned.incomplete_splits {
        if let Ok(group) =
            complete_split_with_declared(&incomplete, &[], &stray_later_shards, headers)
        {
            groups.push(group);
        }
    }
    groups.sort_by(|left, right| left.primary().path.cmp(&right.primary().path));
    groups
}

/// Complete an incomplete split set using explicitly declared shared later shards (for example
/// an n-gram table when a repository publishes multiple precision variants of the same slot),
/// falling back to unique stray shards for any slot not covered by `declared`.
///
/// Every file in `declared` must carry valid split header metadata (`split.no > 0`, matching
/// `split.count` and `split.tensors.count`) and fill a distinct missing slot of `incomplete`.
pub fn complete_split_with_declared(
    incomplete: &IncompleteShardSet,
    declared: &[CandidateGguf],
    stray: &[(CandidateGguf, SplitMetadata)],
    headers: &BTreeMap<PathBuf, Option<SplitMetadata>>,
) -> Result<GgufGroup, String> {
    let expected_tensors = incomplete
        .present
        .values()
        .find_map(|file| headers.get(&file.path).copied().flatten()?.tensors_count);
    let mut declared_slots = BTreeMap::<u32, CandidateGguf>::new();
    for file in declared {
        let Some(meta) = headers.get(&file.path).copied().flatten() else {
            return Err(format!(
                "declared shared shard {} has no GGUF split metadata",
                file.path.display()
            ));
        };
        if meta.index == 0 {
            return Err(format!(
                "declared shared shard {} is a first shard (split.no == 0)",
                file.path.display()
            ));
        }
        let slot = meta.index + 1;
        if slot > incomplete.total
            || !matches_split_slot(&meta, slot, incomplete.total, expected_tensors)
        {
            return Err(format!(
                "declared shared shard {} does not match split metadata of {}-shard set",
                file.path.display(),
                incomplete.total
            ));
        }
        if incomplete.present.contains_key(&slot) {
            return Err(format!(
                "declared shared shard {} duplicates already-present shard slot {slot}",
                file.path.display()
            ));
        }
        if declared_slots.insert(slot, file.clone()).is_some() {
            return Err(format!(
                "multiple declared shared shards claim shard slot {slot}"
            ));
        }
    }
    let mut resolved = Vec::with_capacity(incomplete.total as usize);
    for slot in 1..=incomplete.total {
        if let Some(file) = incomplete.present.get(&slot) {
            resolved.push(file.clone());
        } else if let Some(file) = declared_slots.get(&slot) {
            resolved.push(file.clone());
        } else if let Some(file) = match_stray_shard(
            &incomplete.parent,
            slot,
            incomplete.total,
            expected_tensors,
            stray,
        ) {
            resolved.push(file.clone());
        } else {
            return Err(format!(
                "missing or ambiguous shard slot {slot} of {}",
                incomplete.total
            ));
        }
    }
    Ok(GgufGroup { files: resolved })
}

fn matches_split_slot(
    meta: &SplitMetadata,
    slot: u32,
    total: u32,
    expected_tensors: Option<u64>,
) -> bool {
    meta.index + 1 == slot
        && meta.count == total
        && match (expected_tensors, meta.tensors_count) {
            (Some(expected), Some(actual)) => expected == actual,
            _ => true,
        }
}

fn match_stray_shard<'a>(
    parent: &Path,
    slot: u32,
    total: u32,
    expected_tensors: Option<u64>,
    stray: &'a [(CandidateGguf, SplitMetadata)],
) -> Option<&'a CandidateGguf> {
    let mut scope: Option<&Path> = Some(parent);
    while let Some(dir) = scope {
        let candidates = stray
            .iter()
            .filter(|(file, meta)| {
                file.path.parent().unwrap_or_else(|| Path::new("")) == dir
                    && matches_split_slot(meta, slot, total, expected_tensors)
            })
            .map(|(file, _)| file)
            .collect::<Vec<_>>();
        if !candidates.is_empty() {
            return (candidates.len() == 1).then(|| candidates[0]);
        }
        scope = dir.parent();
    }
    let descendants = stray
        .iter()
        .filter(|(file, meta)| {
            file.path
                .parent()
                .is_some_and(|dir| dir != parent && dir.starts_with(parent))
                && matches_split_slot(meta, slot, total, expected_tensors)
        })
        .map(|(file, _)| file)
        .collect::<Vec<_>>();
    (descendants.len() == 1).then(|| descendants[0])
}

/// Group GGUFs into complete files by filename stem alone (used only where headers have not been
/// read, such as approximate search counts). Incomplete shard sets are dropped.
#[must_use]
pub fn group_ggufs(files: &[CandidateGguf]) -> Vec<GgufGroup> {
    let partitioned = partition_ggufs(files);
    resolve_split_groups(
        PartitionedGgufs {
            complete_splits: partitioned.complete_splits,
            incomplete_splits: Vec::new(),
            unstemmed: partitioned.unstemmed,
        },
        &BTreeMap::new(),
    )
}

/// `(prefix, index, total)` of a split shard name.
#[must_use]
pub fn split_shard(path: &Path) -> Option<(String, u32, u32)> {
    let name = path.file_name()?.to_str()?;
    let stem = name
        .strip_suffix(".gguf")
        .or_else(|| name.strip_suffix(".GGUF"))?;
    let (left, total) = stem.rsplit_once("-of-")?;
    let (prefix, index) = left.rsplit_once('-')?;
    if index.len() != 5 || total.len() != 5 {
        return None;
    }
    let index = index.parse::<u32>().ok()?;
    let total = total.parse::<u32>().ok()?;
    (index >= 1 && index <= total && total <= 256).then(|| (prefix.to_owned(), index, total))
}

/// Every shard of the split set whose first shard is the repository path `path`, in order, beside
/// it; any other file alone.
#[must_use]
pub fn split_set(path: &str) -> Vec<String> {
    let Some((prefix, 1, total)) = split_shard(Path::new(path)) else {
        return vec![path.to_owned()];
    };
    let (folder, name) = path.rsplit_once('/').map_or(("", path), |(folder, name)| (folder, name));
    let extension = name.rsplit_once('.').map_or("gguf", |(_, extension)| extension);
    (1..=total)
        .map(|index| {
            let shard = format!("{prefix}-{index:05}-of-{total:05}.{extension}");
            if folder.is_empty() {
                shard
            } else {
                format!("{folder}/{shard}")
            }
        })
        .collect()
}

/// The bit width a quantization label names: 4 for `UD-Q4_K_XL` or `IQ4_XS`, 16 for `BF16`.
fn label_bits(label: &str) -> Option<u32> {
    let label = label.to_ascii_uppercase();
    let label = label.strip_prefix("UD-").unwrap_or(&label);
    let digits = |rest: &str| rest.chars().take_while(char::is_ascii_digit).collect::<String>().parse().ok();
    ["IQ", "TQ", "Q"]
        .iter()
        .find_map(|prefix| label.strip_prefix(prefix).and_then(digits))
        .or_else(|| ["BF", "FP", "F", "MXFP", "NVFP"].iter().find_map(|prefix| label.strip_prefix(prefix).and_then(digits)))
}

/// A version's presentation label: its header's quantization (what its weights mostly are), spelled
/// by the file or folder name when that names the same bit width the way its publisher lists it on
/// the Hub (`UD-Q4_K_XL`, `Q4_K_P` for a Q4_K header, `UD-Q2_K_XL` for a mostly IQ2_XS one); a name
/// of another width is ignored, since files are renamed freely. With nothing in the header, the
/// quantization the name spells, else its file stem. Labels never decide compatibility.
#[must_use]
pub fn version_label(path: &Path, header_quantization: Option<&str>) -> String {
    let stem = path
        .file_name()
        .and_then(|name| name.to_str())
        .map(|name| {
            let name = name
                .strip_suffix(".gguf")
                .or_else(|| name.strip_suffix(".GGUF"))
                .unwrap_or(name);
            match name.rsplit_once("-of-") {
                Some((left, _)) if split_shard(path).is_some() => left
                    .rsplit_once('-')
                    .map_or(left, |(prefix, _)| prefix)
                    .to_owned(),
                _ => name.to_owned(),
            }
        })
        .unwrap_or_default();
    let directory = path
        .parent()
        .and_then(|parent| parent.file_name())
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let named = quantization_label(&stem).or_else(|| quantization_label(directory));
    match (header_label(header_quantization), named) {
        (Some(header), Some(named)) if label_bits(&named).is_some() && label_bits(&named) == label_bits(&header) => named,
        (Some(header), _) => header,
        (None, Some(named)) => named,
        (None, None) => stem,
    }
}


fn header_label(header_quantization: Option<&str>) -> Option<String> {
    header_quantization
        .and_then(crate::gguf::quantization_label)
        .map(str::to_owned)
}

fn quantization_label(text: &str) -> Option<String> {
    let tokens = text.split(['-', '.']).collect::<Vec<_>>();
    tokens.iter().enumerate().rev().find_map(|(index, token)| {
        let upper = token.to_ascii_uppercase();
        let quantization = is_quantization_token(&upper);
        quantization.then(|| {
            match index
                .checked_sub(1)
                .and_then(|previous| tokens.get(previous))
            {
                Some(previous) if previous.eq_ignore_ascii_case("UD") => format!("UD-{upper}"),
                _ => upper,
            }
        })
    })
}

fn is_quantization_token(token: &str) -> bool {
    const FLOATS: &[&str] = &["F32", "F16", "BF16", "FP16", "FP32", "MXFP4", "NVFP4"];
    if FLOATS.contains(&token) || token.starts_with("MXFP4_") || token.starts_with("NVFP4_") {
        return true;
    }
    let rest = token
        .strip_prefix("IQ")
        .or_else(|| token.strip_prefix("TQ"))
        .or_else(|| token.strip_prefix('Q'));
    let Some(rest) = rest else {
        return false;
    };
    // One digit of bits: `Q4_0`, `IQ2_XXS`; `q40` is no quantization name.
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    digits == 1
        && rest[digits..]
            .split('_')
            .all(|part| part.bytes().all(|byte| byte.is_ascii_alphanumeric()))
        && (rest.len() == digits || rest.as_bytes()[digits] == b'_')
}

/// A display name from a repository or folder name: separators become spaces and a trailing
/// `GGUF` is dropped, with the `i1` before it that marks a repository of imatrix quants
/// (`mradermacher/Qwen3.5-4B-i1-GGUF` is `Qwen3.5 4B`).
#[must_use]
pub fn display_name(name: &str) -> String {
    let name = name.rsplit('/').next().unwrap_or(name);
    let trimmed = ["-GGUF", "-gguf", "_GGUF", "_gguf", "-Gguf"]
        .iter()
        .find_map(|suffix| name.strip_suffix(suffix))
        .map_or(name, |trimmed| trimmed.strip_suffix("-i1").unwrap_or(trimmed));
    trimmed.replace(['-', '_'], " ")
}

/// How a model on this computer is named: its display name and the quantization label of the
/// variant, the one its file names (`Q4_K_M`, `UD-Q4_K_XL`) or else its header's. The name is the repository's when
/// the file has a Hub identity (`Qwen3.5 4B` for `lmstudio-community/Qwen3.5-4B-GGUF`), else the
/// GGUF's `general.name`, else the file name, else the one base model the header declares, the
/// first that identifies anything (`identifies`), each without its quantization and with
/// separators as spaces. Names are presentation only.
#[must_use]
pub fn model_presentation(
    primary: &Path,
    repository: Option<&str>,
    header_name: Option<&str>,
    header_base_models: &[crate::gguf::GgufBaseModel],
    header_quantization: Option<&str>,
) -> (String, Option<String>) {
    let stem = primary
        .file_name()
        .and_then(|name| name.to_str())
        .map(|name| {
            name.strip_suffix(".gguf")
                .or_else(|| name.strip_suffix(".GGUF"))
                .unwrap_or(name)
        })
        .unwrap_or_default();
    // Header first, as for a candidate version (`version_label`): files are renamed freely.
    let label = match header_quantization {
        Some(quantization) if header_label(Some(quantization)).is_some() => {
            Some(version_label(primary, Some(quantization)))
        }
        _ => quantization_label(stem),
    };
    let without_label = |text: &str| {
        let cleaned = match quantization_label(text) {
            Some(label) => {
                let lower = text.to_ascii_lowercase();
                match lower.rfind(&label.to_ascii_lowercase()) {
                    Some(index) => text[..index].to_owned(),
                    None => text.to_owned(),
                }
            }
            None => text.to_owned(),
        };
        display_name(cleaned.trim_end_matches(['-', '_', '.', ' ']))
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    // A merge declares several bases, and none of them alone names it.
    let base_model = match header_base_models {
        [base] => base.name.as_deref(),
        _ => None,
    };
    let name = repository
        .map(display_name)
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| {
            [header_name, Some(stem), base_model]
                .into_iter()
                .flatten()
                .map(without_label)
                .find(|name| identifies(name))
                .unwrap_or_else(|| without_label(stem))
        });
    let name = if name.trim().is_empty() {
        stem.to_owned()
    } else {
        name
    };
    (name, label)
}

/// Whether a name tells a model apart, judged by its form alone and never against a list of names:
/// it has at least three letters or digits, which a converter's placeholder (`Hf`, from a source
/// directory named `hf`) lacks, and is not only a digest (a source commit, a content address).
fn identifies(name: &str) -> bool {
    name.chars().filter(|c| c.is_alphanumeric()).count() >= 3 && !is_digest(name)
}

/// Whether a name is only a hexadecimal digest: a commit hash (`2639448d…`), or a content digest
/// after its algorithm's name (`sha256 4cd5…` for an Ollama blob, once separators are spaces).
fn is_digest(name: &str) -> bool {
    let is_hex = |text: &str, lengths: std::ops::RangeInclusive<usize>| {
        lengths.contains(&text.len())
            && text.bytes().all(|byte| byte.is_ascii_hexdigit())
            && text.bytes().any(|byte| byte.is_ascii_digit())
    };
    let name = name.trim();
    is_hex(name, 7..=64)
        || name
            .split_once([' ', '-', ':'])
            .is_some_and(|(algorithm, digest)| {
                algorithm.bytes().all(|byte| byte.is_ascii_alphanumeric())
                    && is_hex(digest, 32..=128)
            })
}

/// Whether a version's quantization (the GGUF's `general.file_type` name) is in the Q4_K class,
/// which the repository step recommends among fitting versions.
#[must_use]
pub fn is_q4_k_class(quantization: &str) -> bool {
    quantization.to_ascii_uppercase().starts_with("Q4_K")
}
