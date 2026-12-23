use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

use futures_util::future::BoxFuture;
use hf_hub::HFClient;
use perchcore_service_contracts::models::{
    FoundSource, InstalledModelPackage, InstalledModelPackagesResponse, LocalModelsConfiguration,
    ModelFileRelationship, ModelFileRole, ModelPackage, ModelPackageId,
    ModelPackageInstallationOrigin, ModelPackageSource, ModelRoot, ModelRootKind,
    PackageValidation, ServableModelBundle,
};
use perchcore_service_contracts::{
    ComponentRelationship, ComponentRole, ContentIdentity, HubCacheOwner, Integrity,
    InventoryEntryId, InventoryError, InventoryModel, InventoryProperties, LocalDeclaration,
    ModelAvailability, ModelComponent, ModelLocation, ModelOperation, ModelSource,
    ResolvedComponent, ResolvedModel,
};
use perchcore_service_utils::file_cache::recover_map;
use sha2::{Digest, Sha256};

use crate::cache::{ModelCache, ModelIndexKind};
use crate::candidate_files::RecognizedArchitectures;
use crate::catalog::RecommendableModel;
use crate::download::blob_key;
use crate::gguf;
use crate::hugging_face::HubCredential;
use crate::identity::{content_id, fingerprint, inventory_entry_id, stable_path};
use crate::package_service::PrimaryEvidence;
use crate::snapshot_blobs::RepositoryBlobs;
use crate::store_fs::ensure_store_layout;

/// The failure code of a model whose files are in a format the engine can't read.
pub(crate) const UNSUPPORTED_FORMAT_CODE: &str = "unsupported_format";
/// The failure code of a found model whose file can't be opened.
const UNREADABLE_CODE: &str = "unreadable";
const MAX_SCAN_ENTRIES: usize = 100_000;
/// Upper bound on total filesystem entries visited during one recursive model scan, keeping
/// broad directories (such as a drive root) bounded even when few `.gguf` files are present.
const MAX_SCAN_VISITED_ENTRIES: usize = 100_000;
const MAX_SCAN_DEPTH: usize = 8;
const BACKGROUND_RECONCILIATION_RETRY_DELAY: std::time::Duration =
    std::time::Duration::from_secs(1);

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct CacheEvidence {
    content_id: String,
    observation_key: String,
    metadata_key: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct CachedModelMetadata {
    pub(crate) name: String,
    pub(crate) properties: InventoryProperties,
    pub(crate) supported_parameters: Vec<String>,
}

/// The inventory index: what a scan found, and the evidence each cacheable model was inspected
/// from, which the next scan reuses where it still holds. It is derived from the models on disk
/// alone, so what it lacks is inspected again; the installed packages are derived from its models
/// whenever they are read, and are not kept in it.
#[derive(Debug, serde::Serialize)]
struct InventoryCache {
    models: BTreeMap<InventoryEntryId, InventoryModel>,
    evidence: BTreeMap<InventoryEntryId, CacheEvidence>,
}

type HydratedInventory = (
    BTreeMap<InventoryEntryId, InventoryModel>,
    BTreeMap<InventoryEntryId, CacheEvidence>,
);

/// What a process changes of the inventory index ([`persist_inventory_index`]).
enum IndexChange {
    /// A whole scan: the index is then what it found.
    Scanned {
        models: BTreeMap<InventoryEntryId, InventoryModel>,
        evidence: BTreeMap<InventoryEntryId, CacheEvidence>,
    },
    /// One model published, with its evidence where it is cacheable.
    Published {
        model: InventoryModel,
        evidence: Option<CacheEvidence>,
    },
    /// One model removed.
    Removed(InventoryEntryId),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct InstalledPackageRecord {
    pub(crate) installed: InstalledModelPackage,
    pub(crate) model: InventoryModel,
    pub(crate) primary: Option<PrimaryEvidence>,
}

/// Every installed package occurrence, and every directory inside a location that could not be
/// read. An unreadable directory is skipped so the rest of its location is still listed.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct InstalledPackageSnapshot {
    pub(crate) records: BTreeMap<InventoryEntryId, InstalledPackageRecord>,
    pub(crate) unreadable_directories: BTreeSet<UnreadableDirectory>,
}

/// A directory inside the location `source` names, rooted at `root`, that PerchCore could not
/// read, with why.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct UnreadableDirectory {
    pub(crate) source: FoundSource,
    pub(crate) root: PathBuf,
    pub(crate) path: PathBuf,
    pub(crate) detail: String,
}

impl UnreadableDirectory {
    fn of(root: &ModelRoot, path: PathBuf, detail: String) -> Self {
        let source = match root.kind {
            ModelRootKind::HuggingFaceCache => FoundSource::HuggingFaceCache,
            ModelRootKind::LmStudio => FoundSource::LmStudio,
            ModelRootKind::LlamaCpp => FoundSource::LlamaCpp,
            ModelRootKind::Ollama => FoundSource::Ollama,
            ModelRootKind::Folder => FoundSource::Folder {
                path: root.path.clone(),
            },
        };
        Self {
            source,
            root: root.path.clone(),
            path,
            detail,
        }
    }
}

impl InstalledPackageSnapshot {
    pub(crate) fn response(
        &self,
        revision: u64,
        reconciliation_complete: bool,
    ) -> InstalledModelPackagesResponse {
        self.response_of(revision, reconciliation_complete, |_| true)
    }

    /// One package per content among the occurrences `include` keeps, each represented by its
    /// highest-precedence occurrence.
    pub(crate) fn response_of(
        &self,
        revision: u64,
        reconciliation_complete: bool,
        include: impl Fn(&InstalledPackageRecord) -> bool,
    ) -> InstalledModelPackagesResponse {
        let packages = self
            .records
            .values()
            .filter(|record| include(record))
            .fold(
                BTreeMap::<ModelPackageId, InstalledModelPackage>::new(),
                |mut packages, record| {
                    packages
                        .entry(record.installed.package.id.clone())
                        .and_modify(|selected| {
                            if origin_precedence(record.installed.origin)
                                < origin_precedence(selected.origin)
                            {
                                *selected = record.installed.clone();
                            }
                        })
                        .or_insert_with(|| record.installed.clone());
                    packages
                },
            );
        InstalledModelPackagesResponse {
            revision,
            reconciliation_complete,
            packages: packages.into_values().collect(),
        }
    }

    /// The snapshot files PerchCore's copies of `package_id` are made of, each by repository,
    /// commit and path.
    fn managed_entries(&self, package_id: &ModelPackageId) -> BTreeSet<(String, String, PathBuf)> {
        self.records
            .values()
            .filter(|record| &record.installed.package.id == package_id)
            .flat_map(occurrence_entries)
            .collect()
    }

    /// Whether deleting PerchCore's copies of `package_id` would unlink a snapshot file that a
    /// PerchCore package outside `removing` is served from too. Two packages can name the same
    /// file in one snapshot (a target with its projector, and the same weights found on their own
    /// when the snapshot has several projectors); deleting one deletes the other's file.
    pub(crate) fn shares_managed_files(
        &self,
        package_id: &ModelPackageId,
        removing: &BTreeSet<ModelPackageId>,
    ) -> bool {
        let removed = self.managed_entries(package_id);
        self.records
            .values()
            .filter(|record| {
                &record.installed.package.id != package_id
                    && !removing.contains(&record.installed.package.id)
            })
            .flat_map(occurrence_entries)
            .any(|entry| removed.contains(&entry))
    }
}

/// The snapshot files of a PerchCore occurrence, each by repository, commit and path; none for an
/// occurrence elsewhere.
fn occurrence_entries(record: &InstalledPackageRecord) -> Vec<(String, String, PathBuf)> {
    let (
        ModelPackageInstallationOrigin::PerchCore,
        ModelLocation::PerchCoreCache { components, .. },
        ModelSource::HuggingFace {
            repository, commit, ..
        },
    ) = (
        record.installed.origin,
        &record.model.location,
        &record.model.source,
    )
    else {
        return Vec::new();
    };
    components
        .iter()
        .map(|component| {
            (
                repository.to_lowercase(),
                commit.clone(),
                component.path.clone(),
            )
        })
        .collect()
}

/// Which occurrence of the same content represents it: the managed store, then the Hugging Face
/// cache, LM Studio, llama.cpp, Ollama, and user folders and files.
pub(crate) fn origin_precedence(origin: ModelPackageInstallationOrigin) -> u8 {
    match origin {
        ModelPackageInstallationOrigin::PerchCore => 0,
        ModelPackageInstallationOrigin::HuggingFaceCache => 1,
        ModelPackageInstallationOrigin::LmStudio => 2,
        ModelPackageInstallationOrigin::LlamaCpp => 3,
        ModelPackageInstallationOrigin::Ollama => 4,
        ModelPackageInstallationOrigin::Folder => 5,
    }
}

/// Inventory settings. `local_models` is the local-models configuration in effect before ACN
/// supplies one at runtime: the model roots to scan, added models, hidden models and drafters.
#[derive(Debug, Clone)]
pub struct InventoryConfig {
    /// The model store's root, as given. A store path is named under it by the store's layout
    /// and only joined to it, never compared with a resolved path, which may reach the same file
    /// through links or, on Windows, in the verbatim form: a comparison is between paths resolved
    /// alike (`identity::stable_path`).
    pub root: PathBuf,
    pub cache_root: PathBuf,
    pub local_models: LocalModelsConfiguration,
    pub max_concurrent_downloads: usize,
    pub catalog_models: Vec<RecommendableModel>,
    pub catalog_header_digests: BTreeMap<String, String>,
    pub header_seed: Option<Arc<dyn crate::HeaderSeed>>,
    pub hub_endpoint: Option<String>,
    pub architectures: RecognizedArchitectures,
    pub header_cache_capacity: u64,
    /// The threads root scans may run at once: the service's share of the machine for
    /// background work; one unless the service sets it.
    pub scan_threads: std::num::NonZeroUsize,
}

pub(crate) fn catalog_target(model: &RecommendableModel) -> &ModelPackage {
    match &model.configuration.bundle {
        ServableModelBundle::Standalone { package } => package,
        ServableModelBundle::SpeculativeDecoding { target, .. } => target,
    }
}

/// A model target's projector as a package of its own: what PerchCore stores when the target's
/// weights are found in another app's location, so those weights are never copied. Its one file
/// is the target's projector file, so the target composed of the found weights and this package
/// is exactly the target package.
pub(crate) fn catalog_projector_package(target: &ModelPackage) -> Option<ModelPackage> {
    let projector = target
        .files
        .iter()
        .find(|file| file.role == ModelFileRole::Projector)?;
    let files = vec![projector.clone()];
    Some(ModelPackage {
        id: crate::package_service::canonical_package_id(&files, &[]),
        source: target.source.clone(),
        files,
        relationships: Vec::new(),
        properties: target.properties.clone(),
    })
}

/// The file a store package is known by: its first weights file, or the projector of a projector
/// package.
pub(crate) fn package_primary_path(root: &Path, components: &[ModelComponent]) -> Option<PathBuf> {
    primary_path(root, components).or_else(|| match components {
        [component] if component.role == ComponentRole::Projector => {
            Some(root.join(&component.path))
        }
        _ => None,
    })
}

impl InventoryConfig {
    /// Validate the configuration and establish the paths the store serves, which hardware
    /// volume discovery reads ([`ManagedModelStore::served_paths`]).
    async fn prepare_roots(&self) -> Result<(), InventoryError> {
        validate_config(self)?;
        ensure_store_layout(&self.root).await?;
        tokio::fs::create_dir_all(&self.cache_root)
            .await
            .map_err(io_error)
    }

    fn user_home_dir() -> Option<PathBuf> {
        std::env::var_os("HOME")
            .filter(|value| !value.is_empty())
            .or_else(|| std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()))
            .map(PathBuf::from)
    }

    pub fn default_root() -> Result<PathBuf, InventoryError> {
        let home = Self::user_home_dir().ok_or_else(|| {
            InventoryError::InvalidRequest(
                "cannot determine the user home directory for the model store".to_owned(),
            )
        })?;
        Ok(home.join(".perchcore").join("models"))
    }

    pub fn default_cache_root() -> Result<PathBuf, InventoryError> {
        let home = Self::user_home_dir().ok_or_else(|| {
            InventoryError::InvalidRequest(
                "cannot determine the user home directory for the cache".to_owned(),
            )
        })?;
        Ok(home.join(".perchcore").join("cache"))
    }

    /// Adds enabled Hugging Face cache locations to the initial configuration.
    pub fn add_hugging_face_caches(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        self.local_models
            .roots
            .extend(paths.into_iter().map(|path| ModelRoot {
                kind: ModelRootKind::HuggingFaceCache,
                path,
                enabled: true,
            }));
    }

    pub fn with_roots(root: PathBuf, cache_root: PathBuf) -> Result<Self, InventoryError> {
        if !root.is_absolute() || !cache_root.is_absolute() {
            return Err(InventoryError::InvalidRequest(
                "model store and cache roots must be absolute".to_owned(),
            ));
        }
        Ok(Self {
            root,
            cache_root,
            local_models: LocalModelsConfiguration::default(),
            max_concurrent_downloads: 2,
            catalog_models: Vec::new(),
            catalog_header_digests: BTreeMap::new(),
            header_seed: None,
            architectures: RecognizedArchitectures::default(),
            hub_endpoint: None,
            header_cache_capacity: crate::header_cache::HEADER_CAPACITY_BYTES,
            scan_threads: std::num::NonZeroUsize::MIN,
        })
    }
}

/// Connect timeout for Hub/registry metadata and header-range requests so
/// blackholed endpoints fail promptly instead of stalling ~127 s per OS TCP SYN retry.
pub(crate) const HUB_HTTP_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);
/// Per-request timeout for Hub/registry metadata and small header-range reads
/// (bulk model weight downloads use their own streaming client with stall detection).
pub(crate) const HUB_HTTP_REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// Build the HTTP client used for Hub/registry metadata and header-range requests.
pub(crate) fn build_metadata_http_client() -> Result<reqwest::Client, InventoryError> {
    crate::http_tls::with_extra_ca_certificates(reqwest::Client::builder())
        .connect_timeout(HUB_HTTP_CONNECT_TIMEOUT)
        .timeout(HUB_HTTP_REQUEST_TIMEOUT)
        .build()
        .map_err(|error| InventoryError::Upstream(error.to_string()))
}

/// A Hub client presenting `token`, or an anonymous one. ICN starts with implicit Hub credentials
/// disabled (`isolate_hub_credentials` in the service), so an anonymous client never picks up a
/// token from the environment or the Hugging Face token file.
fn hub_client(config: &InventoryConfig, token: Option<String>) -> Result<HFClient, InventoryError> {
    let mut builder = HFClient::builder().cache_dir(config.root.join("hub"));
    let extra_certs = crate::http_tls::extra_ca_certificates_from_env();
    if !extra_certs.is_empty() {
        let mut client_builder = reqwest::Client::builder().user_agent(format!(
            "perchcore-inference/{}",
            env!("CARGO_PKG_VERSION")
        ));
        for cert in extra_certs {
            client_builder = client_builder.add_root_certificate(cert);
        }
        let custom = client_builder
            .build()
            .map_err(|error| InventoryError::Upstream(error.to_string()))?;
        builder = builder.client(custom);
    }
    if let Some(endpoint) = &config.hub_endpoint {
        builder = builder.endpoint(endpoint.clone());
    }
    if let Some(token) = token {
        builder = builder.token(token);
    }
    builder
        .build()
        .map_err(|error| InventoryError::Upstream(error.to_string()))
}

pub struct ManagedModelStore {
    pub(crate) config: InventoryConfig,
    pub(crate) volume: Arc<crate::download::VolumeWrites>,
    pub(crate) client: HFClient,
    hub_credential: Arc<RwLock<Option<HubCredential>>>,
    pub(crate) http: reqwest::Client,
    pub(crate) models: Arc<RwLock<BTreeMap<InventoryEntryId, InventoryModel>>>,
    pub(crate) operations:
        Arc<tokio::sync::Mutex<BTreeMap<String, Arc<crate::download::DownloadOperation>>>>,
    pub(crate) download_slots: Arc<tokio::sync::Semaphore>,
    pub(crate) cache: ModelCache,
    pub(crate) local_models: Arc<RwLock<LocalModelsConfiguration>>,
    root_scans: Arc<std::sync::Mutex<RootScans>>,
    pub(crate) installed_packages: Arc<RwLock<InstalledPackageSnapshot>>,
    pub(crate) model_assessments:
        Arc<RwLock<BTreeMap<String, crate::cache::CachedModelAssessment>>>,
    /// Legacy `<base>:<variant>` aliases read once at startup from any pre-upgrade
    /// `catalog-affiliations.json` for retired models. Never written.
    pub(crate) legacy_package_aliases: Arc<BTreeMap<ModelPackageId, Vec<String>>>,
    cache_evidence: Arc<RwLock<BTreeMap<InventoryEntryId, CacheEvidence>>>,
    ensure_gate: Arc<tokio::sync::Mutex<()>>,
    ensure_generation: Arc<AtomicU64>,
    /// Advances only when the published installed packages change, so a rescan that finds
    /// nothing new leaves every revision derived from them current.
    packages_revision: Arc<AtomicU64>,
    reconciliation_running: Arc<AtomicBool>,
    reconciliation_complete: Arc<AtomicBool>,
    installed_packages_observer: Arc<RwLock<Option<Weak<dyn InstalledPackagesObserver>>>>,
    ollama_hub_resolution: Arc<AtomicBool>,
    /// The readers of the store's files here, and which of them a removal has claimed.
    pub(crate) readers: Arc<crate::store_fs::Readers>,
}

/// The space the model store's downloads may take on its volume, above the
/// volume's reserve. The composition root supplies it from the volume's
/// reserve owner (`perchcore_executor::platform::volume_space`).
pub trait DownloadSpace: Send + Sync {
    /// The bytes the store's downloads may still write to the volume now,
    /// having written `written` bytes there so far, which the reserve tells
    /// from other programs' writes.
    fn available_bytes(&self, written: u64) -> Result<u64, InventoryError>;
}

impl<F, E> DownloadSpace for F
where
    F: Fn(u64) -> Result<u64, E> + Send + Sync,
    E: std::fmt::Display,
{
    fn available_bytes(&self, written: u64) -> Result<u64, InventoryError> {
        self(written).map_err(|error| InventoryError::Internal(error.to_string()))
    }
}

pub(crate) trait InstalledPackagesObserver: Send + Sync {
    fn installed_packages_changed(&self, revision: u64);
}

struct ReconciliationLease(Arc<AtomicBool>);

impl Drop for ReconciliationLease {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Clone for ManagedModelStore {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            volume: Arc::clone(&self.volume),
            client: self.client.clone(),
            hub_credential: Arc::clone(&self.hub_credential),
            http: self.http.clone(),
            models: Arc::clone(&self.models),
            operations: Arc::clone(&self.operations),
            download_slots: Arc::clone(&self.download_slots),
            cache: self.cache.clone(),
            local_models: Arc::clone(&self.local_models),
            root_scans: Arc::clone(&self.root_scans),
            installed_packages: Arc::clone(&self.installed_packages),
            model_assessments: Arc::clone(&self.model_assessments),
            legacy_package_aliases: Arc::clone(&self.legacy_package_aliases),
            cache_evidence: Arc::clone(&self.cache_evidence),
            ensure_gate: Arc::clone(&self.ensure_gate),
            ensure_generation: Arc::clone(&self.ensure_generation),
            packages_revision: Arc::clone(&self.packages_revision),
            reconciliation_running: Arc::clone(&self.reconciliation_running),
            reconciliation_complete: Arc::clone(&self.reconciliation_complete),
            installed_packages_observer: Arc::clone(&self.installed_packages_observer),
            ollama_hub_resolution: Arc::clone(&self.ollama_hub_resolution),
            readers: Arc::clone(&self.readers),
        }
    }
}

impl ManagedModelStore {
    pub(crate) fn set_installed_packages_observer(
        &self,
        observer: Weak<dyn InstalledPackagesObserver>,
    ) -> Result<(), InventoryError> {
        *self.installed_packages_observer.write().map_err(|_| {
            InventoryError::Internal("installed-package observer lock poisoned".to_owned())
        })? = Some(observer);
        self.notify_installed_packages_changed();
        Ok(())
    }

    fn notify_installed_packages_changed(&self) {
        self.pin_headers();
        let observer = self
            .installed_packages_observer
            .read()
            .ok()
            .and_then(|observer| observer.as_ref().and_then(Weak::upgrade));
        if let Some(observer) = observer {
            observer.installed_packages_changed(self.packages_revision.load(Ordering::Acquire));
        }
    }

    pub(crate) fn installed_packages_response(
        &self,
    ) -> Result<InstalledModelPackagesResponse, InventoryError> {
        self.installed_packages
            .read()
            .map_err(|_| {
                InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
            })
            .map(|snapshot| {
                snapshot.response(
                    self.packages_revision.load(Ordering::Acquire),
                    self.reconciliation_complete.load(Ordering::Acquire),
                )
            })
    }

    /// The installed packages catalog models are made of: every occurrence except hidden found
    /// copies (see `hidden_occurrence`).
    pub(crate) fn catalog_packages_response(
        &self,
    ) -> Result<InstalledModelPackagesResponse, InventoryError> {
        self.installed_packages
            .read()
            .map_err(|_| {
                InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
            })
            .map(|snapshot| {
                let mut response = snapshot.response_of(
                    self.packages_revision.load(Ordering::Acquire),
                    self.reconciliation_complete.load(Ordering::Acquire),
                    |record| !self.hidden_occurrence(record),
                );
                for (composed, _, _) in self.composed_catalog_targets(&snapshot) {
                    if !response.packages.iter().any(|installed| installed.package.id == composed.package.id) {
                        response.packages.push(composed);
                    }
                }
                response
            })
    }

    /// Catalog targets composed of a found exact copy of their weights and PerchCore's projector
    /// package (see `catalog_projector_package`): each the target's own package, installed where its
    /// weights are, plus the records of its weights and projector. Hidden copies compose nothing.
    pub(crate) fn composed_catalog_targets(
        &self,
        records: &InstalledPackageSnapshot,
    ) -> Vec<(InstalledModelPackage, InstalledPackageRecord, InstalledPackageRecord)> {
        self.config
            .catalog_models
            .iter()
            .filter_map(|model| {
                let target = catalog_target(model);
                let projector = catalog_projector_package(target)?;
                let visible = |record: &&InstalledPackageRecord| !self.hidden_occurrence(record);
                let weights = records
                    .records
                    .values()
                    .filter(visible)
                    .filter(|record| {
                        record.installed.package.id != target.id
                            && crate::package_service::exact_target_weights(target, &record.installed.package)
                    })
                    .min_by_key(|record| origin_precedence(record.installed.origin))?;
                let stored = records.records.values().find(|record| {
                    record.installed.package.id == projector.id
                        && record.installed.origin == ModelPackageInstallationOrigin::PerchCore
                })?;
                let validation = [&weights.installed.validation, &stored.installed.validation]
                    .into_iter()
                    .find(|validation| !matches!(validation, PackageValidation::Valid))
                    .cloned()
                    .unwrap_or(PackageValidation::Valid);
                Some((
                    InstalledModelPackage {
                        path: weights.installed.path.clone(),
                        package: target.clone(),
                        origin: weights.installed.origin,
                        validation,
                    },
                    weights.clone(),
                    stored.clone(),
                ))
            })
            .collect()
    }

    /// The composed catalog target `package_id` resolved for serving: its found weights' components
    /// and PerchCore's projector.
    pub(crate) fn composed_catalog_target(
        &self,
        package_id: &ModelPackageId,
    ) -> Result<(ModelPackage, ResolvedModel), InventoryError> {
        let snapshot = self
            .installed_packages
            .read()
            .map_err(|_| InventoryError::Internal("installed package snapshot lock poisoned".to_owned()))?
            .clone();
        let (composed, weights, stored) = self
            .composed_catalog_targets(&snapshot)
            .into_iter()
            .find(|(composed, _, _)| composed.package.id == *package_id)
            .ok_or_else(|| InventoryError::NotFound(package_id.0.clone()))?;
        let resolve = |record: &InstalledPackageRecord| {
            crate::service::resolve_components(&self.config.root, &record.model).map_err(|error| {
                match error {
                    InventoryError::Io(_) => InventoryError::NotFound(package_id.0.clone()),
                    other => other,
                }
            })
        };
        let mut components = resolve(&weights)?;
        let weights_path = composed
            .package
            .primary_weights()
            .map(|file| file.path.clone())
            .ok_or_else(|| InventoryError::NotFound(package_id.0.clone()))?;
        for projector in resolve(&stored)? {
            let declared = stored
                .installed
                .package
                .files
                .first()
                .map(|file| file.path.clone())
                .unwrap_or_else(|| projector.path.clone());
            components.push(ResolvedComponent {
                relationship: Some(ComponentRelationship::ProjectorFor {
                    projector: declared,
                    model: weights_path.clone(),
                }),
                ..projector
            });
        }
        Ok((
            composed.package,
            ResolvedModel {
                model: weights.model,
                components,
            },
        ))
    }

    #[must_use]
    pub fn derived_cache(&self) -> &ModelCache {
        &self.cache
    }

    /// Open the store of `config`, whose downloads take the space
    /// `download_space` reports.
    pub fn open(
        config: InventoryConfig,
        download_space: Arc<dyn DownloadSpace>,
    ) -> BoxFuture<'static, Result<Self, InventoryError>> {
        Box::pin(async move {
            config.prepare_roots().await?;
            let client = hub_client(&config, None)?;
            let http = build_metadata_http_client()?;
            let cache = ModelCache::with_header_capacity_and_seed(
                &config.cache_root,
                config.header_cache_capacity,
                config.header_seed.clone(),
            )
            .map_err(io_error)?;
            let legacy_package_aliases = crate::catalog::load_legacy_package_aliases(&config.root);
            let local_models = Arc::new(RwLock::new(config.local_models.clone()));
            let manager = Self {
                volume: Arc::new(crate::download::VolumeWrites::new(download_space)),
                download_slots: Arc::new(tokio::sync::Semaphore::new(config.max_concurrent_downloads)),
                config,
                client,
                hub_credential: Arc::new(RwLock::new(None)),
                http,
                models: Arc::new(RwLock::new(BTreeMap::new())),
                operations: Arc::new(tokio::sync::Mutex::new(BTreeMap::new())),
                cache,
                local_models,
                root_scans: Arc::default(),
                installed_packages: Arc::new(RwLock::new(InstalledPackageSnapshot::default())),
                model_assessments: Arc::new(RwLock::new(BTreeMap::new())),
                legacy_package_aliases: Arc::new(legacy_package_aliases),
                cache_evidence: Arc::new(RwLock::new(BTreeMap::new())),
                ensure_gate: Arc::new(tokio::sync::Mutex::new(())),
                ensure_generation: Arc::new(AtomicU64::new(0)),
                packages_revision: Arc::new(AtomicU64::new(0)),
                reconciliation_running: Arc::new(AtomicBool::new(false)),
                reconciliation_complete: Arc::new(AtomicBool::new(false)),
                installed_packages_observer: Arc::new(RwLock::new(None)),
                ollama_hub_resolution: Arc::new(AtomicBool::new(false)),
                readers: Arc::default(),
            };
            // The release catalog's headers are pinned from the start; the installed packages' once
            // reconciliation finds them.
            manager.pin_headers();
            manager.request_installed_model_reconciliation();
            Ok(manager)
        })
    }

    /// Resolves the Hub files of unresolved `hf.co` Ollama pulls in the background, and rescans the
    /// Ollama locations when any resolved, so their models take their Hub identity.
    fn request_ollama_hub_resolution(&self) {
        if self
            .ollama_hub_resolution
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let store = self.clone();
        perchcore_service_utils::owner::spawn("the Ollama hub's resolution", async move {
            let _lease = ReconciliationLease(Arc::clone(&store.ollama_hub_resolution));
            let roots = store.resolve_ollama_hub_files().await;
            if !roots.is_empty()
                && let Err(error) = store.rescan_model_roots(roots).await
            {
                tracing::warn!(%error, "rescanning Ollama after resolving Hub files failed");
            }
        });
    }

    pub(crate) fn request_installed_model_reconciliation(&self) {
        if self
            .reconciliation_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let reconciliation = self.clone();
        perchcore_service_utils::owner::spawn("the inventory's reconciliation", async move {
            let _lease = ReconciliationLease(Arc::clone(&reconciliation.reconciliation_running));
            while !reconciliation
                .reconciliation_complete
                .load(Ordering::Acquire)
            {
                match reconciliation.ensure_installed_model_inventory().await {
                    Ok(()) => break,
                    Err(error) => {
                        tracing::warn!(
                            %error,
                            retry_delay_ms = BACKGROUND_RECONCILIATION_RETRY_DELAY.as_millis(),
                            "installed-model reconciliation failed; retrying"
                        );
                        tokio::time::sleep(BACKGROUND_RECONCILIATION_RETRY_DELAY).await;
                    }
                }
            }
        });
    }

    pub async fn ensure_model_inventory(&self) -> Result<(), InventoryError> {
        self.reconcile_model_inventory(false, &ScanScope::All).await
    }

    pub(crate) async fn ensure_installed_model_inventory(&self) -> Result<(), InventoryError> {
        self.reconcile_model_inventory(false, &ScanScope::All).await
    }

    /// Reconciles even when another reconciliation completed meanwhile, because the filesystem or
    /// the configuration changed after it started.
    pub(crate) async fn rescan_model_inventory(&self) -> Result<(), InventoryError> {
        self.reconcile_model_inventory(true, &ScanScope::All).await
    }

    /// Rescans only the named locations; every other location keeps its last scan.
    pub(crate) async fn rescan_model_roots(
        &self,
        roots: BTreeSet<PathBuf>,
    ) -> Result<(), InventoryError> {
        self.reconcile_model_inventory(true, &ScanScope::Roots(roots))
            .await
    }

    pub(crate) fn local_models_configuration(
        &self,
    ) -> Result<LocalModelsConfiguration, InventoryError> {
        self.local_models
            .read()
            .map(|configuration| configuration.clone())
            .map_err(|_| {
                InventoryError::Internal("local-models configuration lock poisoned".to_owned())
            })
    }

    /// Applies a whole configuration and rescans when it differs from the current one. Applying
    /// the same configuration again does nothing. A configuration whose rescan fails is not
    /// applied, so sending it again rescans again.
    pub(crate) async fn configure_local_models(
        &self,
        configuration: LocalModelsConfiguration,
    ) -> Result<bool, InventoryError> {
        validate_local_models(&configuration)?;
        let (previous, roots) = {
            let mut current = self.local_models.write().map_err(|_| {
                InventoryError::Internal("local-models configuration lock poisoned".to_owned())
            })?;
            if *current == configuration {
                return Ok(false);
            }
            let roots = configuration
                .roots
                .iter()
                .filter(|root| !current.roots.contains(root))
                .map(|root| stable_path(&root.path))
                .collect::<BTreeSet<_>>();
            (
                std::mem::replace(&mut *current, configuration.clone()),
                roots,
            )
        };
        if let Err(error) = self.rescan_model_roots(roots).await {
            let mut current = self.local_models.write().map_err(|_| {
                InventoryError::Internal("local-models configuration lock poisoned".to_owned())
            })?;
            if *current == configuration {
                *current = previous;
            }
            return Err(error);
        }
        Ok(true)
    }

    async fn reconcile_model_inventory(
        &self,
        force: bool,
        scope: &ScanScope,
    ) -> Result<(), InventoryError> {
        let observed_generation = self.ensure_generation.load(Ordering::Acquire);
        let _guard = self.ensure_gate.lock().await;
        if !force && self.ensure_generation.load(Ordering::Acquire) != observed_generation {
            return Ok(());
        }

        let live_models = self
            .models
            .read()
            .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?
            .clone();
        let mut attempt = 0_u8;
        let (discovered, next_evidence, installed_packages) =
            loop {
                let config = self.config.clone();
                let local = self.local_models_configuration()?;
                let cache = self.cache.clone();
                let scan_live_models = live_models.clone();
                let previous = self
                    .root_scans
                    .lock()
                    .map_err(|_| InventoryError::Internal("root scan lock poisoned".to_owned()))?
                    .clone();
                let scan_scope = if attempt == 0 {
                    scope.clone()
                } else {
                    ScanScope::All
                };
                let scan_result = perchcore_service_utils::blocking::run(move || {
                    scan(
                        &config,
                        &local,
                        &cache,
                        &scan_live_models,
                        &ScannedRoots {
                            scope: scan_scope,
                            previous,
                        },
                    )
                })
                .await?;
                *self.root_scans.lock().map_err(|_| {
                    InventoryError::Internal("root scan lock poisoned".to_owned())
                })? = scan_result.root_scans.clone();
                let discovered = scan_result.models;

                let mut next_evidence = BTreeMap::new();

                for model in discovered.values() {
                    if !is_cacheable_model(model)? {
                        continue;
                    }
                    let evidence = CacheEvidence {
                        content_id: model.content_id.0.clone(),
                        observation_key: scan_result
                            .observations
                            .get(&model.id)
                            .cloned()
                            .ok_or_else(|| {
                                InventoryError::Internal(format!(
                                    "ready model {} has no discovery observation",
                                    model.id.0
                                ))
                            })?,
                        metadata_key: scan_result
                            .metadata_keys
                            .get(&model.id)
                            .cloned()
                            .ok_or_else(|| {
                                InventoryError::Internal(format!(
                                    "ready model {} has no metadata evidence",
                                    model.id.0
                                ))
                            })?,
                    };
                    next_evidence.insert(model.id.clone(), evidence);
                }

                let package_manager = self.clone();
                let package_models = discovered.clone();
                let unreadable_directories = scan_result.unreadable_directories;
                let installed_packages = perchcore_service_utils::blocking::run(move || {
                    package_manager
                        .build_installed_package_snapshot(&package_models, unreadable_directories)
                })
                .await?;

                if inventory_snapshot_is_current(
                    &self.config.root,
                    &discovered,
                    &scan_result.observations,
                ) {
                    break (discovered, next_evidence, installed_packages);
                }
                attempt += 1;
                if attempt >= 3 {
                    return Err(InventoryError::ConcurrentMutation(
                        "model artifacts changed during three consecutive inventory attempts"
                            .to_owned(),
                    ));
                }
            };

        persist_inventory_index(
            &self.cache,
            IndexChange::Scanned {
                models: discovered.clone(),
                evidence: next_evidence.clone(),
            },
        )
        .await;
        *self
            .models
            .write()
            .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))? =
            discovered;
        *self
            .cache_evidence
            .write()
            .map_err(|_| InventoryError::Internal("inventory cache lock poisoned".to_owned()))? =
            next_evidence;
        let installed_packages_changed = {
            let mut current = self.installed_packages.write().map_err(|_| {
                InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
            })?;
            let changed = *current != installed_packages;
            *current = installed_packages;
            changed
        };
        self.ensure_generation.fetch_add(1, Ordering::AcqRel);
        self.request_ollama_hub_resolution();
        let became_authoritative = !self.reconciliation_complete.swap(true, Ordering::AcqRel);
        if installed_packages_changed {
            self.pin_headers();
        }
        if !(installed_packages_changed || became_authoritative) {
            return Ok(());
        }
        let revision = self.packages_revision.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some(observer) = self
            .installed_packages_observer
            .read()
            .ok()
            .and_then(|observer| observer.as_ref().and_then(Weak::upgrade))
        {
            observer.installed_packages_changed(revision);
        }
        Ok(())
    }

    /// Who a saved read of a gated or private repository's files belongs to: the anonymous caller, or
    /// the credential that read them. Public repositories share one scope (empty), so their reads are
    /// cached for everyone; a restricted repository's reads are served again only to the same
    /// credential, so signing out (or into another account) never shows files it can no longer read.
    pub(crate) fn restricted_access_scope(&self, restricted: bool) -> String {
        if !restricted {
            return String::new();
        }
        self.hub_token().map_or_else(
            || ":anonymous".to_owned(),
            |token| {
                use sha2::{Digest, Sha256};
                format!(":credential-{:x}", Sha256::digest(token.as_bytes()))
            },
        )
    }

    /// The Hugging Face token presented on Hub requests, when one is configured.
    #[must_use]
    pub fn hub_token(&self) -> Option<String> {
        self.hub_credential().map(|credential| credential.token)
    }

    pub(crate) fn hub_credential(&self) -> Option<HubCredential> {
        self.hub_credential
            .read()
            .ok()
            .and_then(|credential| credential.clone())
    }

    /// Replaces the Hugging Face token presented on every later Hub request; `None` makes them
    /// anonymous. Every clone of this store shares the credential.
    pub fn configure_hub_credential(&self, token: Option<String>) -> Result<(), InventoryError> {
        let credential = match token {
            Some(token) => {
                let token = token.trim().to_owned();
                if token.is_empty() {
                    return Err(InventoryError::InvalidRequest(
                        "a Hugging Face token must not be empty".to_owned(),
                    ));
                }
                Some(HubCredential {
                    client: hub_client(&self.config, Some(token.clone()))?,
                    token,
                })
            }
            None => None,
        };
        *self
            .hub_credential
            .write()
            .map_err(|_| InventoryError::Internal("Hub credential lock poisoned".to_owned()))? =
            credential;
        Ok(())
    }

    pub fn root(&self) -> &Path {
        &self.config.root
    }

    /// The paths the store serves, which exist once it is open: the volumes of its own root,
    /// which downloads write, and of the derived cache. Discovery serves them.
    pub fn served_paths(&self) -> Vec<PathBuf> {
        vec![self.config.root.clone(), self.config.cache_root.clone()]
    }

    /// Ensure the model currently selected by the process has an inventory
    /// identity, even when its file is outside configured discovery roots.
    pub async fn register_active_model(
        &self,
        path: &Path,
        display_name: Option<&str>,
    ) -> Result<InventoryEntryId, InventoryError> {
        let canonical = path.canonicalize().map_err(io_error)?;
        if !canonical.is_file() {
            return Err(InventoryError::InvalidRequest(format!(
                "active model is not a regular file: {}",
                path.display()
            )));
        }
        let existing = self
            .models
            .read()
            .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?
            .values()
            .find(|model| model_primary_path(&self.config.root, model).as_ref() == Some(&canonical))
            .map(|model| model.id.clone());
        if let Some(id) = existing {
            return Ok(id);
        }

        let metadata = canonical.metadata().map_err(io_error)?;
        let component = ModelComponent {
            path: canonical.file_name().map(PathBuf::from).ok_or_else(|| {
                InventoryError::InvalidRequest("active model has no filename".to_owned())
            })?,
            role: ComponentRole::Weights,
            size_bytes: metadata.len(),
            content: ContentIdentity::FileIdentity {
                value: file_identity(&canonical, &metadata),
            },
            shard_index: None,
            relationship: None,
        };
        let content = content_id(std::slice::from_ref(&component));
        let id = inventory_entry_id("active-file", &canonical, &content);
        let timestamp = now();
        let mut model = build_model(
            id.clone(),
            content,
            timestamp,
            timestamp,
            ModelSource::Local {
                declared_by: LocalDeclaration::ActiveProcess,
            },
            ModelLocation::File {
                path: canonical.clone(),
                component,
                integrity: Integrity::Unverified {
                    reason: "active_process".to_owned(),
                },
            },
            &canonical,
            false,
            &self.cache,
        )?;
        if let Some(name) = display_name {
            model.name = name.to_owned();
        }
        self.complete_and_publish_model(model).await?;
        Ok(id)
    }

    pub(crate) async fn complete_and_publish_model(
        &self,
        model: InventoryModel,
    ) -> Result<InventoryModel, InventoryError> {
        let _guard = self.ensure_gate.lock().await;
        let evidence = is_cacheable_model(&model)?
            .then(|| {
                Ok::<_, InventoryError>(CacheEvidence {
                    content_id: model.content_id.0.clone(),
                    observation_key: model_observation_key(&self.config.root, &model)?,
                    metadata_key: model_metadata_evidence_for_model(&model)?,
                })
            })
            .transpose()?;
        let installed = {
            let mut snapshot_models = self
                .models
                .read()
                .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?
                .clone();
            snapshot_models.insert(model.id.clone(), model.clone());
            let unreadable_directories = self
                .installed_packages
                .read()
                .map_err(|_| {
                    InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
                })?
                .unreadable_directories
                .clone();
            self.build_installed_package_snapshot(&snapshot_models, unreadable_directories)?
        };
        persist_inventory_index(
            &self.cache,
            IndexChange::Published {
                model: model.clone(),
                evidence: evidence.clone(),
            },
        )
        .await;
        self.models
            .write()
            .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?
            .insert(model.id.clone(), model.clone());
        {
            let mut cache = self.cache_evidence.write().map_err(|_| {
                InventoryError::Internal("inventory cache lock poisoned".to_owned())
            })?;
            if let Some(evidence) = evidence {
                cache.insert(model.id.clone(), evidence);
            } else {
                cache.remove(&model.id);
            }
        }
        *self.installed_packages.write().map_err(|_| {
            InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
        })? = installed;
        self.ensure_generation.fetch_add(1, Ordering::Release);
        self.packages_revision.fetch_add(1, Ordering::Release);
        self.notify_installed_packages_changed();
        Ok(model)
    }

    /// Let the models `ids` go from the inventory, in one step.
    pub(crate) async fn remove_published_models(
        &self,
        ids: &[InventoryEntryId],
    ) -> Result<(), InventoryError> {
        let _guard = self.ensure_gate.lock().await;
        for id in ids {
            persist_inventory_index(&self.cache, IndexChange::Removed(id.clone())).await;
        }
        {
            let mut models = self
                .models
                .write()
                .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?;
            for id in ids {
                models.remove(id);
            }
        }
        {
            let mut cache = self.cache_evidence.write().map_err(|_| {
                InventoryError::Internal("inventory cache lock poisoned".to_owned())
            })?;
            for id in ids {
                cache.remove(id);
            }
        }
        {
            let mut installed = self.installed_packages.write().map_err(|_| {
                InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
            })?;
            for id in ids {
                installed.records.remove(id);
            }
        }
        self.ensure_generation.fetch_add(1, Ordering::Release);
        self.packages_revision.fetch_add(1, Ordering::Release);
        self.notify_installed_packages_changed();
        Ok(())
    }
}

fn is_cacheable_model(model: &InventoryModel) -> Result<bool, InventoryError> {
    match (&model.availability, &model.properties) {
        (ModelAvailability::Available { .. }, InventoryProperties::Inspected { .. }) => Ok(true),
        (ModelAvailability::InvalidArtifact { .. }, InventoryProperties::Unavailable { .. }) => {
            Ok(true)
        }
        (
            ModelAvailability::IncompatibleArtifact { .. },
            InventoryProperties::Unavailable { .. },
        ) => Ok(true),
        (ModelAvailability::Available { .. }, _) => Err(InventoryError::Internal(format!(
            "ready model {} has incomplete properties",
            model.id.0
        ))),
        (
            ModelAvailability::InvalidArtifact { .. }
            | ModelAvailability::IncompatibleArtifact { .. },
            _,
        ) => Err(InventoryError::Internal(format!(
            "unavailable model {} has inconsistent properties",
            model.id.0
        ))),
        _ => Ok(false),
    }
}

fn inventory_snapshot_is_current(
    root: &Path,
    models: &BTreeMap<InventoryEntryId, InventoryModel>,
    observations: &BTreeMap<InventoryEntryId, String>,
) -> bool {
    models
        .values()
        .filter(|model| {
            matches!(
                model.availability,
                ModelAvailability::Available { .. }
                    | ModelAvailability::InvalidArtifact { .. }
                    | ModelAvailability::IncompatibleArtifact { .. }
            )
        })
        .all(|model| {
            observations.get(&model.id).is_some_and(|observed| {
                model_observation_key(root, model).is_ok_and(|current| current == *observed)
            })
        })
}

fn load_inventory_index(cache: &ModelCache) -> HydratedInventory {
    decode_inventory_index(cache.read_inventory())
}

/// The models and evidence of the inventory index `index`, each entry that decodes, none where
/// there is no index.
fn decode_inventory_index(
    index: Option<serde_json::Map<String, serde_json::Value>>,
) -> HydratedInventory {
    let Some(mut index) = index else {
        return (BTreeMap::new(), BTreeMap::new());
    };
    let raw_models = recover_map::<InventoryModel>(index.remove("models"), MAX_SCAN_ENTRIES);
    let raw_evidence = recover_map::<CacheEvidence>(index.remove("evidence"), MAX_SCAN_ENTRIES);
    let mut models = BTreeMap::new();
    for (raw_id, model) in raw_models {
        let Ok(id) = InventoryEntryId::parse(raw_id) else {
            continue;
        };
        if model.id != id {
            continue;
        }
        models.insert(id, model);
    }
    let mut evidence = BTreeMap::new();
    for (raw_id, entry) in raw_evidence {
        let Ok(id) = InventoryEntryId::parse(raw_id) else {
            continue;
        };
        if !models.contains_key(&id) {
            continue;
        }
        evidence.insert(id, entry);
    }
    (models, evidence)
}

/// Apply `change` to the inventory index as it is on disk, its record's lock held from the read
/// to the write, so what another process published or removed meanwhile is kept: a model
/// published or removed changes its own entry alone. A scan replaces the whole index, as it is
/// the index derived again from every model on disk; a model another process published after the
/// scan read the disk is then inspected again by the next scan, never served from evidence that
/// does not hold. It runs on the blocking pool, as another process may hold the lock.
async fn persist_inventory_index(cache: &ModelCache, change: IndexChange) {
    let cache = cache.clone();
    perchcore_service_utils::blocking::run(move || {
        cache.update_inventory(|held| {
            let (models, evidence) = match change {
                IndexChange::Scanned { models, evidence } => (models, evidence),
                IndexChange::Published {
                    model,
                    evidence: published,
                } => {
                    let (mut models, mut evidence) = decode_inventory_index(held);
                    match published {
                        Some(published) => {
                            evidence.insert(model.id.clone(), published);
                        }
                        None => {
                            evidence.remove(&model.id);
                        }
                    }
                    models.insert(model.id.clone(), model);
                    (models, evidence)
                }
                IndexChange::Removed(id) => {
                    let (mut models, mut evidence) = decode_inventory_index(held);
                    models.remove(&id);
                    evidence.remove(&id);
                    (models, evidence)
                }
            };
            InventoryCache { models, evidence }
        });
    })
    .await;
}

fn model_primary_path(root: &Path, model: &InventoryModel) -> Option<PathBuf> {
    let component = primary_weight_component(model.location.components())?;
    let path = match (&model.location, &model.source) {
        (
            ModelLocation::PerchCoreCache { .. },
            ModelSource::HuggingFace {
                repository, commit, ..
            },
        ) => root
            .join("hub")
            .join(hf_repo_dir(repository))
            .join("snapshots")
            .join(commit)
            .join(&component.path),
        (ModelLocation::HuggingFaceCache { cache_root, .. }, _) => cache_root.join(&component.path),
        (ModelLocation::Directory { root, .. } | ModelLocation::External { root, .. }, _) => {
            root.join(&component.path)
        }
        (ModelLocation::File { path, .. }, _) => path.clone(),
        _ => return None,
    };
    path.canonicalize().ok()
}

fn validate_config(config: &InventoryConfig) -> Result<(), InventoryError> {
    if !config.root.is_absolute() {
        return Err(InventoryError::InvalidRequest(
            "model store root must be absolute".to_owned(),
        ));
    }
    if !config.cache_root.is_absolute() {
        return Err(InventoryError::InvalidRequest(
            "cache root must be absolute".to_owned(),
        ));
    }
    if config.max_concurrent_downloads == 0 {
        return Err(InventoryError::InvalidRequest(
            "max_concurrent_downloads must be positive".to_owned(),
        ));
    }
    validate_local_models(&config.local_models)
}

fn validate_local_models(configuration: &LocalModelsConfiguration) -> Result<(), InventoryError> {
    for root in &configuration.roots {
        if !root.path.is_absolute() {
            return Err(InventoryError::InvalidRequest(format!(
                "model location must be absolute: {}",
                root.path.display()
            )));
        }
    }
    for attachment in &configuration.contexts {
        if let perchcore_service_contracts::models::ContextChoice::Fixed { tokens: 0 } =
            attachment.context
        {
            return Err(InventoryError::InvalidRequest(format!(
                "context length for {} must be positive",
                attachment.model_id
            )));
        }
    }
    Ok(())
}

struct InventoryScan {
    models: BTreeMap<InventoryEntryId, InventoryModel>,
    observations: BTreeMap<InventoryEntryId, String>,
    metadata_keys: BTreeMap<InventoryEntryId, String>,
    root_scans: RootScans,
    unreadable_directories: BTreeSet<UnreadableDirectory>,
}

/// Which locations a reconciliation scans. `Roots` names canonical location paths.
#[derive(Debug, Clone)]
pub(crate) enum ScanScope {
    All,
    Roots(BTreeSet<PathBuf>),
}

/// The last scan of each location, by kind and canonical path, reused for locations outside a
/// reconciliation's scope.
type RootScans = BTreeMap<(ModelRootKind, PathBuf), LocationScan>;

/// Directories a scan could not read, each with why.
pub(crate) type UnreadableDirectories = BTreeMap<PathBuf, String>;

/// What scanning one location found: its candidates, and the directories inside it that could not
/// be read, which the scan skipped.
#[derive(Debug, Clone, Default)]
pub(crate) struct LocationScan {
    pub(crate) candidates: Vec<DiscoveryCandidate>,
    pub(crate) unreadable: UnreadableDirectories,
}

struct ScannedRoots {
    scope: ScanScope,
    previous: RootScans,
}

impl ScannedRoots {
    /// The previous scan of a location outside the scope, while all its files are still there.
    fn reusable(
        &self,
        key: &(ModelRootKind, PathBuf),
        inventory_root: &Path,
    ) -> Option<&LocationScan> {
        let in_scope = match &self.scope {
            ScanScope::All => true,
            ScanScope::Roots(roots) => roots.contains(&key.1),
        };
        if in_scope {
            return None;
        }
        self.previous.get(key).filter(|scan| {
            scan.candidates
                .iter()
                .all(|DiscoveryCandidate::Artifact(candidate)| {
                    artifact_observation_key(inventory_root, &candidate.source, &candidate.location)
                        .is_ok()
                })
        })
    }
}

fn scan(
    config: &InventoryConfig,
    local: &LocalModelsConfiguration,
    cache: &ModelCache,
    live_models: &BTreeMap<InventoryEntryId, InventoryModel>,
    scanned: &ScannedRoots,
) -> Result<InventoryScan, InventoryError> {
    let declared = DeclaredProjectors::new(local, &config.catalog_models);
    let mut discovered = Vec::new();
    scan_managed(config, &declared, cache, &mut discovered)?;

    // Roots scan in precedence order, so the first occurrence of a path is the preferred one. A
    // root that cannot be read is skipped for this reconciliation rather than hiding every other
    // location's models; a directory inside a root that cannot be read is skipped and reported,
    // rather than hiding the rest of its root. Each root is keyed by its path resolved once, so
    // a link changed during the scan never splits one root's keys.
    let managed_hub = stable_path(&config.root.join("hub"));
    let mut distinct = BTreeSet::new();
    let mut roots = local
        .roots
        .iter()
        .filter(|root| root.enabled)
        .map(|root| ((root.kind, stable_path(&root.path)), root.clone()))
        .collect::<Vec<_>>();
    roots.sort_by_key(|((kind, _), _)| *kind);
    roots.retain(|((_, resolved), _)| *resolved != managed_hub && distinct.insert(resolved.clone()));
    let mut root_scans = RootScans::new();
    let mut stale_roots = Vec::new();
    for (key, root) in &roots {
        match scanned.reusable(key, &config.root) {
            Some(scan) => {
                root_scans.insert(key.clone(), scan.clone());
            }
            None => stale_roots.push((key.clone(), root.clone())),
        }
    }
    let concurrency = config.scan_threads.get().min(8);
    for roots in stale_roots.chunks(concurrency) {
        let root_results = std::thread::scope(|scope| {
            roots
                .iter()
                .map(|(_, root)| {
                    let declared = &declared;
                    seismic_threads::spawn_scoped(scope, "inventory-scan", move || {
                        crate::local_roots::scan_root(
                            root,
                            declared,
                            cache,
                            &config.architectures,
                        )
                    }).expect("invariant violated: the host starts a thread")
                })
                .collect::<Vec<_>>()
                .into_iter()
                .zip(roots)
                .map(|(handle, (_, root))| {
                    let result = handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                    result.unwrap_or_else(|error| {
                        tracing::warn!(
                            root = %root.path.display(),
                            kind = ?root.kind,
                            %error,
                            "model location could not be scanned"
                        );
                        LocationScan::default()
                    })
                })
                .collect::<Vec<_>>()
        });
        for ((key, _), scan) in roots.iter().zip(root_results) {
            root_scans.insert(key.clone(), scan);
        }
    }
    let mut unreadable_directories = BTreeSet::new();
    for (key, root) in &roots {
        if let Some(scan) = root_scans.get(key) {
            discovered.extend(scan.candidates.iter().cloned());
            unreadable_directories.extend(scan.unreadable.iter().map(|(path, detail)| {
                UnreadableDirectory::of(root, path.clone(), detail.clone())
            }));
        }
    }
    crate::local_roots::scan_attached_drafters(local, &mut discovered);
    let (mut cached_models, cached_evidence) =
        load_inventory_index(&ModelCache::new(&config.cache_root).map_err(io_error)?);
    // The durable entry controls cache validity. Overlay only transient runtime state for an entry
    // that independently survived durable schema validation.
    for (id, durable) in &mut cached_models {
        if let Some(live) = live_models
            .get(id)
            .filter(|live| live.content_id == durable.content_id)
        {
            *durable = live.clone();
        }
    }

    // Earlier external sources have higher precedence for the same canonical path. Catalog-derived
    // packages retain distinct identities when they intentionally share a primary weights file.
    let mut seen_paths = BTreeSet::new();
    let mut models = BTreeMap::new();
    let mut observations = BTreeMap::new();
    let mut metadata_keys = BTreeMap::new();
    let mut stale = Vec::new();
    for candidate in discovered {
        let canonical = stable_path(candidate.primary_path());
        let path_is_distinct = match &candidate {
            DiscoveryCandidate::Artifact(candidate) => {
                if matches!(candidate.location, ModelLocation::PerchCoreCache { .. }) {
                    // Catalog packages can intentionally share a primary weights file. They remain
                    // distinct by complete package content while claiming the path against later
                    // external-cache discovery.
                    seen_paths.insert(canonical);
                    true
                } else {
                    seen_paths.insert(canonical)
                }
            }
        };
        if path_is_distinct {
            match candidate {
                DiscoveryCandidate::Artifact(candidate) => {
                    let observation_key = artifact_observation_key(
                        &config.root,
                        &candidate.source,
                        &candidate.location,
                    )?;
                    let metadata_key = model_metadata_evidence(
                        &candidate.content_id,
                        candidate
                            .primary
                            .file_name()
                            .and_then(|value| value.to_str())
                            .unwrap_or("local model"),
                    )?;
                    observations.insert(candidate.id.clone(), observation_key.clone());
                    metadata_keys.insert(candidate.id.clone(), metadata_key.clone());
                    if let Some(model) = reuse_metadata(
                        &candidate,
                        &observation_key,
                        &metadata_key,
                        &cached_models,
                        &cached_evidence,
                    ) {
                        models.insert(model.id.clone(), model);
                    } else {
                        stale.push(candidate);
                    }
                }
            }
        }
    }

    // Enrichment is bounded across candidates, rather than being serialized by directory.
    for candidates in stale.chunks(concurrency) {
        let enriched = std::thread::scope(|scope| {
            candidates
                .iter()
                .map(|candidate| seismic_threads::spawn_scoped(scope, "inventory-enrich", move || enrich_candidate(candidate, cache)).expect("invariant violated: the host starts a thread"))
                .collect::<Vec<_>>()
                .into_iter()
                .map(|handle| handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
                .collect::<Result<Vec<_>, InventoryError>>()
        })?;
        for model in enriched {
            models.insert(model.id.clone(), model);
        }
    }
    Ok(InventoryScan {
        models,
        observations,
        metadata_keys,
        root_scans,
        unreadable_directories,
    })
}

fn scan_managed(
    config: &InventoryConfig,
    declared: &DeclaredProjectors,
    cache: &ModelCache,
    output: &mut Vec<DiscoveryCandidate>,
) -> Result<(), InventoryError> {
    let managed = config.root.join("hub");
    if !managed.is_dir() {
        return Ok(());
    }
    // A committed removal's models are gone, whatever of their files is left on disk.
    let removed = crate::store_fs::committed_entries(&crate::store_fs::model_store(&config.root)?)?;
    let found = output.len();
    let mut count = 0;
    for repo_entry in read_dir_sorted(&managed)? {
        let repo_name = repo_entry.file_name().to_string_lossy().into_owned();
        let Some(repository) = parse_hf_repo_dir(&repo_name) else {
            continue;
        };
        let repository_root = repo_entry.path();
        let snapshots = read_dir_sorted(&repository_root.join("snapshots"))?;
        for snapshot_entry in snapshots {
            let snapshot_kind = snapshot_entry.file_type().map_err(io_error)?;
            // A snapshot being staged, or set aside, is the store's temporary
            // (`seismic_io::Store::stage`), never a commit.
            if !snapshot_kind.is_dir() || snapshot_kind.is_symlink() || snapshot_entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            count += 1;
            if count > MAX_SCAN_ENTRIES {
                return Err(InventoryError::Io(
                    "managed model scan exceeded entry bound".to_owned(),
                ));
            }
            let snapshot = snapshot_entry.path();
            let commit = snapshot_entry.file_name().to_string_lossy().into_owned();
            append_discovered_groups(
                &repository,
                &repository_root,
                &snapshot,
                &commit,
                &declared.for_snapshot(&repository, &commit, &snapshot),
                cache,
                &config.architectures,
                output,
            )?;
            for package in config
                .catalog_models
                .iter()
                .flat_map(|model| {
                    let target = catalog_target(model);
                    let draft = match &model.configuration.bundle {
                        ServableModelBundle::SpeculativeDecoding {
                            draft_source:
                                perchcore_service_contracts::models::SpeculativeDraftSource::Separate {
                                    draft,
                                },
                            ..
                        } => Some(draft.clone()),
                        _ => None,
                    };
                    std::iter::once(target.clone())
                        .chain(draft)
                        .chain(catalog_projector_package(target))
                })
            {
                let ModelPackageSource::HuggingFace {
                    repository: package_repository,
                    revision,
                } = &package.source
                else {
                    continue;
                };
                if !package_repository.eq_ignore_ascii_case(&repository) {
                    continue;
                }
                let components = components_for_catalog_package(&package)?;
                if !catalog_components_present(&snapshot, &repository_root, &components) {
                    continue;
                }
                let primary = match package_primary_path(&snapshot, &components) {
                    Some(path) => path,
                    None => continue,
                };
                let content = content_id(&components);
                let id = inventory_entry_id("perchcore-cache", &snapshot, &content);
                let timestamp = modified_seconds(&snapshot).unwrap_or_else(now);
                output.push(DiscoveryCandidate::Artifact(Box::new(ArtifactCandidate {
                    id,
                    content_id: content,
                    created: timestamp,
                    ready_at: timestamp,
                    source: ModelSource::HuggingFace {
                        repository: package_repository.clone(),
                        requested_revision: revision.clone(),
                        commit: commit.clone(),
                        metadata: None,
                    },
                    location: ModelLocation::PerchCoreCache {
                        total_bytes: components
                            .iter()
                            .map(|item| item.size_bytes)
                            .fold(0_u64, u64::saturating_add),
                        components,
                        integrity: Integrity::Verified {
                            method: "catalog_content_identity".to_owned(),
                        },
                    },
                    primary,
                    deletable: true,
                    unsupported_format: None,
                })));
            }
        }
    }
    if !removed.is_empty() {
        let mut scanned = output.split_off(found);
        scanned.retain(|candidate| !removed_by(&removed, candidate));
        output.append(&mut scanned);
    }
    Ok(())
}

/// Whether a committed removal named one of `candidate`'s snapshot entries ([`scan_managed`]).
fn removed_by(removed: &BTreeSet<PathBuf>, candidate: &DiscoveryCandidate) -> bool {
    let DiscoveryCandidate::Artifact(candidate) = candidate;
    let (ModelLocation::PerchCoreCache { components, .. }, ModelSource::HuggingFace { repository, commit, .. }) =
        (&candidate.location, &candidate.source)
    else {
        return false;
    };
    components
        .iter()
        .any(|component| removed.contains(&crate::store_fs::snapshot_entry(repository, commit, &component.path)))
}

pub(crate) fn components_for_catalog_package(
    package: &ModelPackage,
) -> Result<Vec<ModelComponent>, InventoryError> {
    let paths = package
        .files
        .iter()
        .map(|file| (file.id.clone(), file.path.clone()))
        .collect::<BTreeMap<_, _>>();
    package
        .files
        .iter()
        .map(|file| {
            let shard_index = package.relationships.iter().find_map(|relationship| {
                if let ModelFileRelationship::Shard { file_id, index, .. } = relationship
                    && file_id == &file.id
                {
                    Some(*index)
                } else {
                    None
                }
            });
            let relationship =
                package
                    .relationships
                    .iter()
                    .find_map(|relationship| match relationship {
                        ModelFileRelationship::ProjectorFor {
                            projector_file_id,
                            weights_file_id,
                        } if projector_file_id == &file.id => Some(
                            perchcore_service_contracts::ComponentRelationship::ProjectorFor {
                                projector: paths.get(projector_file_id)?.clone(),
                                model: paths.get(weights_file_id)?.clone(),
                            },
                        ),
                        ModelFileRelationship::MtpFor {
                            mtp_file_id,
                            weights_file_id,
                        } if mtp_file_id == &file.id => {
                            Some(perchcore_service_contracts::ComponentRelationship::MtpFor {
                                mtp: paths.get(mtp_file_id)?.clone(),
                                model: paths.get(weights_file_id)?.clone(),
                            })
                        }
                        ModelFileRelationship::DraftFor {
                            draft_file_id,
                            weights_file_id,
                            method,
                        } if draft_file_id == &file.id => Some(
                            perchcore_service_contracts::ComponentRelationship::DraftFor {
                                draft: paths.get(draft_file_id)?.clone(),
                                model: paths.get(weights_file_id)?.clone(),
                                method: method.clone(),
                            },
                        ),
                        _ => None,
                    });
            Ok(ModelComponent {
                path: file.path.clone(),
                role: match file.role {
                    ModelFileRole::Weights if shard_index.is_some() => ComponentRole::Shard,
                    ModelFileRole::Weights => ComponentRole::Weights,
                    ModelFileRole::Projector => ComponentRole::Projector,
                    ModelFileRole::Draft => ComponentRole::Draft,
                    ModelFileRole::Mtp => ComponentRole::Mtp,
                    ModelFileRole::Auxiliary => ComponentRole::Auxiliary,
                },
                size_bytes: file.size_bytes,
                content: ContentIdentity::Sha256 {
                    value: file.sha256.clone(),
                },
                shard_index,
                relationship,
            })
        })
        .collect()
}

pub(crate) fn catalog_components_present(
    snapshot: &Path,
    repository_root: &Path,
    components: &[ModelComponent],
) -> bool {
    let canonical_blobs = match repository_root.join("blobs").canonicalize() {
        Ok(root) => root,
        Err(_) => return false,
    };
    components.iter().all(|component| {
        let blob = repository_root
            .join("blobs")
            .join(blob_key(&component.content));
        let destination = snapshot.join(&component.path);
        if !destination
            .metadata()
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() == component.size_bytes)
        {
            return false;
        }
        let linked = blob.canonicalize().is_ok_and(|canonical_blob| {
            canonical_blob.starts_with(&canonical_blobs)
                && blob
                    .metadata()
                    .is_ok_and(|metadata| metadata.is_file() && metadata.len() == component.size_bytes)
                && same_file::is_same_file(&destination, &canonical_blob).unwrap_or(false)
        });
        // On a volume without hard links the blob's bytes were moved into the entry.
        linked || crate::snapshot_blobs::publishes(repository_root, &blob, &destination)
    })
}

// Every complete group is published, drafters included: a drafter downloaded on its own is a
// package a custom model's configuration resolves, and it survives rescans like any other.
fn append_discovered_groups(
    repository: &str,
    repository_root: &Path,
    snapshot: &Path,
    commit: &str,
    declared: &BTreeMap<PathBuf, PathBuf>,
    cache: &ModelCache,
    architectures: &RecognizedArchitectures,
    output: &mut Vec<DiscoveryCandidate>,
) -> Result<(), InventoryError> {
    let blobs = RepositoryBlobs::open(repository_root).map_err(io_error)?;
    let mut unreadable = UnreadableDirectories::new();
    let groups = discover_groups(
        snapshot,
        repository_root,
        LinkedFiles::WithinRoot,
        ProjectorScope::WithinRepository(snapshot),
        cache,
        architectures,
        declared,
        &mut unreadable,
    )?;
    for (path, detail) in unreadable {
        tracing::warn!(path = %path.display(), %detail, "managed snapshot directory could not be read");
    }
    for group in groups {
        let components = components_for_group(snapshot, &group, Some(&blobs))?;
        let Some(primary) = primary_path(snapshot, &components) else {
            continue;
        };
        let content = content_id(&components);
        let id = inventory_entry_id("perchcore-cache", snapshot, &content);
        let timestamp = modified_seconds(snapshot).unwrap_or_else(now);
        output.push(DiscoveryCandidate::Artifact(Box::new(ArtifactCandidate {
            id,
            content_id: content,
            created: timestamp,
            ready_at: timestamp,
            source: ModelSource::HuggingFace {
                repository: repository.to_owned(),
                requested_revision: commit.to_owned(),
                commit: commit.to_owned(),
                metadata: None,
            },
            location: ModelLocation::PerchCoreCache {
                total_bytes: components
                    .iter()
                    .map(|item| item.size_bytes)
                    .fold(0_u64, u64::saturating_add),
                components,
                integrity: Integrity::Unverified {
                    reason: "filesystem_discovery".to_owned(),
                },
            },
            primary,
            deletable: true,
            unsupported_format: None,
        })));
    }
    Ok(())
}

/// Snapshot entries may link anywhere inside the hub: current `huggingface_hub` keeps the bytes in
/// a blob store every repository shares. A repository or snapshot that can't be read is skipped
/// and recorded, so it never hides the rest of the cache.
pub(crate) fn scan_hf_cache(
    owner: HubCacheOwner,
    cache: &Path,
    declared: &DeclaredProjectors,
    inspections: &ModelCache,
    architectures: &RecognizedArchitectures,
    output: &mut LocationScan,
) -> Result<(), InventoryError> {
    if !cache.is_dir() {
        return Ok(());
    }
    let mut count = 0;
    for repo_entry in readable_entries(cache, &mut output.unreadable) {
        let repo_name = repo_entry.file_name().to_string_lossy().into_owned();
        let Some(repository) = parse_hf_repo_dir(&repo_name) else {
            continue;
        };
        let repo_root = repo_entry.path();
        let current_commit = std::fs::read_to_string(repo_root.join("refs/main"))
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty());
        let snapshots = repo_root.join("snapshots");
        for snapshot_entry in readable_entries(&snapshots, &mut output.unreadable) {
            count += 1;
            if count > MAX_SCAN_ENTRIES {
                return Err(InventoryError::Io(
                    "Hugging Face cache scan exceeded entry bound".to_owned(),
                ));
            }
            let commit = snapshot_entry.file_name().to_string_lossy().into_owned();
            let snapshot = snapshot_entry.path();
            let groups = discover_groups(
                &snapshot,
                cache,
                LinkedFiles::WithinRoot,
                ProjectorScope::WithinRepository(&snapshot),
                inspections,
                architectures,
                &declared.for_snapshot(&repository, &commit, &snapshot),
                &mut output.unreadable,
            )?;
            let blobs = match RepositoryBlobs::open(&repo_root) {
                Ok(blobs) => blobs,
                Err(error) => {
                    output.unreadable.insert(repo_root.clone(), error.to_string());
                    continue;
                }
            };
            for group in groups {
                let components = components_for_group(&snapshot, &group, Some(&blobs))?;
                let primary = match primary_path(&snapshot, &components) {
                    Some(path) => path,
                    None => continue,
                };
                let content = content_id(&components);
                let kind = match owner {
                    HubCacheOwner::HuggingFace => "hugging-face-cache",
                    HubCacheOwner::LlamaCpp => "llama-cpp",
                };
                let id = inventory_entry_id(kind, &snapshot, &content);
                let created = modified_seconds(&snapshot).unwrap_or_else(now);
                output.candidates.push(DiscoveryCandidate::Artifact(Box::new(ArtifactCandidate {
                    id,
                    content_id: content,
                    created,
                    ready_at: created,
                    source: ModelSource::HuggingFace {
                        repository: repository.clone(),
                        requested_revision: if current_commit.as_deref() == Some(commit.as_str()) {
                            "main".to_owned()
                        } else {
                            commit.clone()
                        },
                        commit: commit.clone(),
                        metadata: None,
                    },
                    location: ModelLocation::HuggingFaceCache {
                        owner,
                        cache_root: snapshot.clone(),
                        repository: repository.clone(),
                        commit: commit.clone(),
                        total_bytes: components
                            .iter()
                            .map(|item| item.size_bytes)
                            .fold(0_u64, u64::saturating_add),
                        components,
                        integrity: Integrity::Unverified {
                            reason: "external_cache".to_owned(),
                        },
                    },
                    primary,
                    deletable: false,
                    unsupported_format: None,
                })));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct ArtifactCandidate {
    pub(crate) id: InventoryEntryId,
    pub(crate) content_id: perchcore_service_contracts::ContentId,
    pub(crate) created: u64,
    pub(crate) ready_at: u64,
    pub(crate) source: ModelSource,
    pub(crate) location: ModelLocation,
    pub(crate) primary: PathBuf,
    pub(crate) deletable: bool,
    pub(crate) unsupported_format: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) enum DiscoveryCandidate {
    Artifact(Box<ArtifactCandidate>),
}

impl DiscoveryCandidate {
    fn primary_path(&self) -> &Path {
        match self {
            Self::Artifact(candidate) => &candidate.primary,
        }
    }
}

// Discovery resolves stable identity and location before enrichment. An unchanged artifact can
// therefore reuse its persisted terminal inspection without reopening or reprobeing the GGUF.
fn reuse_metadata(
    candidate: &ArtifactCandidate,
    observation_key: &str,
    metadata_key: &str,
    cached_models: &BTreeMap<InventoryEntryId, InventoryModel>,
    cached_evidence: &BTreeMap<InventoryEntryId, CacheEvidence>,
) -> Option<InventoryModel> {
    let reusable = cached_evidence
        .get(&candidate.id)
        .filter(|evidence| evidence.content_id == candidate.content_id.0)
        .filter(|evidence| evidence.observation_key == observation_key)
        .filter(|evidence| evidence.metadata_key == metadata_key)
        .and_then(|_| cached_models.get(&candidate.id))
        .filter(|model| {
            matches!(
                (&model.availability, &model.properties),
                (
                    ModelAvailability::Available { .. },
                    InventoryProperties::Inspected { .. }
                ) | (
                    ModelAvailability::InvalidArtifact { .. }
                        | ModelAvailability::IncompatibleArtifact { .. },
                    InventoryProperties::Unavailable { .. },
                )
            )
        });
    reusable.map(|cached| {
        let mut model = cached.clone();
        model.content_id = candidate.content_id.clone();
        model.source = candidate.source.clone();
        model.location = candidate.location.clone();
        model.operations = match &model.availability {
            ModelAvailability::Available { .. } => {
                let mut operations = vec![ModelOperation::Load, ModelOperation::Unload];
                if candidate.deletable {
                    operations.push(ModelOperation::Delete);
                }
                operations
            }
            ModelAvailability::InvalidArtifact { .. }
            | ModelAvailability::IncompatibleArtifact { .. } => candidate
                .deletable
                .then_some(ModelOperation::Delete)
                .into_iter()
                .collect(),
            _ => unreachable!("only terminal discovery records are reusable"),
        };
        model
    })
}

/// A candidate whose files are in a format the engine can't read is incompatible as found; its
/// files are never opened. One whose primary file can't be opened, such as a link to a removed
/// drive, is listed as unreadable, whatever an earlier inspection of the same content found.
fn enrich_candidate(
    candidate: &ArtifactCandidate,
    cache: &ModelCache,
) -> Result<InventoryModel, InventoryError> {
    if let Err(error) = fs::File::open(&candidate.primary) {
        return Ok(unavailable_model(
            candidate.id.clone(),
            candidate.content_id.clone(),
            candidate.created,
            candidate.ready_at,
            candidate.source.clone(),
            candidate.location.clone(),
            &candidate.primary,
            candidate.deletable,
            UNREADABLE_CODE,
            format!("{} can't be read: {error}", candidate.primary.display()),
            false,
        ));
    }
    if let Some(detail) = &candidate.unsupported_format {
        return Ok(unavailable_model(
            candidate.id.clone(),
            candidate.content_id.clone(),
            candidate.created,
            candidate.ready_at,
            candidate.source.clone(),
            candidate.location.clone(),
            &candidate.primary,
            candidate.deletable,
            UNSUPPORTED_FORMAT_CODE,
            detail.clone(),
            true,
        ));
    }
    let model = build_model(
        candidate.id.clone(),
        candidate.content_id.clone(),
        candidate.created,
        candidate.ready_at,
        candidate.source.clone(),
        candidate.location.clone(),
        &candidate.primary,
        candidate.deletable,
        cache,
    )?;
    Ok(model)
}

// This construction boundary intentionally lists every independently acquired inventory field;
// grouping them would introduce an otherwise meaningless intermediate domain type.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_model(
    id: InventoryEntryId,
    content_id: perchcore_service_contracts::ContentId,
    created: u64,
    ready_at: u64,
    source: ModelSource,
    location: ModelLocation,
    primary: &Path,
    deletable: bool,
    cache: &ModelCache,
) -> Result<InventoryModel, InventoryError> {
    let primary_name = primary
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("local model");
    let metadata_evidence = model_metadata_evidence(&content_id, primary_name)?;
    let cached_metadata = cache
        .read_index::<CachedModelMetadata>(ModelIndexKind::InventoryMetadata, &metadata_evidence);
    let ephemeral = matches!(
        &location,
        ModelLocation::Directory { source_id, .. } if source_id == "remote_preview"
    );
    let inspect_file = |path: &Path| -> Result<gguf::GgufInspection, gguf::GgufError> {
        if ephemeral {
            gguf::read_local(path)?.gguf.complete()
        } else {
            let metadata = path.metadata().map_err(gguf::GgufError::from)?;
            local_gguf_of(cache, path, &metadata, |_| {})?.complete()
        }
    };
    let inspected = match cached_metadata {
        Some(inspection) => inspection,
        None => match inspect_file(primary) {
            Ok(inspection) => {
                let sibling_shards = sibling_weight_shard_paths(&location, primary);
                let (quantization, quantization_name) = if sibling_shards.is_empty() {
                    (
                        inspection.quantization.clone(),
                        inspection.quantization_name.clone(),
                    )
                } else {
                    let mut all_shards = Vec::with_capacity(1 + sibling_shards.len());
                    all_shards.push(inspection.clone());
                    for shard_path in sibling_shards {
                        if let Ok(shard) = inspect_file(&shard_path) {
                            all_shards.push(shard);
                        }
                    }
                    gguf::quantization_for_shards(&all_shards)
                };
                let evidence = fingerprint(&inspection.fingerprint_material);
                let name = inspection.name.clone().unwrap_or_else(|| {
                    primary
                        .file_stem()
                        .and_then(|value| value.to_str())
                        .unwrap_or("local model")
                        .to_owned()
                });
                let inspected = CachedModelMetadata {
                    name,
                    properties: InventoryProperties::Inspected {
                        architecture: inspection.architecture,
                        quantization,
                        quantization_name,
                        parameter_count: inspection.parameter_count,
                        active_parameter_count: inspection.active_parameter_count,
                        training_context_length: inspection.training_context_length,
                        nextn_predict_layers: inspection.nextn_predict_layers,
                        tokenizer: inspection.tokenizer,
                        base_models: inspection
                            .base_models
                            .into_iter()
                            .filter_map(|base| base.name.or(base.repo_url))
                            .collect(),
                        evidence_fingerprint: evidence,
                    },
                    supported_parameters: Vec::new(),
                };
                cache.write_index(
                    ModelIndexKind::InventoryMetadata,
                    &metadata_evidence,
                    &inspected,
                );
                inspected
            }
            Err(error) => {
                let incompatible = matches!(error, gguf::GgufError::UnsupportedVersion(_));
                return Ok(unavailable_model(
                    id,
                    content_id,
                    created,
                    ready_at,
                    source,
                    location,
                    primary,
                    deletable,
                    if incompatible {
                        "unsupported_gguf_version"
                    } else {
                        "invalid_gguf"
                    },
                    error.to_string(),
                    incompatible,
                ));
            }
        },
    };
    let mut operations = vec![ModelOperation::Load, ModelOperation::Unload];
    if deletable {
        operations.push(ModelOperation::Delete);
    }
    Ok(InventoryModel {
        id,
        content_id,
        created,
        name: inspected.name,
        supported_parameters: inspected.supported_parameters,
        availability: ModelAvailability::Available { ready_at },
        source,
        location,
        properties: inspected.properties,
        operations,
        updated_at: ready_at,
    })
}

fn model_metadata_evidence(
    content_id: &perchcore_service_contracts::ContentId,
    primary_name: &str,
) -> Result<String, InventoryError> {
    serde_json::to_string(&(gguf::RULES, &content_id.0, primary_name))
        .map_err(|error| InventoryError::Internal(error.to_string()))
}

/// Non-primary weight shard paths belonging to `location`, sorted by `shard_index`, so split GGUF
/// quantization weighs decoder body tensors across all shards rather than shard 1 alone.
fn sibling_weight_shard_paths(location: &ModelLocation, primary: &Path) -> Vec<PathBuf> {
    let base: PathBuf = match location {
        ModelLocation::File { .. } => return Vec::new(),
        ModelLocation::Directory { root, .. }
        | ModelLocation::External { root, .. }
        | ModelLocation::HuggingFaceCache {
            cache_root: root, ..
        } => root.clone(),
        ModelLocation::PerchCoreCache { components, .. } => {
            let Some(primary_component) = primary_weight_component(components) else {
                return Vec::new();
            };
            let Some(stripped) = strip_path_suffix(primary, &primary_component.path) else {
                return Vec::new();
            };
            stripped
        }
    };
    let mut shards = location
        .components()
        .iter()
        .filter(|component| {
            matches!(
                component.role,
                ComponentRole::Weights | ComponentRole::Shard
            )
        })
        .map(|component| (component.shard_index.unwrap_or(0), base.join(&component.path)))
        .filter(|(_, path)| path != primary)
        .collect::<Vec<_>>();
    shards.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
    shards.into_iter().map(|(_, path)| path).collect()
}

fn strip_path_suffix(path: &Path, suffix: &Path) -> Option<PathBuf> {
    let suffix_count = suffix.components().count();
    let mut current = path;
    for expected in suffix.components().rev() {
        let actual = current.components().next_back()?;
        if actual != expected {
            return None;
        }
        current = current.parent()?;
    }
    (suffix_count > 0).then(|| current.to_path_buf())
}

fn model_metadata_evidence_for_model(model: &InventoryModel) -> Result<String, InventoryError> {
    let primary_name = primary_weight_component(model.location.components())
        .and_then(|component| Path::new(&component.path).file_name())
        .and_then(|value| value.to_str())
        .unwrap_or("local model");
    model_metadata_evidence(&model.content_id, primary_name)
}

#[allow(clippy::too_many_arguments)]
fn unavailable_model(
    id: InventoryEntryId,
    content_id: perchcore_service_contracts::ContentId,
    created: u64,
    detected_at: u64,
    source: ModelSource,
    location: ModelLocation,
    primary: &Path,
    deletable: bool,
    code: &str,
    message: String,
    incompatible: bool,
) -> InventoryModel {
    let availability = if incompatible {
        ModelAvailability::IncompatibleArtifact {
            detected_at,
            code: code.to_owned(),
            message: message.clone(),
        }
    } else {
        ModelAvailability::InvalidArtifact {
            detected_at,
            code: code.to_owned(),
            message: message.clone(),
        }
    };
    InventoryModel {
        id,
        content_id,
        created,
        name: primary
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("local model")
            .to_owned(),
        supported_parameters: Vec::new(),
        availability,
        source,
        location,
        properties: InventoryProperties::Unavailable { reason: message },
        operations: deletable
            .then_some(ModelOperation::Delete)
            .into_iter()
            .collect(),
        updated_at: detected_at,
    }
}

#[derive(Debug)]
pub(crate) struct ModelGroup {
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) projector: Option<PathBuf>,
}

/// Projectors that catalog models and user-added models pair with their targets, by absolute path.
/// Explicit declarations win over directory-level guessing, and repository lookup is ASCII
/// case-insensitive to match Hugging Face repository identifiers.
pub(crate) struct DeclaredProjectors {
    /// `(repository.to_ascii_lowercase(), commit)` -> `target_posix_path -> projector_posix_path`.
    by_snapshot: BTreeMap<(String, String), BTreeMap<String, String>>,
}

impl DeclaredProjectors {
    pub(crate) fn new(
        configuration: &LocalModelsConfiguration,
        catalog_models: &[RecommendableModel],
    ) -> Self {
        let mut by_snapshot = BTreeMap::<(String, String), BTreeMap<String, String>>::new();
        for definition in catalog_models {
            let target = catalog_target(definition);
            let ModelPackageSource::HuggingFace {
                repository,
                revision,
            } = &target.source
            else {
                continue;
            };
            let Some(primary) = target.primary_weights() else {
                continue;
            };
            let Some(projector) = target
                .files
                .iter()
                .find(|file| file.role == ModelFileRole::Projector)
            else {
                continue;
            };
            by_snapshot
                .entry((repository.to_ascii_lowercase(), revision.clone()))
                .or_default()
                .insert(
                    crate::identity::normalize_relative_posix(&primary.path),
                    crate::identity::normalize_relative_posix(&projector.path),
                );
        }
        // User-added models override catalog defaults for the same `(repository, commit, target)`.
        for model in &configuration.added {
            if let Some(projector) = &model.projector {
                by_snapshot
                    .entry((
                        model.repository.as_str().to_ascii_lowercase(),
                        model.revision.clone(),
                    ))
                    .or_default()
                    .insert(
                        model.path.as_str().to_owned(),
                        crate::identity::normalize_relative_posix(Path::new(projector)),
                    );
            }
        }
        Self { by_snapshot }
    }

    /// Declared `(target -> projector)` pairings for `repository` that agree across all declared
    /// commits of that repository, used when no commit-exact declaration exists (such as LM Studio
    /// layouts or another commit of the same repository).
    fn repository_pairings(&self, repository: &str) -> BTreeMap<String, String> {
        let repo_lower = repository.to_ascii_lowercase();
        let mut agreed = BTreeMap::<String, Option<String>>::new();
        for ((repo, _), entries) in self
            .by_snapshot
            .range((repo_lower.clone(), String::new())..)
        {
            if repo != &repo_lower {
                break;
            }
            for (target, projector) in entries {
                agreed
                    .entry(target.clone())
                    .and_modify(|existing| {
                        if existing.as_deref() != Some(projector.as_str()) {
                            *existing = None;
                        }
                    })
                    .or_insert_with(|| Some(projector.clone()));
            }
        }
        agreed
            .into_iter()
            .filter_map(|(target, projector)| Some((target, projector?)))
            .collect()
    }

    pub(crate) fn for_repository(
        &self,
        repository: &str,
        repository_root: &Path,
    ) -> BTreeMap<PathBuf, PathBuf> {
        self.repository_pairings(repository)
            .into_iter()
            .map(|(target, projector)| (repository_root.join(target), repository_root.join(projector)))
            .collect()
    }

    pub(crate) fn for_snapshot(
        &self,
        repository: &str,
        commit: &str,
        snapshot: &Path,
    ) -> BTreeMap<PathBuf, PathBuf> {
        let mut resolved = self.for_repository(repository, snapshot);
        if let Some(exact) = self
            .by_snapshot
            .get(&(repository.to_ascii_lowercase(), commit.to_owned()))
        {
            for (target, projector) in exact {
                resolved.insert(snapshot.join(target), snapshot.join(projector));
            }
        }
        resolved
    }

    /// Declared pairings for every `<publisher>/<repository>` directory present under an LM Studio
    /// models root.
    pub(crate) fn for_lm_studio(&self, root: &Path) -> BTreeMap<PathBuf, PathBuf> {
        if self.by_snapshot.is_empty() {
            return BTreeMap::new();
        }
        let mut resolved = BTreeMap::new();
        let Ok(publishers) = fs::read_dir(root) else {
            return resolved;
        };
        for publisher_entry in publishers.flatten() {
            if !publisher_entry
                .file_type()
                .is_ok_and(|file_type| file_type.is_dir())
            {
                continue;
            }
            let publisher = publisher_entry.file_name();
            let Some(publisher_str) = publisher.to_str() else {
                continue;
            };
            if publisher_str.starts_with('.') {
                continue;
            }
            let Ok(repos) = fs::read_dir(publisher_entry.path()) else {
                continue;
            };
            for repo_entry in repos.flatten() {
                if !repo_entry
                    .file_type()
                    .is_ok_and(|file_type| file_type.is_dir())
                {
                    continue;
                }
                let repo = repo_entry.file_name();
                let Some(repo_str) = repo.to_str() else {
                    continue;
                };
                if repo_str.starts_with('.') {
                    continue;
                }
                let repository = format!("{publisher_str}/{repo_str}");
                resolved.extend(self.for_repository(&repository, &repo_entry.path()));
            }
        }
        resolved
    }
}

/// Header inspection of a complete file found while scanning (see [`local_gguf_cached`]).
pub(crate) fn inspect_cached(cache: &ModelCache, path: &Path) -> Option<gguf::GgufInspection> {
    local_gguf_cached(cache, path, |_| {})
        .ok()
        .filter(|gguf| gguf.truncated.is_none())
        .map(|gguf| gguf.inspection)
}

/// What one read of a local GGUF establishes, cached by its path, size and modification time, so
/// an unchanged file is never read again (the inventory's scan, its models and the assessment's
/// candidates all take it from here). `read` receives the read of a file that had to be read: its
/// header bytes and their directory.
pub(crate) fn local_gguf_cached(
    cache: &ModelCache,
    path: &Path,
    read: impl FnOnce(&gguf::LocalGgufRead),
) -> Result<gguf::LocalGguf, InventoryError> {
    let metadata = path.metadata().map_err(io_error)?;
    local_gguf_of(cache, path, &metadata, read)
        .map_err(|error| InventoryError::Integrity(format!("{}: {error}", path.display())))
}

/// [`local_gguf_cached`] for a file with this `metadata`.
fn local_gguf_of(
    cache: &ModelCache,
    path: &Path,
    metadata: &fs::Metadata,
    read: impl FnOnce(&gguf::LocalGgufRead),
) -> Result<gguf::LocalGguf, gguf::GgufError> {
    let evidence = format!(
        "gguf-file-v9\0{}\0{}",
        gguf::RULES,
        file_identity(path, metadata)
    );
    if let Some(gguf) = cache.read_index(ModelIndexKind::GgufInspection, &evidence) {
        return Ok(gguf);
    }
    let local = gguf::read_local(path)?;
    read(&local);
    cache.write_index(ModelIndexKind::GgufInspection, &evidence, &local.gguf);
    Ok(local.gguf)
}

impl ManagedModelStore {
    /// A local GGUF's identity and header facts, read at most once while the file is unchanged.
    /// A file that is read has its header kept in the content-addressed header cache, so its
    /// header is read from there afterwards.
    pub fn local_gguf(&self, path: &Path) -> Result<gguf::LocalGguf, InventoryError> {
        local_gguf_cached(&self.cache, path, |read| {
            self.write_header(&read.header);
        })
    }

    /// A local GGUF's facts with its header bytes: from the header cache when it holds them, else
    /// from one read of the file.
    pub fn local_gguf_header(
        &self,
        path: &Path,
    ) -> Result<(gguf::LocalGguf, Vec<u8>), InventoryError> {
        let mut read = None;
        let gguf = local_gguf_cached(&self.cache, path, |local| {
            self.write_header(&local.header);
            read = Some(local.header.to_vec());
        })?;
        if let Some(header) = read.or_else(|| self.cache.read_header(&gguf.inspection.header_digest))
        {
            return Ok((gguf, header));
        }
        let gguf::LocalGgufRead {
            gguf,
            header,
            directory,
        } = gguf::read_local(path)
            .map_err(|error| InventoryError::Integrity(format!("{}: {error}", path.display())))?;
        self.write_header(&header);
        // The directory's arrays share the header's bytes; without them the bytes are the
        // header's alone.
        drop(directory);
        Ok((gguf, Arc::unwrap_or_clone(header)))
    }

    /// The GGUF header with this digest, when the header cache holds it.
    #[must_use]
    pub fn cached_header(&self, digest: &str) -> Option<Vec<u8>> {
        self.cache.read_header(digest)
    }

    /// Discards the GGUF header with this digest from the header cache: a payload of its skeleton
    /// failed to read ([`perchcore_artifacts::gguf::Array::lost_payload`]).
    pub fn discard_cached_header(&self, digest: &str) {
        self.cache.discard_header(digest);
    }

    /// The directory of the GGUF header with this digest, as reading the header gives it, when
    /// the header cache holds it: read from the header's skeleton, each large array's payload
    /// read from the cache only when a reader needs its elements.
    #[must_use]
    pub fn cached_header_directory(
        &self,
        digest: &str,
    ) -> Option<Result<perchcore_artifacts::gguf::Directory, perchcore_artifacts::Error>> {
        self.cache
            .read_header_skeleton(digest)
            .map(perchcore_artifacts::gguf::read_skeleton)
    }
}

/// Where a symlinked GGUF found under a root may lead. A cache keeps its files inside itself; a
/// user's folder is often links to model files kept elsewhere, which are read in place through the
/// link like any found file. A symlinked directory is never descended either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinkedFiles {
    WithinRoot,
    Anywhere,
}

/// How far from a model's directory a single unambiguous projector may sit when no declaration
/// names one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectorScope<'a> {
    /// Only in the model's immediate directory (arbitrary user folders and flat caches, so a loose
    /// top-level projector never attaches to an unrelated model in a subfolder).
    SameDirectory,
    /// Anywhere inside a single repository root (a Hugging Face or llama.cpp hub snapshot),
    /// preferring the closest ancestor directory up to the repository root before falling back to
    /// a sole projector elsewhere in that repository.
    WithinRepository(&'a Path),
    /// Per `<publisher>/<repository>` directory under an LM Studio models root; files shallower
    /// than `<publisher>/<repository>/<file>` stay scoped to their own directory.
    LmStudioRoot(&'a Path),
}

/// Every complete GGUF group under `root`. Projectors are recognized from their headers and pair
/// with a model by declaration, else as the unique projector within `projector_scope`. Drafters and
/// unreadable files form their own groups; what they are is decided from their headers later,
/// never from their names. A directory that can't be read is recorded in `unreadable` and the
/// rest of `root` is still discovered.
#[allow(clippy::too_many_arguments)]
pub(crate) fn discover_groups(
    root: &Path,
    containment_root: &Path,
    linked_files: LinkedFiles,
    projector_scope: ProjectorScope<'_>,
    cache: &ModelCache,
    architectures: &RecognizedArchitectures,
    declared: &BTreeMap<PathBuf, PathBuf>,
    unreadable: &mut UnreadableDirectories,
) -> Result<Vec<ModelGroup>, InventoryError> {
    let mut files = Vec::new();
    collect_gguf(
        root,
        &stable_path(containment_root),
        linked_files,
        0,
        &mut files,
        unreadable,
    );
    let candidate_files = files
        .into_iter()
        .map(|path| crate::candidate_files::CandidateGguf {
            path,
            size_bytes: 0,
        })
        .collect::<Vec<_>>();
    let partitioned = crate::candidate_files::partition_ggufs(&candidate_files);
    let mut split_headers = BTreeMap::new();
    for file in &partitioned.unstemmed {
        let split = crate::candidate_files::local_directory(&file.path)
            .ok()
            .and_then(|directory| crate::candidate_files::SplitMetadata::of(&directory));
        split_headers.insert(file.path.clone(), split);
    }
    for incomplete in &partitioned.incomplete_splits {
        if let Some(probe) = incomplete.probe_shard() {
            let split = crate::candidate_files::local_directory(&probe.path)
                .ok()
                .and_then(|directory| crate::candidate_files::SplitMetadata::of(&directory));
            split_headers.insert(probe.path.clone(), split);
        }
    }
    let resolved_groups = crate::candidate_files::resolve_split_groups(partitioned, &split_headers);
    let mut projectors = Vec::new();
    let mut candidates = Vec::new();
    for group in resolved_groups {
        let primary = &group.primary().path;
        let role = inspect_cached(cache, primary).map(|inspection| inspection.role(architectures));
        if group.files.len() == 1 && role == Some(gguf::GgufRole::Projector) {
            projectors.push(primary.clone());
        } else if role != Some(gguf::GgufRole::Projector) {
            candidates.push((group, role));
        }
    }
    let pairing = |path: &Path, role: Option<&gguf::GgufRole>| match role {
        Some(gguf::GgufRole::Model { .. }) => declared
            .get(path)
            .filter(|projector| projectors.contains(projector))
            .cloned()
            .or_else(|| unique_projector_for(path, &projectors, projector_scope)),
        _ => None,
    };
    let output = candidates
        .into_iter()
        .map(|(group, role)| {
            let first = group.primary().path.clone();
            ModelGroup {
                projector: pairing(&first, role.as_ref()),
                paths: group.files.into_iter().map(|file| file.path).collect(),
            }
        })
        .collect::<Vec<_>>();
    Ok(output)
}

pub(crate) fn components_for_group(
    root: &Path,
    group: &ModelGroup,
    blobs: Option<&RepositoryBlobs>,
) -> Result<Vec<ModelComponent>, InventoryError> {
    let mut components = Vec::new();
    for (offset, path) in group.paths.iter().enumerate() {
        let relative = PathBuf::from(crate::identity::normalize_relative_posix(
            path.strip_prefix(root).map_err(|_| {
                InventoryError::Io("discovered model escaped its configured root".to_owned())
            })?,
        ));
        let metadata = path.metadata().map_err(io_error)?;
        components.push(ModelComponent {
            path: relative,
            role: if group.paths.len() == 1 {
                ComponentRole::Weights
            } else {
                ComponentRole::Shard
            },
            size_bytes: metadata.len(),
            content: content_identity_for_file(path, &metadata, blobs),
            shard_index: (group.paths.len() > 1).then_some(offset as u32 + 1),
            relationship: None,
        });
    }
    if let Some(projector) = group.projector.as_ref() {
        let relative = PathBuf::from(crate::identity::normalize_relative_posix(
            projector.strip_prefix(root).map_err(|_| {
                InventoryError::Io("discovered projector escaped its configured root".to_owned())
            })?,
        ));
        let metadata = projector.metadata().map_err(io_error)?;
        components.push(ModelComponent {
            path: relative.clone(),
            role: ComponentRole::Projector,
            size_bytes: metadata.len(),
            content: content_identity_for_file(projector, &metadata, blobs),
            shard_index: None,
            relationship: components.first().map(|model| {
                perchcore_service_contracts::ComponentRelationship::ProjectorFor {
                    projector: relative,
                    model: model.path.clone(),
                }
            }),
        });
    }
    Ok(components)
}

fn collect_gguf(
    directory: &Path,
    containment_root: &Path,
    linked_files: LinkedFiles,
    depth: usize,
    output: &mut Vec<PathBuf>,
    unreadable: &mut UnreadableDirectories,
) {
    let mut visited = 0_usize;
    collect_gguf_bounded(
        directory,
        containment_root,
        linked_files,
        depth,
        MAX_SCAN_VISITED_ENTRIES,
        &mut visited,
        output,
        unreadable,
    );
}

#[allow(clippy::too_many_arguments)]
fn collect_gguf_bounded(
    directory: &Path,
    containment_root: &Path,
    linked_files: LinkedFiles,
    depth: usize,
    max_visited: usize,
    visited: &mut usize,
    output: &mut Vec<PathBuf>,
    unreadable: &mut UnreadableDirectories,
) {
    if depth > MAX_SCAN_DEPTH || output.len() >= MAX_SCAN_ENTRIES || *visited >= max_visited {
        return;
    }
    for entry in readable_entries(directory, unreadable) {
        if *visited >= max_visited || output.len() >= MAX_SCAN_ENTRIES {
            break;
        }
        *visited += 1;
        let path = entry.path();
        if crate::local_roots::is_ignored_dir_name(&entry.file_name())
            || crate::local_roots::is_partial_download(&path)
        {
            continue;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            let canonical = match path.canonicalize() {
                Ok(canonical)
                    if linked_files == LinkedFiles::Anywhere
                        || canonical.starts_with(containment_root) =>
                {
                    canonical
                }
                _ => continue,
            };
            if canonical.is_file()
                && path
                    .extension()
                    .and_then(|value| value.to_str())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
            {
                output.push(path);
            }
        } else if file_type.is_dir() {
            collect_gguf_bounded(
                &path,
                containment_root,
                linked_files,
                depth + 1,
                max_visited,
                visited,
                output,
                unreadable,
            );
        } else if file_type.is_file()
            && path
                .extension()
                .and_then(|value| value.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
        {
            output.push(path);
        }
        if output.len() >= MAX_SCAN_ENTRIES || *visited >= max_visited {
            break;
        }
    }
}

fn lm_studio_repository_root(root: &Path, path: &Path) -> Option<PathBuf> {
    let mut components = path.strip_prefix(root).ok()?.components();
    let (
        Some(std::path::Component::Normal(publisher)),
        Some(std::path::Component::Normal(repository)),
        Some(std::path::Component::Normal(_)),
    ) = (components.next(), components.next(), components.next())
    else {
        return None;
    };
    Some(root.join(publisher).join(repository))
}

fn unique_projector_for(
    model: &Path,
    projectors: &[PathBuf],
    scope: ProjectorScope<'_>,
) -> Option<PathBuf> {
    let parent = model.parent()?;
    let repo_root = match scope {
        ProjectorScope::SameDirectory => None,
        ProjectorScope::WithinRepository(root) => {
            parent.starts_with(root).then(|| root.to_path_buf())
        }
        ProjectorScope::LmStudioRoot(root) => lm_studio_repository_root(root, model),
    };
    let stop = repo_root.as_deref().unwrap_or(parent);
    let mut current = Some(parent);
    while let Some(dir) = current.filter(|dir| dir.starts_with(stop)) {
        let matches = projectors
            .iter()
            .filter(|path| path.parent() == Some(dir))
            .collect::<Vec<_>>();
        if !matches.is_empty() {
            return (matches.len() == 1).then(|| matches[0].clone());
        }
        current = dir.parent();
    }
    let repo_root = repo_root?;
    let in_repo = projectors
        .iter()
        .filter(|path| path.starts_with(&repo_root))
        .collect::<Vec<_>>();
    (in_repo.len() == 1).then(|| in_repo[0].clone())
}

fn primary_weight_component(components: &[ModelComponent]) -> Option<&ModelComponent> {
    components
        .iter()
        .filter(|component| {
            matches!(
                component.role,
                ComponentRole::Weights | ComponentRole::Shard
            )
        })
        .min_by_key(|component| component.shard_index.unwrap_or(0))
}

pub(crate) fn primary_path(root: &Path, components: &[ModelComponent]) -> Option<PathBuf> {
    primary_weight_component(components).map(|component| root.join(&component.path))
}

pub(crate) fn read_dir_sorted(path: &Path) -> Result<Vec<fs::DirEntry>, InventoryError> {
    if !path.is_dir() {
        return Ok(Vec::new());
    }
    list_sorted(path).map_err(io_error)
}

/// The entries of a directory inside a location, sorted. One that can't be read is recorded in
/// `unreadable` and walked as empty, so it never hides the rest of its location; one that vanished
/// during the scan is just empty.
pub(crate) fn readable_entries(
    directory: &Path,
    unreadable: &mut UnreadableDirectories,
) -> Vec<fs::DirEntry> {
    let listed = fs::metadata(directory).and_then(|metadata| {
        if metadata.is_dir() {
            list_sorted(directory)
        } else {
            Ok(Vec::new())
        }
    });
    listed.unwrap_or_else(|error| {
        if !matches!(
            error.kind(),
            std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
        ) {
            unreadable.insert(directory.to_path_buf(), error.to_string());
        }
        Vec::new()
    })
}

fn list_sorted(path: &Path) -> std::io::Result<Vec<fs::DirEntry>> {
    let mut entries = fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(fs::DirEntry::file_name);
    Ok(entries)
}

fn parse_hf_repo_dir(value: &str) -> Option<String> {
    let rest = value.strip_prefix("models--")?;
    let (owner, name) = rest.split_once("--")?;
    (!owner.is_empty() && !name.is_empty()).then(|| format!("{owner}/{name}"))
}

pub(crate) fn hf_repo_dir(repository: &str) -> String {
    format!("models--{}", repository.replace('/', "--"))
}

pub(crate) fn modified_seconds(path: &Path) -> Option<u64> {
    path.metadata()
        .ok()?
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|duration| duration.as_secs())
}

fn artifact_observation_key(
    inventory_root: &Path,
    source: &ModelSource,
    location: &ModelLocation,
) -> Result<String, InventoryError> {
    let base = match (location, source) {
        (
            ModelLocation::PerchCoreCache { .. },
            ModelSource::HuggingFace {
                repository, commit, ..
            },
        ) => inventory_root
            .join("hub")
            .join(hf_repo_dir(repository))
            .join("snapshots")
            .join(commit),
        (ModelLocation::HuggingFaceCache { cache_root, .. }, _) => cache_root.clone(),
        (ModelLocation::Directory { root, .. } | ModelLocation::External { root, .. }, _) => {
            root.clone()
        }
        (ModelLocation::File { path, .. }, _) => path
            .parent()
            .ok_or_else(|| InventoryError::Internal("ad-hoc model has no parent".to_owned()))?
            .to_path_buf(),
        _ => {
            return Err(InventoryError::Internal(
                "model source and location are inconsistent".to_owned(),
            ));
        }
    };
    let mut paths = location
        .components()
        .iter()
        .map(|component| match location {
            ModelLocation::File { path, .. } => path.clone(),
            _ => base.join(&component.path),
        })
        .collect::<Vec<_>>();
    paths.sort();
    let mut digest = Sha256::new();
    digest.update(b"perchcore-filesystem-observation-v1\0");
    for path in paths {
        let identity = match path.metadata() {
            Ok(metadata) if metadata.is_file() => file_identity(&path, &metadata),
            Ok(_) => {
                return Err(InventoryError::Io(format!(
                    "model component is not a regular file: {}",
                    path.display()
                )));
            }
            Err(error) => broken_link_identity(&path).ok_or_else(|| io_error(error))?,
        };
        digest.update(path.to_string_lossy().as_bytes());
        digest.update(b"\0");
        digest.update(identity.as_bytes());
        digest.update(b"\0");
    }
    Ok(format!("sha256:{:x}", digest.finalize()))
}

fn model_observation_key(
    inventory_root: &Path,
    model: &InventoryModel,
) -> Result<String, InventoryError> {
    artifact_observation_key(inventory_root, &model.source, &model.location)
}

/// A component that is a link whose target can't be read is still on disk, as the link, and is
/// observed by where it points; its model is listed as unreadable.
fn broken_link_identity(path: &Path) -> Option<String> {
    let target = fs::read_link(path).ok()?;
    let mut digest = Sha256::new();
    digest.update(b"broken-link\0");
    digest.update(target.to_string_lossy().as_bytes());
    Some(format!("{:x}", digest.finalize()))
}

fn file_identity(path: &Path, metadata: &fs::Metadata) -> String {
    let mut digest = Sha256::new();
    digest.update(stable_path(path).to_string_lossy().as_bytes());
    digest.update(metadata.len().to_le_bytes());
    if let Ok(modified) = metadata.modified()
        && let Ok(duration) = modified.duration_since(UNIX_EPOCH)
    {
        digest.update(duration.as_nanos().to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn content_identity_for_file(
    path: &Path,
    metadata: &fs::Metadata,
    blobs: Option<&RepositoryBlobs>,
) -> ContentIdentity {
    let blob = blobs.and_then(|blobs| blobs.resolve(path).ok().flatten());
    let in_blob_store = blob.is_some();
    let name = blob.as_ref().and_then(|blob| blob.name().to_str());
    if in_blob_store
        && let Some(value) = name.and_then(|value| value.strip_prefix("lfs-sha256-"))
        && value.len() == 64
        && value.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return ContentIdentity::Sha256 {
            value: value.to_ascii_lowercase(),
        };
    }
    if in_blob_store
        && let Some(value) = name
        && value.len() == 64
        && value.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return ContentIdentity::Sha256 {
            value: value.to_ascii_lowercase(),
        };
    }
    if in_blob_store
        && let Some(value) = name
        && value.len() == 40
        && value.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return ContentIdentity::GitOid {
            value: value.to_ascii_lowercase(),
        };
    }
    ContentIdentity::FileIdentity {
        value: file_identity(path, metadata),
    }
}

pub(crate) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub(crate) fn io_error(error: impl std::fmt::Display) -> InventoryError {
    InventoryError::Io(error.to_string())
}
