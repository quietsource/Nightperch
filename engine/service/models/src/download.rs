use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use std::time::Instant;

use futures_util::future::BoxFuture;
use futures_util::{StreamExt, stream};
use getrandom::fill;
use hf_hub::HFError;
use perchcore_service_contracts::models::ModelPackage;
use perchcore_service_contracts::{
    ContentIdentity, DownloadEventStream, DownloadFailure, DownloadFileProgress, DownloadStage,
    HuggingFaceAccess,
    Integrity, InventoryError, InventoryModel, InventoryProperties, ModelAvailability,
    ModelComponent, ModelDownloadEvent, ModelLocation, ModelSource,
};
use seismic_io::Privacy;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sha2_state::digest::common::hazmat::{SerializableState, SerializedState};
use sha2_state::{Digest as StateDigest, Sha256 as StatefulSha256};
use tokio::io::{AsyncSeekExt, AsyncWriteExt};
use tokio::sync::watch;

use crate::hugging_face::{
    HubAccessRefusal, HubCredential, PROXY_AUTH_REQUIRED_MESSAGE, classify_hub_access_refusal,
    classify_hub_response_refusal, error_chain, hub_forbidden_message, is_proxy_auth_error,
    is_proxy_auth_reqwest_error, require_requested_revision, revision_metadata_url,
};
use crate::identity::{content_id, inventory_entry_id};
use crate::inventory::{DownloadSpace, ManagedModelStore, build_model, hf_repo_dir, now};
use crate::store_fs::{ensure_owned_directory as ensure_store_directory, lock_repository};
use crate::validation::ValidatedDownloadPackage;

const MAX_ATTEMPTS: usize = 5;
const INTEGRITY_CHECKPOINT_INTERVAL: u64 = 256 * 1024 * 1024;
const MAX_INTEGRITY_RECORD_BYTES: u64 = 4 * 1024;
/// Buffer size for coalescing streamed HTTP chunks before writing to the partial file:
/// matches XNU's 1 MiB `MAX_UPL_SIZE` cluster size so `F_NOCACHE` writes land cleanly
/// without per-chunk partial-cluster overhead.
const DOWNLOAD_WRITE_BUFFER_BYTES: usize = 1024 * 1024;
/// Longest a source request may go without delivering bytes before the attempt is abandoned as a
/// retryable network interruption.
const SOURCE_STALL_TIMEOUT: Duration = Duration::from_secs(30);

/// The store's writes to its volume, their one owner: the space the
/// volume's reserve leaves them ([`DownloadSpace`]), every byte the store's
/// downloads wrote there (beside which that space judges what other
/// programs write), and what every live download has left to write.
pub(crate) struct VolumeWrites {
    space: Arc<dyn DownloadSpace>,
    ledger: std::sync::Mutex<WriteLedger>,
}

#[derive(Default)]
struct WriteLedger {
    written: u64,
    /// The bytes every live download has left to write.
    committed: u64,
}

impl VolumeWrites {
    pub(crate) fn new(space: Arc<dyn DownloadSpace>) -> Self {
        Self {
            space,
            ledger: std::sync::Mutex::new(WriteLedger::default()),
        }
    }

    fn ledger(&self) -> std::sync::MutexGuard<'_, WriteLedger> {
        self.ledger
            .lock()
            .expect("a volume's write ledger is never left mid-update")
    }

    /// The bytes the volume lets the store's downloads still write.
    fn space(&self, ledger: &WriteLedger) -> Result<u64, DownloadError> {
        self.space
            .available_bytes(ledger.written)
            .map_err(|error| DownloadError {
                kind: DownloadErrorKind::FileSystem,
                message: error.to_string(),
                retryable: true,
                resumable: true,
            })
    }

    /// A batch of downloads whose individual byte needs are `sizes`, admitted
    /// atomically under one ledger lock: checks `sum(sizes) <= available`, then
    /// commits each package's own size to its own [`DownloadWrites`] handle so
    /// companions never double-count each other.
    fn admit_batch(
        self: &Arc<Self>,
        sizes: &[u64],
    ) -> Result<(u64, Result<Vec<DownloadWrites>, DownloadError>), DownloadError> {
        let mut ledger = self.ledger();
        let available_bytes = self.space(&ledger)?.saturating_sub(ledger.committed);
        let total_required = sizes.iter().copied().fold(0_u64, u64::saturating_add);
        if total_required > available_bytes {
            return Ok((
                available_bytes,
                Err(insufficient_space(total_required, available_bytes)),
            ));
        }
        ledger.committed = ledger.committed.saturating_add(total_required);
        let handles = sizes
            .iter()
            .copied()
            .map(|size| DownloadWrites {
                volume: Arc::clone(self),
                remaining: AtomicU64::new(size),
            })
            .collect();
        Ok((available_bytes, Ok(handles)))
    }
}

fn insufficient_space(required_bytes: u64, available_bytes: u64) -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::InsufficientDiskSpace {
            required_bytes,
            available_bytes,
        },
        message: "insufficient disk space".to_owned(),
        retryable: false,
        resumable: true,
    }
}

/// One admitted download's writes to the store's volume
/// ([`VolumeWrites::admit`]). Before each write, the space the volume leaves
/// must still hold what every live download has left to write; a download
/// refused writes nothing more, its partial files kept to resume.
struct DownloadWrites {
    volume: Arc<VolumeWrites>,
    /// Changed only under the volume's ledger.
    remaining: AtomicU64,
}

impl DownloadWrites {

    /// Refused where the volume no longer holds what every live download
    /// has left to write.
    fn admit(&self) -> Result<(), DownloadError> {
        let ledger = self.volume.ledger();
        let space = self.volume.space(&ledger)?;
        if ledger.committed > space {
            let remaining = self.remaining.load(Ordering::Acquire);
            let others = ledger.committed - remaining;
            return Err(insufficient_space(remaining, space.saturating_sub(others)));
        }
        Ok(())
    }

    fn wrote(&self, bytes: u64) {
        let mut ledger = self.volume.ledger();
        let remaining = self.remaining.load(Ordering::Acquire);
        let settled = bytes.min(remaining);
        self.remaining.store(remaining - settled, Ordering::Release);
        ledger.written += bytes;
        ledger.committed -= settled;
    }
}

impl Drop for DownloadWrites {
    fn drop(&mut self) {
        let mut ledger = self.volume.ledger();
        ledger.committed -= *self.remaining.get_mut();
    }
}

pub(crate) struct DownloadOperation {
    sender: watch::Sender<ModelDownloadEvent>,
    control: TransferControl,
    discard_partial: AtomicBool,
    finished: watch::Sender<bool>,
}

struct FinishOnDrop(watch::Sender<bool>);

impl Drop for FinishOnDrop {
    fn drop(&mut self) {
        self.0.send_replace(true);
    }
}

impl DownloadOperation {
    fn new(initial: ModelDownloadEvent) -> Self {
        Self {
            sender: watch::channel(initial).0,
            control: TransferControl::new(SOURCE_STALL_TIMEOUT),
            discard_partial: AtomicBool::new(false),
            finished: watch::channel(false).0,
        }
    }

    fn subscribe(&self) -> DownloadEventStream {
        watch_stream(self.sender.subscribe())
    }

    fn cancel(&self) {
        self.control.cancel();
    }

    fn is_cancelled(&self) -> bool {
        self.control.is_cancelled()
    }

    async fn wait_finished(&self) {
        let mut receiver = self.finished.subscribe();
        let _ = receiver.wait_for(|done| *done).await;
    }

    fn ensure_active(&self) -> Result<(), DownloadError> {
        if self.is_cancelled() {
            Err(cancelled_error())
        } else {
            Ok(())
        }
    }
}

/// Bounds every wait on the model source. Cancellation ends a wait immediately, so a stalled
/// request or a retry backoff never delays settling a cancelled operation, and a wait that
/// receives nothing for `stall_timeout` becomes a retryable network interruption.
struct TransferControl {
    cancelled: watch::Sender<bool>,
    stall_timeout: Duration,
}

impl TransferControl {
    fn new(stall_timeout: Duration) -> Self {
        Self {
            cancelled: watch::channel(false).0,
            stall_timeout,
        }
    }

    fn cancel(&self) {
        self.cancelled.send_replace(true);
    }

    fn is_cancelled(&self) -> bool {
        *self.cancelled.borrow()
    }

    async fn cancellation(&self) {
        let mut receiver = self.cancelled.subscribe();
        let _ = receiver.wait_for(|cancelled| *cancelled).await;
    }

    async fn source_wait<T>(&self, future: impl Future<Output = T>) -> Result<T, DownloadError> {
        tokio::select! {
            biased;
            () = self.cancellation() => Err(cancelled_error()),
            result = tokio::time::timeout(self.stall_timeout, future) => {
                result.map_err(|_| source_stalled(self.stall_timeout))
            }
        }
    }

    async fn backoff(&self, delay: Duration) -> Result<(), DownloadError> {
        tokio::select! {
            biased;
            () = self.cancellation() => Err(cancelled_error()),
            () = tokio::time::sleep(delay) => Ok(()),
        }
    }
}

#[derive(Debug, serde::Deserialize)]
struct HubApiModel {
    sha: Option<String>,
    #[serde(default)]
    siblings: Vec<HubApiSibling>,
}

#[derive(Debug, serde::Deserialize)]
struct HubApiSibling {
    rfilename: String,
    size: Option<u64>,
    lfs: Option<HubApiLfs>,
}

#[derive(Debug, serde::Deserialize)]
struct HubApiLfs {
    sha256: String,
    size: u64,
}

#[derive(Debug)]
struct ResolvedRemoteMetadata {
    size: u64,
    sha256: Option<String>,
}

struct DownloadComponentPaths {
    partial: PathBuf,
    blob: PathBuf,
    checkpoint: PathBuf,
}

#[derive(Clone)]
struct DownloadIntegrity {
    digest: Option<StatefulSha256>,
    bytes: u64,
    checkpointed_bytes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DownloadIntegrityRecord {
    content: ContentIdentity,
    expected_size: u64,
    completed_bytes: u64,
    sha256_state: Option<Vec<u8>>,
}

impl DownloadComponentPaths {
    fn new(blobs: &Path, content_key: &str) -> Self {
        Self {
            blob: blobs.join(content_key),
            partial: blobs.join(format!("{content_key}.incomplete")),
            checkpoint: blobs.join(format!("{content_key}.integrity")),
        }
    }
}

impl DownloadIntegrityRecord {
    fn restore(self, content: &ContentIdentity, expected_size: u64) -> Option<DownloadIntegrity> {
        if &self.content != content
            || self.expected_size != expected_size
            || self.completed_bytes > expected_size
        {
            return None;
        }
        let digest = match (content, self.sha256_state) {
            (ContentIdentity::Sha256 { .. }, Some(bytes)) => {
                let serialized =
                    SerializedState::<StatefulSha256>::try_from(bytes.as_slice()).ok()?;
                Some(StatefulSha256::deserialize(&serialized).ok()?)
            }
            (ContentIdentity::Sha256 { .. }, None) | (_, Some(_)) => return None,
            (_, None) => None,
        };
        Some(DownloadIntegrity {
            digest,
            bytes: self.completed_bytes,
            checkpointed_bytes: self.completed_bytes,
        })
    }
}

impl DownloadIntegrity {
    fn empty(component: &ModelComponent) -> Self {
        Self {
            digest: matches!(&component.content, ContentIdentity::Sha256 { .. })
                .then(StatefulSha256::new),
            bytes: 0,
            checkpointed_bytes: 0,
        }
    }

    fn restore(
        component: &ModelComponent,
        record: DownloadIntegrityRecord,
    ) -> Result<Self, DownloadError> {
        record
            .restore(&component.content, component.size_bytes)
            .ok_or_else(|| invalid_checkpoint(component))
    }

    fn update(&mut self, bytes: &[u8]) -> Result<(), DownloadError> {
        let count = u64::try_from(bytes.len()).map_err(|_| DownloadError {
            kind: DownloadErrorKind::Integrity,
            message: "download chunk size overflows u64".to_owned(),
            retryable: false,
            resumable: false,
        })?;
        self.bytes = self.bytes.checked_add(count).ok_or_else(|| DownloadError {
            kind: DownloadErrorKind::Integrity,
            message: "download byte count overflows u64".to_owned(),
            retryable: false,
            resumable: false,
        })?;
        if let Some(digest) = self.digest.as_mut() {
            digest.update(bytes);
        }
        Ok(())
    }

    fn record(&self, component: &ModelComponent) -> DownloadIntegrityRecord {
        DownloadIntegrityRecord {
            content: component.content.clone(),
            expected_size: component.size_bytes,
            completed_bytes: self.bytes,
            sha256_state: self
                .digest
                .as_ref()
                .map(|digest| digest.serialize().as_slice().to_vec()),
        }
    }

    fn needs_checkpoint(&self) -> bool {
        self.bytes.saturating_sub(self.checkpointed_bytes) >= INTEGRITY_CHECKPOINT_INTERVAL
    }

    fn mark_checkpointed(&mut self) {
        self.checkpointed_bytes = self.bytes;
    }

    fn verify(&self, component: &ModelComponent) -> Result<(), DownloadError> {
        if self.bytes != component.size_bytes {
            return Err(DownloadError {
                kind: DownloadErrorKind::Integrity,
                message: format!("unexpected size for {}", component.path.display()),
                retryable: true,
                resumable: true,
            });
        }
        let ContentIdentity::Sha256 { value: expected } = &component.content else {
            return Ok(());
        };
        let actual = self
            .digest
            .clone()
            .expect("SHA-256 content has an integrity digest")
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        if &actual != expected {
            return Err(DownloadError {
                kind: DownloadErrorKind::Integrity,
                message: format!("SHA-256 mismatch for {}", component.path.display()),
                retryable: false,
                resumable: false,
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum DownloadErrorKind {
    Cancelled,
    InsufficientDiskSpace {
        required_bytes: u64,
        available_bytes: u64,
    },
    SourceUnavailable,
    CredentialRejected,
    GatedAccessDenied {
        credentialed: bool,
    },
    SourceAccessRefused {
        reason: Option<String>,
    },
    MissingSource,
    Network,
    ProxyAuthenticationRequired,
    Integrity,
    FileSystem,
    InvalidRequest,
    Internal,
}

#[derive(Clone, Debug, thiserror::Error)]
#[error("{message}")]
struct DownloadError {
    kind: DownloadErrorKind,
    message: String,
    retryable: bool,
    resumable: bool,
}

impl DownloadError {
    /// Records that the request the Hub refused with `GatedRepo` 403 presented the configured
    /// token. Non-gated 403 refusals (`SourceAccessRefused`) are unaffected.
    fn presented_credential(mut self, credentialed: bool) -> Self {
        if let DownloadErrorKind::GatedAccessDenied { credentialed: denied } = &mut self.kind {
            *denied |= credentialed;
        }
        self
    }

    fn resumable(&self) -> bool {
        self.resumable
    }

    fn retryable(&self) -> bool {
        self.retryable
    }

    fn to_failure(&self) -> Option<DownloadFailure> {
        Some(match &self.kind {
            DownloadErrorKind::Cancelled => return None,
            DownloadErrorKind::InsufficientDiskSpace {
                required_bytes,
                available_bytes,
            } => DownloadFailure::InsufficientDiskSpace {
                required_bytes: *required_bytes,
                available_bytes: *available_bytes,
            },
            DownloadErrorKind::CredentialRejected
            | DownloadErrorKind::GatedAccessDenied {
                credentialed: false,
            } => DownloadFailure::HuggingFaceAccessRequired {
                access: HuggingFaceAccess::SignIn,
            },
            DownloadErrorKind::GatedAccessDenied { credentialed: true } => {
                DownloadFailure::HuggingFaceAccessRequired {
                    access: HuggingFaceAccess::AcceptTerms,
                }
            }
            DownloadErrorKind::SourceAccessRefused { reason } => {
                DownloadFailure::SourceAccessRefused {
                    message: hub_forbidden_message(reason.as_deref()),
                }
            }
            DownloadErrorKind::SourceUnavailable | DownloadErrorKind::MissingSource => {
                DownloadFailure::SourceUnavailable
            }
            DownloadErrorKind::Network => DownloadFailure::NetworkUnavailable,
            DownloadErrorKind::ProxyAuthenticationRequired => {
                DownloadFailure::ProxyAuthenticationRequired
            }
            DownloadErrorKind::Integrity => DownloadFailure::CorruptDownload,
            DownloadErrorKind::FileSystem => DownloadFailure::LocalStorageFailure,
            DownloadErrorKind::InvalidRequest => DownloadFailure::Internal {
                message: self.message.clone(),
            },
            DownloadErrorKind::Internal => DownloadFailure::Internal {
                message: self.message.clone(),
            },
        })
    }
}

enum SpaceAdmission {
    Checked {
        required_bytes: u64,
        available_bytes: u64,
        writes: Result<DownloadWrites, DownloadError>,
    },
    Failed(DownloadError),
}

impl ManagedModelStore {
    pub(crate) async fn start_target_downloads(
        &self,
        packages: Vec<ModelPackage>,
    ) -> Result<Vec<DownloadEventStream>, InventoryError> {
        let packages = packages
            .into_iter()
            .map(|package| {
                let package_id = package.id.clone();
                let key = package_download_key(&package);
                ValidatedDownloadPackage::new(package).map(|package| (package_id, key, package))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut resolved_packages = Vec::with_capacity(packages.len());
        for (package_id, key, package) in packages {
            let installed = match self.acquired_package_from_snapshot(&package_id) {
                Ok((_package, resolved)) => Some(resolved.model),
                Err(InventoryError::NotFound(_)) | Err(InventoryError::NotReady(_)) => None,
                Err(error) => return Err(error),
            };
            resolved_packages.push((key, package, installed));
        }
        // What each package to admit would write, known before any operation is admitted: a
        // failed probe of its sources admits none. The probes run without the operations lock,
        // so cancellations and releases are not held up behind them; a package whose operation
        // ended in the meantime is probed on the next round.
        let mut owns = std::collections::BTreeMap::new();
        let mut operations = loop {
            let operations = self.operations.lock().await;
            let unprobed = resolved_packages
                .iter()
                .filter(|(key, _, installed)| {
                    installed.is_none()
                        && !owns.contains_key(key)
                        && !operations
                            .get(key)
                            .is_some_and(|operation| !operation.is_cancelled())
                })
                .map(|(key, package, _)| (key, package))
                .collect::<Vec<_>>();
            if unprobed.is_empty() {
                break operations;
            }
            drop(operations);
            for (key, package) in unprobed {
                let own = self
                    .outstanding_bytes(package)
                    .await
                    .map_err(|error| InventoryError::Io(error.to_string()))?;
                owns.insert(key.clone(), own);
            }
        };
        let mut streams = Vec::with_capacity(resolved_packages.len());
        let mut admitted: Vec<(String, String, ValidatedDownloadPackage, Arc<DownloadOperation>, u64)> =
            Vec::new();
        for (key, package, installed) in resolved_packages {
            // A package admitted earlier in this request is joined. A cancelled operation is
            // still settling; joining it would end the new request as cancelled. A fresh
            // operation replaces it and waits on the repository lock.
            let joined = admitted
                .iter()
                .find(|(admitted_key, ..)| *admitted_key == key)
                .map(|(.., operation, _)| operation)
                .or_else(|| {
                    operations
                        .get(&key)
                        .filter(|operation| !operation.is_cancelled())
                });
            if let Some(operation) = joined {
                streams.push(operation.subscribe());
                continue;
            }
            let operation_id = random_id("download")?;
            if let Some(model) = installed {
                let (_sender, receiver) = watch::channel(ModelDownloadEvent::Ready {
                    operation_id,
                    model: Box::new(model),
                });
                streams.push(watch_stream(receiver));
                continue;
            }
            // Probed above: under this lock, a package neither joined nor installed was.
            let own = owns[&key];
            let (repository, revision) = package.repository_revision();
            let initial = ModelDownloadEvent::Resolving {
                operation_id: operation_id.clone(),
                repository: repository.to_owned(),
                revision: revision.to_owned(),
            };
            let operation = Arc::new(DownloadOperation::new(initial));
            streams.push(operation.subscribe());
            admitted.push((key, operation_id, package, operation, own));
        }
        for (key, _, _, operation, _) in &admitted {
            operations.insert(key.clone(), Arc::clone(operation));
        }
        drop(operations);
        // Packages admitted together, such as a model and its separate draft, need disk space
        // together. Admit the whole batch atomically under one ledger lock so each package
        // reserves only its own bytes and never double-counts its companions.
        if !admitted.is_empty() {
            let sizes = admitted
                .iter()
                .map(|(.., own)| *own)
                .collect::<Vec<_>>();
            let total_required = sizes.iter().copied().fold(0_u64, u64::saturating_add);
            let admissions: Vec<SpaceAdmission> = match self.volume.admit_batch(&sizes) {
                Ok((available_bytes, Ok(handles))) => handles
                    .into_iter()
                    .map(|writes| SpaceAdmission::Checked {
                        required_bytes: total_required,
                        available_bytes,
                        writes: Ok(writes),
                    })
                    .collect(),
                Ok((available_bytes, Err(error))) => (0..admitted.len())
                    .map(|_| SpaceAdmission::Checked {
                        required_bytes: total_required,
                        available_bytes,
                        writes: Err(error.clone()),
                    })
                    .collect(),
                Err(error) => (0..admitted.len())
                    .map(|_| SpaceAdmission::Failed(error.clone()))
                    .collect(),
            };
            for ((key, operation_id, package, operation, _own), admitted_space) in
                admitted.into_iter().zip(admissions)
            {
                let manager = self.clone();
                perchcore_service_utils::owner::spawn("a download", async move {
                    manager
                        .run_download(key, operation_id, package, operation, admitted_space)
                        .await;
                });
            }
        }
        Ok(streams)
    }

    /// Stops a package download. A user's cancellation also discards its partial files; work
    /// stopped because a sibling package failed keeps them so a retry resumes.
    pub(crate) async fn cancel_package_download(
        &self,
        package: &ModelPackage,
        discard_partial: bool,
    ) -> Result<(), InventoryError> {
        ValidatedDownloadPackage::new(package.clone())?;
        let key = package_download_key(package);
        let operation = self
            .operations
            .lock()
            .await
            .get(&key)
            .cloned()
            .ok_or_else(|| InventoryError::NotFound("active download".to_owned()))?;
        if discard_partial {
            operation.discard_partial.store(true, Ordering::Release);
        }
        operation.cancel();
        Ok(())
    }

    /// Stops every active package download without discarding partial files and waits for every
    /// task to flush its checkpoint and release its repository lock.
    pub(crate) async fn cancel_all_downloads_and_wait(&self) {
        let operations: Vec<Arc<DownloadOperation>> = {
            let operations = self.operations.lock().await;
            operations.values().cloned().collect()
        };
        for operation in &operations {
            operation.cancel();
        }
        for operation in operations {
            operation.wait_finished().await;
        }
    }

    /// Bytes a package still has to write into this store's volume, from each component's source.
    async fn outstanding_bytes(&self, package: &ValidatedDownloadPackage) -> std::io::Result<u64> {
        let (repository, _) = package.repository_revision();
        let repo_root = self.config.root.join("hub").join(hf_repo_dir(repository));
        let components = package.components();
        Ok(space_bytes(components, &self.component_sources(&repo_root, components).await?))
    }

    /// Where each of `components` of the repository at `repo_root` comes from: a file on this
    /// computer holding its content (`local_sources`), cloned where the volume of the
    /// repository's blobs clones it and copied otherwise, or the Hub, after what the store
    /// already holds of it. The download takes each component exactly as decided here.
    async fn component_sources(
        &self,
        repo_root: &Path,
        components: &[ModelComponent],
    ) -> std::io::Result<Vec<ComponentSource>> {
        let mut sources = Vec::with_capacity(components.len());
        for (component, local) in components.iter().zip(self.local_sources(components)) {
            if let Some(relocated) = relocated_source(repo_root, component) {
                sources.push(ComponentSource::Local(relocated));
                continue;
            }
            let resumed = component_partial_len(repo_root, component).await;
            let local = match local {
                Some(path) if resumed < component.size_bytes => {
                    // The copy names the file itself: a Hugging Face snapshot entry is a
                    // symbolic link.
                    tokio::fs::canonicalize(&path).await.ok()
                }
                _ => None,
            };
            sources.push(match local {
                None => ComponentSource::Hub { resumed },
                Some(path) => {
                    let (blobs, root) = (repo_root.join("blobs"), self.config.root.clone());
                    let local = perchcore_service_utils::blocking::run(move || {
                        LocalSource::probe(path, &blobs, &root)
                    })
                    .await?;
                    ComponentSource::Local(local)
                }
            });
        }
        Ok(sources)
    }

    async fn run_download(
        &self,
        operation_key: String,
        operation_id: String,
        package: ValidatedDownloadPackage,
        operation: Arc<DownloadOperation>,
        admitted_space: SpaceAdmission,
    ) {
        let _finished = FinishOnDrop(operation.finished.clone());
        let result = self
            .run_download_locked(&operation_id, package, &operation, admitted_space)
            .await;
        if let Err(failure) = result {
            let model_id = current_model_id(&operation.sender.borrow());
            let (completed_bytes, total_bytes) = progress_totals(&operation.sender.borrow());
            let Some(download_failure) = failure.to_failure() else {
                if let Some(model_id) = model_id.as_ref()
                    && let Ok(mut models) = self.models.write()
                    && models.get(model_id).is_none_or(|model| {
                        !downloading_by_another(&model.availability, &operation_id)
                    })
                {
                    models.remove(model_id);
                }
                operation
                    .sender
                    .send_replace(ModelDownloadEvent::Cancelled {
                        operation_id,
                        model_id,
                        completed_bytes,
                        total_bytes,
                    });
                self.release_operation(&operation_key, &operation).await;
                return;
            };
            tracing::warn!(%operation_id, kind = ?failure.kind, error = %failure.message, "model download failed");
            let resumable = failure.resumable();
            if let Some(model_id) = model_id.as_ref()
                && let Ok(mut models) = self.models.write()
                && let Some(model) = models.get_mut(model_id)
                && !downloading_by_another(&model.availability, &operation_id)
            {
                let (completed_bytes, total_bytes) = progress_totals(&operation.sender.borrow());
                model.availability = ModelAvailability::Interrupted {
                    completed_bytes,
                    total_bytes,
                    resumable,
                    failure: download_failure.clone(),
                    updated_at: now(),
                };
                model.updated_at = now();
            }
            operation.sender.send_replace(ModelDownloadEvent::Failed {
                operation_id,
                model_id,
                error: download_failure,
                completed_bytes,
                total_bytes,
                resumable,
            });
        }
        self.release_operation(&operation_key, &operation).await;
    }

    /// Removes the admission entry only while it still names this operation; a request admitted
    /// after cancellation may already have replaced it.
    /// For each component, a file on this computer outside PerchCore's store holding exactly its
    /// content (an installation in a Hugging Face cache), which the download copies instead of
    /// fetching.
    fn local_sources(&self, components: &[ModelComponent]) -> Vec<Option<PathBuf>> {
        let external = self
            .models
            .read()
            .map(|models| {
                models
                    .values()
                    .filter(|model| {
                        !matches!(model.location, ModelLocation::PerchCoreCache { .. })
                            && matches!(model.availability, ModelAvailability::Available { .. })
                    })
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let mut by_content = std::collections::BTreeMap::new();
        for model in &external {
            let Ok(resolved) = crate::service::resolve_components(&self.config.root, model) else {
                continue;
            };
            for (declared, resolved) in model.location.components().iter().zip(resolved) {
                if let ContentIdentity::Sha256 { value } = &declared.content {
                    by_content
                        .entry((value.clone(), declared.size_bytes))
                        .or_insert(resolved.path);
                }
            }
        }
        components
            .iter()
            .map(|component| match &component.content {
                ContentIdentity::Sha256 { value } => by_content
                    .get(&(value.clone(), component.size_bytes))
                    .cloned()
                    .or_else(|| self.external_copy_by_header(value, component.size_bytes)),
                _ => None,
            })
            .collect()
    }

    /// A file outside PerchCore's store whose header and size are a release-catalog file's (a
    /// folder's file, which has no Hub SHA-256): the copy found models use for those bytes. It is
    /// verified in full when copied, so a file that only shares the header is downloaded instead.
    fn external_copy_by_header(&self, sha256: &str, size_bytes: u64) -> Option<PathBuf> {
        use perchcore_service_contracts::models::ModelPackageInstallationOrigin;
        let content = self.catalog_file_content(sha256, size_bytes);
        content.header_digest.as_ref()?;
        let records = self.installed_packages.read().ok()?;
        records
            .records
            .values()
            .filter(|record| {
                record.installed.origin != ModelPackageInstallationOrigin::PerchCore
                    && content.held_by(record)
            })
            .find_map(|record| {
                let declared = record.model.location.components();
                let resolved =
                    crate::service::resolve_components(&self.config.root, &record.model).ok()?;
                declared
                    .iter()
                    .zip(resolved)
                    .find(|(declared, _)| declared.size_bytes == size_bytes)
                    .map(|(_, resolved)| resolved.path)
            })
    }

    async fn release_operation(&self, key: &str, operation: &Arc<DownloadOperation>) {
        let mut operations = self.operations.lock().await;
        if operations
            .get(key)
            .is_some_and(|current| Arc::ptr_eq(current, operation))
        {
            operations.remove(key);
        }
    }

    /// Runs one package download under its repository lock, and discards a cancelled download's
    /// partial files while still holding it, so no other download can be resuming from them.
    ///
    /// Acquires a concurrency slot before locking the repository so queued downloads never hold
    /// `repository_lock` while waiting for a slot, and cancellation while queued settles
    /// immediately without blocking on active transfers.
    async fn run_download_locked(
        &self,
        operation_id: &str,
        package: ValidatedDownloadPackage,
        operation: &DownloadOperation,
        admitted_space: SpaceAdmission,
    ) -> Result<(), DownloadError> {
        operation.ensure_active()?;
        let _slot = acquire_download_slot(&self.download_slots, &operation.control).await?;
        let (repository, _) = package.repository_revision();
        let repo_root = self.config.root.join("hub").join(hf_repo_dir(repository));
        let repository_lock = lock_repository(&self.config.root, repository)
            .await
            .map_err(inventory_download_error)?;
        let components = package.components().to_vec();
        let result = self
            .run_download_inner(operation_id, package, operation, admitted_space)
            .await;
        if result
            .as_ref()
            .is_err_and(|error| matches!(error.kind, DownloadErrorKind::Cancelled))
            && operation.discard_partial.load(Ordering::Acquire)
        {
            discard_partial_components(&repo_root, &components).await;
        }
        if result.is_err() {
            let pruned = repo_root.clone();
            perchcore_service_utils::blocking::run(move || {
                crate::store_fs::prune_empty_repository(&pruned);
            })
            .await;
        }
        drop(repository_lock);
        result
    }

    async fn run_download_inner(
        &self,
        operation_id: &str,
        package: ValidatedDownloadPackage,
        operation: &DownloadOperation,
        admitted_space: SpaceAdmission,
    ) -> Result<(), DownloadError> {
        operation.ensure_active()?;
        let (repository, revision) = package.repository_revision();
        let (owner, name) = repository.split_once('/').ok_or_else(|| DownloadError {
            kind: DownloadErrorKind::InvalidRequest,
            message: "repository must be owner/name".to_owned(),
            retryable: false,
            resumable: false,
        })?;
        let required = package.components();
        ensure_files_fit(&self.config.root, required).await?;
        let control = &operation.control;
        let ((repo, commit), credentialed) = resolve_with_credential_fallback(
            self.hub_credential(),
            &self.client,
            |client, token| async move {
                resolve_package(
                    &client,
                    token.as_deref(),
                    owner,
                    name,
                    repository,
                    revision,
                    required,
                    control,
                )
                .await
            },
        )
        .await?;
        let (repository, revision, components) = package.into_parts();
        let content_id = content_id(&components);
        let repo_root = self.config.root.join("hub").join(hf_repo_dir(&repository));
        let snapshot = repo_root.join("snapshots").join(&commit);
        let model_id = inventory_entry_id("perchcore-cache", &snapshot, &content_id);
        let total_bytes: u64 = components
            .iter()
            .map(|component| component.size_bytes)
            .fold(0_u64, u64::saturating_add);
        let existing = self.models.read().ok().and_then(|models| {
            models
                .get(&model_id)
                .filter(|model| matches!(model.availability, ModelAvailability::Available { .. }))
                .cloned()
        });
        if let Some(model) = existing {
            operation.sender.send_replace(ModelDownloadEvent::Ready {
                operation_id: operation_id.to_owned(),
                model: Box::new(model),
            });
            return Ok(());
        }

        let completed_bytes = resumable_bytes(&repo_root, &components).await;
        let sources = self
            .component_sources(&repo_root, &components)
            .await
            .map_err(download_io)?;
        let writes = match admitted_space {
            SpaceAdmission::Checked {
                required_bytes,
                available_bytes,
                writes,
            } => {
                operation
                    .sender
                    .send_replace(ModelDownloadEvent::CheckingSpace {
                        operation_id: operation_id.to_owned(),
                        model_id: model_id.clone(),
                        required_bytes,
                        available_bytes,
                        completed_bytes,
                        total_bytes,
                    });
                writes?
            }
            SpaceAdmission::Failed(error) => return Err(error),
        };

        let started_at = now();
        let planned = InventoryModel {
            id: model_id.clone(),
            content_id: content_id.clone(),
            created: started_at,
            name: repository.clone(),
            supported_parameters: Vec::new(),
            availability: ModelAvailability::Downloading {
                operation_id: operation_id.to_owned(),
                stage: DownloadStage::Queued,
                completed_bytes,
                total_bytes,
                current_component: None,
                started_at,
                updated_at: started_at,
            },
            source: ModelSource::HuggingFace {
                repository: repository.clone(),
                requested_revision: revision.clone(),
                commit: commit.clone(),
                metadata: None,
            },
            location: ModelLocation::PerchCoreCache {
                components: components.clone(),
                total_bytes,
                integrity: Integrity::Unverified {
                    reason: "download_in_progress".to_owned(),
                },
            },
            properties: InventoryProperties::Pending,
            operations: Vec::new(),
            updated_at: started_at,
        };
        self.models
            .write()
            .map_err(|_| DownloadError {
                kind: DownloadErrorKind::Internal,
                message: "inventory lock poisoned".to_owned(),
                retryable: false,
                resumable: true,
            })?
            .insert(model_id.clone(), planned);

        if let Some(first) = components.first() {
            operation.sender.send_replace(ModelDownloadEvent::Progress {
                operation_id: operation_id.to_owned(),
                model_id: model_id.clone(),
                stage: DownloadStage::Queued,
                completed_bytes,
                total_bytes,
                file: DownloadFileProgress {
                    path: first.path.clone(),
                    completed_bytes: component_partial_len(&repo_root, first).await,
                    total_bytes: first.size_bytes,
                },
                bytes_per_second: None,
                resumed_from_bytes: completed_bytes,
            });
        }

        ensure_owned_directory(&repo_root).await?;
        ensure_owned_directory(&repo_root.join("blobs")).await?;
        let started = Instant::now();
        let mut resumed_by_component = Vec::with_capacity(components.len());
        for component in &components {
            resumed_by_component.push(component_partial_len(&repo_root, component).await);
        }
        for (index, component) in components.iter().enumerate() {
            operation.ensure_active()?;
            let resumed_from = resumed_by_component[index];
            let mut last_progress_emit = Instant::now()
                .checked_sub(Duration::from_millis(100))
                .unwrap_or_else(Instant::now);
            download_component_with_retry(
                &repo,
                &self.config.root,
                &commit,
                component,
                sources[index].local(),
                |file_completed, stage| {
                    let timestamp = Instant::now();
                    if file_completed != component.size_bytes
                        && timestamp.duration_since(last_progress_emit) < Duration::from_millis(100)
                    {
                        return;
                    }
                    last_progress_emit = timestamp;
                    let previous_files = components[..index]
                        .iter()
                        .map(|item| item.size_bytes)
                        .fold(0_u64, u64::saturating_add);
                    let future_resumed = resumed_by_component[index + 1..]
                        .iter()
                        .copied()
                        .fold(0_u64, u64::saturating_add);
                    let completed = previous_files
                        .saturating_add(file_completed)
                        .saturating_add(future_resumed);
                    let elapsed = started.elapsed().as_secs_f64();
                    let previous_transferred = components[..index]
                        .iter()
                        .zip(&resumed_by_component[..index])
                        .map(|(item, resumed)| item.size_bytes.saturating_sub(*resumed))
                        .fold(0_u64, u64::saturating_add);
                    let transferred = previous_transferred
                        .saturating_add(file_completed.saturating_sub(resumed_from));
                    let rate =
                        (elapsed > 0.0 && transferred > 0).then(|| transferred as f64 / elapsed);
                    operation.sender.send_replace(ModelDownloadEvent::Progress {
                        operation_id: operation_id.to_owned(),
                        model_id: model_id.clone(),
                        stage,
                        completed_bytes: completed,
                        total_bytes,
                        file: DownloadFileProgress {
                            path: component.path.clone(),
                            completed_bytes: file_completed,
                            total_bytes: component.size_bytes,
                        },
                        bytes_per_second: rate,
                        resumed_from_bytes: resumed_from,
                    });
                    if let Ok(mut models) = self.models.write()
                        && let Some(model) = models.get_mut(&model_id)
                    {
                        let updated_at = now();
                        model.availability = ModelAvailability::Downloading {
                            operation_id: operation_id.to_owned(),
                            stage,
                            completed_bytes: completed,
                            total_bytes,
                            current_component: Some(component.path.clone()),
                            started_at,
                            updated_at,
                        };
                        model.updated_at = updated_at;
                    }
                },
                &operation.control,
                &writes,
            )
            .await
            .map_err(|error| error.presented_credential(credentialed))?;
        }

        if let Some(last) = components.last() {
            operation.sender.send_replace(ModelDownloadEvent::Progress {
                operation_id: operation_id.to_owned(),
                model_id: model_id.clone(),
                stage: DownloadStage::Verifying,
                completed_bytes: total_bytes,
                total_bytes,
                file: DownloadFileProgress {
                    path: last.path.clone(),
                    completed_bytes: last.size_bytes,
                    total_bytes: last.size_bytes,
                },
                bytes_per_second: None,
                resumed_from_bytes: 0,
            });
        }

        operation.ensure_active()?;
        publish_package_snapshot(&repo_root, &snapshot, &components).await?;
        let ready_at = now();
        let primary = components
            .iter()
            .filter(|component| {
                matches!(
                    component.role,
                    perchcore_service_contracts::ComponentRole::Weights
                        | perchcore_service_contracts::ComponentRole::Shard
                )
            })
            .min_by_key(|component| component.shard_index.unwrap_or(0))
            .map(|component| snapshot.join(&component.path))
            .or_else(|| crate::inventory::package_primary_path(&snapshot, &components))
            .ok_or_else(|| DownloadError {
                kind: DownloadErrorKind::Internal,
                message: "published model has no runnable weight component".to_owned(),
                retryable: false,
                resumable: false,
            })?;
        let model = build_model(
            model_id.clone(),
            content_id,
            started_at,
            ready_at,
            ModelSource::HuggingFace {
                repository: repository.clone(),
                requested_revision: revision.clone(),
                commit,
                metadata: None,
            },
            ModelLocation::PerchCoreCache {
                total_bytes,
                components,
                integrity: Integrity::Verified {
                    method: "content_identity".to_owned(),
                },
            },
            &primary,
            true,
            &self.cache,
        )
        .map_err(|error| DownloadError {
            kind: DownloadErrorKind::Internal,
            message: error.to_string(),
            retryable: true,
            resumable: true,
        })?;
        let ready = self
            .complete_and_publish_model(model)
            .await
            .map_err(|error| DownloadError {
                kind: DownloadErrorKind::Internal,
                message: error.to_string(),
                retryable: true,
                resumable: true,
            })?;
        operation.sender.send_replace(ModelDownloadEvent::Ready {
            operation_id: operation_id.to_owned(),
            model: Box::new(ready),
        });
        Ok(())
    }
}

async fn publish_package_snapshot(
    repo_root: &Path,
    snapshot: &Path,
    components: &[ModelComponent],
) -> Result<(), DownloadError> {
    ensure_owned_directory(&repo_root.join("snapshots")).await?;

    match tokio::fs::symlink_metadata(snapshot).await {
        Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => {
            let mut directories = std::collections::BTreeSet::new();
            for component in components {
                publish_snapshot_link(repo_root, snapshot, snapshot, component).await?;
                directories.extend(entry_directories(snapshot, &component.path));
            }
            return sync_directories(&directories).await;
        }
        Ok(_) => quarantine(snapshot).await?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(download_io(error)),
    }

    // Staged beside the snapshot under a name of its own (`seismic_io::Store::stage`) and
    // published whole: a reader finds the snapshot whole or absent, and a stage a dead writer
    // left is the store's sweep's. Every writer of this repository's snapshots holds its record's
    // lock (`store_fs::repository_record`), a download and a removal alike.
    //
    // A volume without hard links stores a blob's bytes in its entry, moved there like a link
    // into the stage, so that snapshot too is published whole. A stage that is not published is
    // discarded with what it holds: a failure first takes each blob back out of it, and a dead
    // writer's stage keeps them until the next download does (`snapshot_blobs::restore_staged`).
    let staged = crate::store_fs::stage(snapshot).map_err(download_io)?;
    let stage = staged.path().to_owned();
    let mut moved = Vec::new();
    let mut directories = std::collections::BTreeSet::new();
    let mut filled = Ok(());
    for component in components {
        match publish_snapshot_link(repo_root, staged.path(), snapshot, component).await {
            Ok(published) => {
                if published == Published::Moved {
                    moved.push(component);
                }
                directories.extend(entry_directories(staged.path(), &component.path));
            }
            Err(error) => {
                filled = Err(error);
                break;
            }
        }
    }
    // `Staged` syncs nothing: what it holds is synced before the rename that publishes it.
    if filled.is_ok() {
        filled = sync_directories(&directories).await;
    }
    let published: Result<(), (seismic_io::Staged, DownloadError)> = match filled {
        Ok(()) => {
            crate::snapshot_blobs::crash_point("publish:before_stage");
            perchcore_service_utils::blocking::run(move || staged.try_publish())
                .await
                .map_err(|(staged, error)| (staged, download_io(std::io::Error::other(error))))
        }
        Err(error) => Err((staged, error)),
    };
    let repository = repo_root.to_owned();
    let entries = moved
        .iter()
        .map(|component| {
            let blob = repo_root.join("blobs").join(blob_key(&component.content));
            (blob, stage.join(&component.path), snapshot.join(&component.path))
        })
        .collect::<Vec<_>>();
    if let Err((staged, error)) = published {
        let back = perchcore_service_utils::blocking::run(move || {
            entries.iter().all(|(blob, staged_entry, published_entry)| {
                std::fs::rename(staged_entry, blob).is_ok()
                    && crate::snapshot_blobs::edit_record(&repository, blob, &[], &[staged_entry, published_entry]).is_ok()
            })
        })
        .await;
        if !back {
            // A blob still in the stage stays there for the next download to take back.
            std::mem::forget(staged);
        }
        return Err(error);
    }
    // The record no longer names the stage's entries, gone with its name.
    perchcore_service_utils::blocking::run(move || -> std::io::Result<()> {
        for (blob, staged_entry, _) in &entries {
            crate::snapshot_blobs::edit_record(&repository, blob, &[], &[staged_entry])?;
        }
        Ok(())
    })
    .await
    .map_err(download_io)?;
    sync_parent(snapshot).await
}

/// The directories of `snapshot` that hold the entry at `path` within it: the snapshot and each
/// folder of the path.
fn entry_directories(snapshot: &Path, path: &Path) -> Vec<PathBuf> {
    snapshot
        .join(path)
        .ancestors()
        .skip(1)
        .take_while(|directory| directory.starts_with(snapshot))
        .map(Path::to_owned)
        .collect()
}

async fn ensure_owned_directory(path: &Path) -> Result<(), DownloadError> {
    ensure_store_directory(path)
        .await
        .map_err(inventory_download_error)
}

async fn download_component_with_retry(
    repo: &hf_hub::HFRepository<hf_hub::RepoTypeModel>,
    root: &Path,
    commit: &str,
    component: &ModelComponent,
    local_source: Option<&LocalSource>,
    mut progress: impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &DownloadWrites,
) -> Result<(), DownloadError> {
    let blobs = root
        .join("hub")
        .join(hf_repo_dir(&repo.repo_path()))
        .join("blobs");
    let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
    // On a volume without links the snapshot's own entry may hold the blob's bytes already.
    let entry = blobs.with_file_name("snapshots").join(commit).join(&component.path);
    if let Some(repo_root) = blobs.parent()
        && regular_file_len(&paths.blob).await.is_none()
        && crate::snapshot_blobs::publishes(repo_root, &paths.blob, &entry)
    {
        progress(component.size_bytes, DownloadStage::Verifying);
        return Ok(());
    }
    if recover_completed_blob(&paths, component).await? {
        progress(component.size_bytes, DownloadStage::Verifying);
        return Ok(());
    }
    if let Some(source) = local_source {
        match copy_local_component(source, component, &paths, &mut progress, control, writes).await {
            Ok(()) => return Ok(()),
            Err(error) if matches!(error.kind, DownloadErrorKind::Cancelled) => return Err(error),
            Err(error) => tracing::warn!(
                path = %component.path.display(),
                source = %source.path().display(),
                %error,
                "copying the component from this computer failed; downloading it instead"
            ),
        }
    }
    for attempt in 0..MAX_ATTEMPTS {
        // Each attempt resumes from the durable checkpoint: streamed bytes
        // past it may have been counted without reaching the file (a
        // buffered write fails later, e.g. on a full disk).
        let mut integrity = recover_partial(&paths, component).await?;
        progress(integrity.bytes, DownloadStage::Downloading);
        if control.is_cancelled() {
            return Err(cancelled_error());
        }
        match download_component_once(
            repo,
            commit,
            component,
            &paths,
            &mut integrity,
            &mut progress,
            control,
            writes,
        )
        .await
        {
            Ok(()) => return Ok(()),
            Err(error) if error.retryable() && attempt + 1 < MAX_ATTEMPTS => {
                tracing::warn!(
                    path = %component.path.display(),
                    attempt = attempt + 1,
                    completed_bytes = integrity.checkpointed_bytes,
                    error = %error,
                    "model download attempt interrupted; resuming from the durable checkpoint"
                );
                control
                    .backoff(Duration::from_secs(1_u64 << attempt.min(4)))
                    .await?;
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!("bounded retry loop returns on its final attempt")
}

async fn download_component_once(
    repo: &hf_hub::HFRepository<hf_hub::RepoTypeModel>,
    commit: &str,
    component: &ModelComponent,
    paths: &DownloadComponentPaths,
    integrity: &mut DownloadIntegrity,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &DownloadWrites,
) -> Result<(), DownloadError> {
    let mut offset = integrity.bytes;
    if offset == component.size_bytes {
        progress(component.size_bytes, DownloadStage::Verifying);
        if let Err(error) = integrity.verify(component) {
            discard_component_files(paths).await?;
            return Err(error);
        }
        publish_verified_blob(paths).await?;
        return Ok(());
    }

    let request = repo
        .download_file_stream()
        .filename(component.path.to_string_lossy().into_owned())
        .revision(commit.to_owned())
        .range(offset..component.size_bytes)
        .send();
    let (_reported_length, mut stream) =
        control.source_wait(request).await?.map_err(map_hf_error)?;
    let std_file = open_partial(&paths.partial)?;
    let mut file = tokio::fs::File::from_std(std_file);
    file.seek(std::io::SeekFrom::Start(offset))
        .await
        .map_err(download_io)?;
    let mut file = tokio::io::BufWriter::with_capacity(DOWNLOAD_WRITE_BUFFER_BYTES, file);
    loop {
        let chunk = match control
            .source_wait(stream.next())
            .await
            .and_then(|chunk| chunk.transpose().map_err(map_hf_error))
        {
            Ok(Some(chunk)) => chunk,
            Ok(None) => break,
            Err(error) => {
                persist_integrity_checkpoint_best_effort(
                    paths,
                    component,
                    integrity,
                    Some(&mut file),
                    &error,
                )
                .await;
                return Err(error);
            }
        };
        let chunk_len = u64::try_from(chunk.len()).map_err(|_| DownloadError {
            kind: DownloadErrorKind::Integrity,
            message: "download chunk size overflows u64".to_owned(),
            retryable: false,
            resumable: false,
        })?;
        if offset
            .checked_add(chunk_len)
            .is_none_or(|next| next > component.size_bytes)
        {
            return Err(DownloadError {
                kind: DownloadErrorKind::Integrity,
                message: format!(
                    "download exceeded expected size for {}",
                    component.path.display()
                ),
                retryable: true,
                resumable: true,
            });
        }
        if let Err(error) = writes.admit() {
            persist_integrity_checkpoint_best_effort(
                paths,
                component,
                integrity,
                Some(&mut file),
                &error,
            )
            .await;
            return Err(error);
        }
        file.write_all(&chunk).await.map_err(download_io)?;
        writes.wrote(chunk_len);
        integrity.update(&chunk)?;
        offset += chunk_len;
        progress(offset, DownloadStage::Downloading);
        if integrity.needs_checkpoint() {
            persist_integrity_checkpoint(paths, component, integrity, Some(&mut file)).await?;
        }
    }
    if offset != component.size_bytes {
        let error = DownloadError {
            kind: DownloadErrorKind::Network,
            message: format!(
                "download ended at {offset} bytes; expected {} for {}",
                component.size_bytes,
                component.path.display()
            ),
            retryable: true,
            resumable: true,
        };
        persist_integrity_checkpoint_best_effort(
            paths,
            component,
            integrity,
            Some(&mut file),
            &error,
        )
        .await;
        return Err(error);
    }
    persist_integrity_checkpoint(paths, component, integrity, Some(&mut file)).await?;
    drop(file);
    progress(component.size_bytes, DownloadStage::Verifying);
    if let Err(error) = integrity.verify(component) {
        discard_component_files(paths).await?;
        return Err(error);
    }
    publish_verified_blob(paths).await?;
    Ok(())
}

/// A component taken from a file already on this computer with the same content (the exact file
/// in a Hugging Face cache) instead of fetched. The blob is always PerchCore's own file, never a
/// link to the other one: a copy-on-write clone where the source was admitted as one, so the
/// bytes stay shared on disk until either file changes, otherwise a streamed copy, which a clone
/// that fails also falls back to. A copy, like a fetch, checks each write against the volume, so
/// a clone admitted as writing nothing still writes only what the volume admits. Either way it is
/// verified in full like a download before it becomes the blob, and the other file is only read.
async fn copy_local_component(
    source: &LocalSource,
    component: &ModelComponent,
    paths: &DownloadComponentPaths,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &DownloadWrites,
) -> Result<(), DownloadError> {
    if !matches!(component.content, ContentIdentity::Sha256 { .. }) {
        return Err(DownloadError {
            kind: DownloadErrorKind::Integrity,
            message: "only content with a SHA-256 identity is copied from this computer".to_owned(),
            retryable: false,
            resumable: false,
        });
    }
    discard_component_files(paths).await?;
    progress(0, DownloadStage::Verifying);
    let result = async {
        let cloned = match source {
            LocalSource::Clone(path) => {
                let (from, partial) = (path.clone(), paths.partial.clone());
                perchcore_service_utils::blocking::run(move || clone_file(&from, &partial)).await
            }
            LocalSource::Copy(_) => false,
        };
        let integrity = if cloned {
            verified_integrity(&paths.partial, component, progress, control).await?
        } else {
            streamed_copy(source.path(), &paths.partial, component, progress, control, writes).await?
        };
        atomic_json(&paths.checkpoint, &integrity.record(component)).await?;
        publish_verified_blob(paths).await
    }
    .await;
    if result.is_err() {
        discard_component_files(paths).await?;
    }
    result
}

/// Where a component's bytes come from ([`ManagedModelStore::component_sources`]).
#[derive(Clone, Debug, PartialEq, Eq)]
enum ComponentSource {
    /// The Hub, after the `resumed` bytes the store already holds of it (all of them for a
    /// completed blob).
    Hub { resumed: u64 },
    /// A file on this computer.
    Local(LocalSource),
}

/// A file on this computer holding a component's content: the file itself, never a link to it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum LocalSource {
    /// The volume of the repository's blobs clones it: the blob shares its extents.
    Clone(PathBuf),
    /// The volume of the repository's blobs cannot clone it: copied whole.
    Copy(PathBuf),
}

impl ComponentSource {
    /// What it writes to the store's volume for a component of `size_bytes`.
    fn space_bytes(&self, size_bytes: u64) -> u64 {
        match self {
            Self::Hub { resumed } => size_bytes.saturating_sub(*resumed),
            Self::Local(LocalSource::Clone(_)) => 0,
            Self::Local(LocalSource::Copy(_)) => size_bytes,
        }
    }

    /// The file on this computer it takes, if any.
    fn local(&self) -> Option<&LocalSource> {
        match self {
            Self::Hub { .. } => None,
            Self::Local(local) => Some(local),
        }
    }
}

impl LocalSource {
    /// `path`, cloned where the file system that holds (or will hold) `blobs`, in the store at
    /// `root`, clones it, and copied otherwise. The probe runs in `blobs`, or before the download
    /// creates it in its nearest existing ancestor within the store, the directory it is created
    /// in and so on its volume; never outside the store.
    fn probe(path: PathBuf, blobs: &Path, root: &Path) -> std::io::Result<Self> {
        let directory = blobs
            .ancestors()
            .take_while(|directory| directory.starts_with(root))
            .find(|directory| directory.is_dir())
            .ok_or_else(|| {
                let message = format!("the model store {} does not exist", root.display());
                std::io::Error::new(std::io::ErrorKind::NotFound, message)
            })?;
        Ok(if clones_into(&path, directory)? {
            Self::Clone(path)
        } else {
            Self::Copy(path)
        })
    }

    fn path(&self) -> &Path {
        match self {
            Self::Clone(path) | Self::Copy(path) => path,
        }
    }
}

/// What `components`, from `sources`, write to the store's volume.
fn space_bytes(components: &[ModelComponent], sources: &[ComponentSource]) -> u64 {
    components
        .iter()
        .zip(sources)
        .fold(0_u64, |sum, (component, source)| {
            sum.saturating_add(source.space_bytes(component.size_bytes))
        })
}

/// Whether the file system holding `directory` clones `source` into it: a clone made in
/// `directory` and removed again (a clone it cannot remove is an error, never left behind unnamed).
fn clones_into(source: &Path, directory: &Path) -> std::io::Result<bool> {
    // A name the store's sweep removes, should this process die before it does.
    let probe = seismic_io::Temporary::reserve(directory, std::ffi::OsStr::new("clone-probe"));
    let cloned = clone_file(source, probe.path());
    if cloned {
        std::fs::remove_file(probe.path()).map_err(|error| {
            let message = format!("removing the clone probe {}: {error}", probe.path().display());
            std::io::Error::new(error.kind(), message)
        })?;
    }
    Ok(cloned)
}

/// Creates `destination` as a copy-on-write clone of `source` (APFS `clonefile`), sharing its
/// extents until either file changes. False where the file system cannot clone, leaving nothing
/// at `destination`.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn clone_file(source: &Path, destination: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt as _;
    const CLONE_NOFOLLOW: u32 = 0x0001;
    let (Ok(source), Ok(destination)) = (
        std::ffi::CString::new(source.as_os_str().as_bytes()),
        std::ffi::CString::new(destination.as_os_str().as_bytes()),
    ) else {
        return false;
    };
    // SAFETY: both pointers are NUL-terminated paths that outlive the call. `clonefile` creates
    // the destination atomically, so a failure leaves nothing behind.
    unsafe { libc::clonefile(source.as_ptr(), destination.as_ptr(), CLONE_NOFOLLOW) == 0 }
}

/// Creates `destination` as a copy-on-write clone of `source` (the `FICLONE` reflink of btrfs,
/// XFS and bcachefs), sharing its extents until either file changes. False where the file system
/// cannot clone, leaving nothing at `destination`.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn clone_file(source: &Path, destination: &Path) -> bool {
    use std::os::fd::AsRawFd as _;
    let Ok(input) = File::open(source) else {
        return false;
    };
    let Ok(output) = Privacy::Owner
        .options()
        .write(true)
        .create_new(true)
        .open(destination)
    else {
        return false;
    };
    // SAFETY: both descriptors are open for the duration of the call.
    let cloned = unsafe { libc::ioctl(output.as_raw_fd(), libc::FICLONE, input.as_raw_fd()) } == 0;
    if !cloned {
        drop(output);
        let _ = std::fs::remove_file(destination);
    }
    cloned
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android"
)))]
fn clone_file(_source: &Path, _destination: &Path) -> bool {
    false
}

/// Copies `source` to the new partial file `destination`, hashing the bytes as they are written,
/// and checks the copy is exactly `component`'s content.
async fn streamed_copy(
    source: &Path,
    destination: &Path,
    component: &ModelComponent,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
    writes: &DownloadWrites,
) -> Result<DownloadIntegrity, DownloadError> {
    use tokio::io::AsyncReadExt as _;
    let mut input = open_uncached_read(source).await?;
    let mut output = tokio::fs::File::from_std(open_partial(destination)?);
    let mut integrity = DownloadIntegrity::empty(component);
    let mut buffer = vec![0_u8; 8 * 1024 * 1024];
    let mut input_offset = 0_u64;
    let mut output_dropped = 0_u64;
    loop {
        if control.is_cancelled() {
            return Err(cancelled_error());
        }
        let read = input.read(&mut buffer).await.map_err(download_io)?;
        if read == 0 {
            break;
        }
        let next_input_offset = input_offset.saturating_add(read as u64);
        release_cached_range(&input, input_offset, Some(next_input_offset)).await;
        input_offset = next_input_offset;
        writes.admit()?;
        output
            .write_all(&buffer[..read])
            .await
            .map_err(download_io)?;
        writes.wrote(read as u64);
        integrity.update(&buffer[..read])?;
        if integrity.bytes > component.size_bytes {
            return Err(DownloadError {
                kind: DownloadErrorKind::Integrity,
                message: format!("unexpected size for {}", source.display()),
                retryable: false,
                resumable: false,
            });
        }
        if seismic_io::STREAM_CACHE_NEEDS_RELEASE
            && integrity.bytes.saturating_sub(output_dropped) >= INTEGRITY_CHECKPOINT_INTERVAL
        {
            output.flush().await.map_err(download_io)?;
            output.sync_data().await.map_err(download_io)?;
            release_cached_range(&output, output_dropped, Some(integrity.bytes)).await;
            output_dropped = integrity.bytes;
        }
        progress(integrity.bytes, DownloadStage::Verifying);
    }
    release_cached_range(&input, 0, None).await;
    output.flush().await.map_err(download_io)?;
    output.sync_data().await.map_err(download_io)?;
    release_cached_range(&output, 0, None).await;
    integrity.verify(component)?;
    Ok(integrity)
}

/// Reads `path` in full and checks it is exactly `component`'s content.
async fn verified_integrity(
    path: &Path,
    component: &ModelComponent,
    progress: &mut impl FnMut(u64, DownloadStage),
    control: &TransferControl,
) -> Result<DownloadIntegrity, DownloadError> {
    use tokio::io::AsyncReadExt as _;
    let mut file = open_uncached_read(path).await?;
    let mut integrity = DownloadIntegrity::empty(component);
    let mut buffer = vec![0_u8; 8 * 1024 * 1024];
    loop {
        if control.is_cancelled() {
            return Err(cancelled_error());
        }
        let read = file.read(&mut buffer).await.map_err(download_io)?;
        if read == 0 {
            break;
        }
        let prev_bytes = integrity.bytes;
        integrity.update(&buffer[..read])?;
        release_cached_range(&file, prev_bytes, Some(integrity.bytes)).await;
        progress(integrity.bytes, DownloadStage::Verifying);
    }
    release_cached_range(&file, 0, None).await;
    integrity.verify(component)?;
    Ok(integrity)
}

async fn recover_partial(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
) -> Result<DownloadIntegrity, DownloadError> {
    let partial_len = regular_file_len(&paths.partial).await;
    let record = read_integrity_record(&paths.checkpoint).await;
    let Some((partial_len, record)) = partial_len.zip(record) else {
        // Whatever is there of the two, a checkpoint found only as the version a replacement set
        // aside of it among them, goes: nothing is left that the store's sweep would put back.
        discard_component_files(paths).await?;
        return Ok(DownloadIntegrity::empty(component));
    };
    let integrity = match DownloadIntegrity::restore(component, record) {
        Ok(integrity) if partial_len >= integrity.bytes => integrity,
        _ => {
            discard_component_files(paths).await?;
            return Ok(DownloadIntegrity::empty(component));
        }
    };
    if partial_len > integrity.bytes {
        tokio::fs::OpenOptions::new()
            .write(true)
            .open(&paths.partial)
            .await
            .map_err(download_io)?
            .set_len(integrity.bytes)
            .await
            .map_err(download_io)?;
    }
    Ok(integrity)
}

async fn recover_completed_blob(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
) -> Result<bool, DownloadError> {
    let mut blob_len = regular_file_len(&paths.blob).await;
    // On a volume without links a dead publisher may have left the blob in its snapshot's stage
    // (`snapshot_blobs::restore_staged`): taken back, it is recovered like any other.
    if blob_len.is_none() && restore_staged_blob(paths, component).await? {
        blob_len = regular_file_len(&paths.blob).await;
    }
    let Some(blob_len) = blob_len else {
        return Ok(false);
    };
    let checkpoint = read_integrity_record(&paths.checkpoint)
        .await
        .and_then(|record| DownloadIntegrity::restore(component, record).ok());
    if blob_len == component.size_bytes
        && let Some(integrity) = checkpoint
        && integrity.bytes == component.size_bytes
        && integrity.verify(component).is_ok()
    {
        return Ok(true);
    }
    if blob_len == component.size_bytes
        && matches!(component.content, ContentIdentity::Sha256 { .. })
    {
        let control = TransferControl::new(SOURCE_STALL_TIMEOUT);
        if let Ok(integrity) =
            verified_integrity(&paths.blob, component, &mut |_, _| {}, &control).await
        {
            atomic_json(&paths.checkpoint, &integrity.record(component)).await?;
            return Ok(true);
        }
    }

    discard_component_files(paths).await?;
    Ok(false)
}

/// [`crate::snapshot_blobs::restore_staged`] for `component`'s blob: whether it was taken back.
async fn restore_staged_blob(paths: &DownloadComponentPaths, component: &ModelComponent) -> Result<bool, DownloadError> {
    let Some(repo_root) = paths.blob.parent().and_then(Path::parent).map(Path::to_owned) else {
        return Ok(false);
    };
    let (blob, size) = (paths.blob.clone(), component.size_bytes);
    perchcore_service_utils::blocking::run(move || crate::snapshot_blobs::restore_staged(&repo_root, &blob, size))
        .await
        .map_err(download_io)
}

/// The entry of another snapshot of the repository at `repo_root` that holds `component`'s bytes
/// on a volume without links, its blob moved there ([`crate::snapshot_blobs::relocate`]), when
/// the repository holds no blob of it: copied as a file of this computer is
/// ([`copy_local_component`]), admitted, cancellable and verified, never downloaded again.
fn relocated_source(repo_root: &Path, component: &ModelComponent) -> Option<LocalSource> {
    let blob = repo_root.join("blobs").join(blob_key(&component.content));
    if blob.symlink_metadata().is_ok() {
        return None;
    }
    crate::snapshot_blobs::relocated_holder(repo_root, &blob, component.size_bytes).map(LocalSource::Copy)
}

async fn acquire_download_slot<'a>(
    slots: &'a tokio::sync::Semaphore,
    control: &TransferControl,
) -> Result<tokio::sync::SemaphorePermit<'a>, DownloadError> {
    tokio::select! {
        biased;
        () = control.cancellation() => Err(cancelled_error()),
        slot = slots.acquire() => slot.map_err(|error| DownloadError {
            kind: DownloadErrorKind::Internal,
            message: error.to_string(),
            retryable: false,
            resumable: true,
        }),
    }
}

async fn persist_integrity_checkpoint_best_effort(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
    integrity: &mut DownloadIntegrity,
    file: Option<&mut tokio::io::BufWriter<tokio::fs::File>>,
    original_error: &DownloadError,
) {
    if matches!(original_error.kind, DownloadErrorKind::Cancelled) {
        return;
    }
    if let Err(checkpoint_error) =
        persist_integrity_checkpoint(paths, component, integrity, file).await
    {
        tracing::warn!(
            path = %component.path.display(),
            original_kind = ?original_error.kind,
            checkpoint_error = %checkpoint_error.message,
            "failed to persist download integrity checkpoint on error path"
        );
    }
}

async fn persist_integrity_checkpoint(
    paths: &DownloadComponentPaths,
    component: &ModelComponent,
    integrity: &mut DownloadIntegrity,
    file: Option<&mut tokio::io::BufWriter<tokio::fs::File>>,
) -> Result<(), DownloadError> {
    if integrity.bytes == integrity.checkpointed_bytes {
        return Ok(());
    }
    if let Some(file) = file {
        file.flush().await.map_err(download_io)?;
        file.get_mut().sync_data().await.map_err(download_io)?;
        release_cached_range(file.get_ref(), 0, Some(integrity.bytes)).await;
    } else {
        let opened = tokio::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&paths.partial)
            .await
            .map_err(download_io)?;
        opened.sync_data().await.map_err(download_io)?;
        release_cached_range(&opened, 0, Some(integrity.bytes)).await;
    }
    atomic_json(&paths.checkpoint, &integrity.record(component)).await?;
    integrity.mark_checkpointed();
    Ok(())
}

/// Rename the verified partial blob onto the blob, its content address, which it then holds
/// unchanged until it is removed. The partial is no temporary file of the store: a download
/// resumes it in place, across restarts, so it is named `<key>.incomplete`, which the store's
/// sweep keeps. The repository's record lock (`store_fs::repository_record`), which
/// `run_download_locked` holds across processes for the whole download, makes this download the
/// only writer of both paths; the rename shows a reader the blob whole or absent.
async fn publish_verified_blob(paths: &DownloadComponentPaths) -> Result<(), DownloadError> {
    tokio::fs::rename(&paths.partial, &paths.blob)
        .await
        .map_err(download_io)?;
    sync_parent(&paths.blob).await
}

/// The integrity checkpoint at `path`, none if none is there or it does not read. It is a file of
/// the model store, read through the store ([`crate::store_fs::read_file`]): on a volume that sets
/// a replaced file aside, one a replacement's crash cut off is read as the version set aside. A
/// link, or anything larger than a checkpoint, is none.
async fn read_integrity_record(path: &Path) -> Option<DownloadIntegrityRecord> {
    let path = path.to_owned();
    let bytes = perchcore_service_utils::blocking::run(move || {
        crate::store_fs::read_file(&path, MAX_INTEGRITY_RECORD_BYTES)
    })
    .await
    .ok()??;
    serde_json::from_slice(&bytes).ok()
}

async fn regular_file_len(path: &Path) -> Option<u64> {
    let metadata = tokio::fs::symlink_metadata(path).await.ok()?;
    (metadata.is_file() && !metadata.file_type().is_symlink()).then_some(metadata.len())
}

/// Removes a component's in-progress partial file and integrity checkpoint. Published blobs
/// (`paths.blob`) are immutable and may be live-shared by other snapshots or active readers, so
/// downloads never unlink them.
async fn discard_component_files(paths: &DownloadComponentPaths) -> Result<(), DownloadError> {
    for path in [&paths.partial, &paths.checkpoint] {
        match tokio::fs::symlink_metadata(path).await {
            Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {
                remove_store_file(path).await.map_err(download_io)?;
            }
            // The store only ever writes regular files at these paths; anything
            // else is foreign and is preserved by rename instead of deleted.
            Ok(_) => quarantine(path).await?,
            // A checkpoint absent may still be set aside by a replacement a crash cut off,
            // which the store's sweep would put back: removing it takes that version along.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                remove_store_file(path).await.map_err(download_io)?;
            }
            Err(error) => return Err(download_io(error)),
        }
    }
    Ok(())
}

/// Remove a file of the model store, and what a replacement set aside of it, which the store's
/// sweep would otherwise put back ([seismic_io::remove_published]), on the blocking pool.
async fn remove_store_file(path: &Path) -> std::io::Result<()> {
    let path = path.to_owned();
    perchcore_service_utils::blocking::run(move || seismic_io::remove_published(&path)).await
}

/// Removes the partial file and checkpoint of every component whose blob is not complete. A
/// complete blob may already be published by another snapshot, so it is kept.
async fn discard_partial_components(repo_root: &Path, components: &[ModelComponent]) {
    let blobs = repo_root.join("blobs");
    for component in components {
        let paths = DownloadComponentPaths::new(&blobs, &blob_key(&component.content));
        if regular_file_len(&paths.blob).await.is_some() {
            continue;
        }
        for path in [&paths.partial, &paths.checkpoint] {
            // A regular file, or none, whose version a replacement set aside goes along.
            let removable = match tokio::fs::symlink_metadata(path).await {
                Ok(metadata) => metadata.is_file() && !metadata.file_type().is_symlink(),
                Err(error) => error.kind() == std::io::ErrorKind::NotFound,
            };
            if removable && let Err(error) = remove_store_file(path).await {
                tracing::warn!(path = %path.display(), %error, "cancelled download file was not removed");
            }
        }
    }
}

fn invalid_checkpoint(component: &ModelComponent) -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::Integrity,
        message: format!(
            "download integrity checkpoint does not match {}",
            component.path.display()
        ),
        retryable: true,
        resumable: false,
    }
}

fn source_stalled(stall_timeout: Duration) -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::Network,
        message: format!(
            "the model source sent no data for {} seconds",
            stall_timeout.as_secs()
        ),
        retryable: true,
        resumable: true,
    }
}

fn cancelled_error() -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::Cancelled,
        message: "download was cancelled".to_owned(),
        retryable: false,
        resumable: true,
    }
}

/// How a component's entry was published.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Published {
    /// A link to its blob, or already in place.
    Placed,
    /// Its blob moved into it, on a volume without hard links.
    Moved,
}

/// Publish `component`'s verified blob at its entry of `snapshot`, which is the snapshot
/// `published` or the stage renamed onto it: a link to the blob, or, on a volume without hard
/// links, the blob itself moved into the entry ([`crate::snapshot_blobs::relocate`]).
async fn publish_snapshot_link(
    repo_root: &Path,
    snapshot: &Path,
    published: &Path,
    component: &ModelComponent,
) -> Result<Published, DownloadError> {
    let destination = snapshot.join(&component.path);
    // A validated component path is relative, without `..`: its directories are the snapshot's.
    let mut current = snapshot.to_path_buf();
    for directory in component.path.parent().into_iter().flat_map(Path::components) {
        current.push(directory);
        ensure_owned_directory(&current).await?;
    }
    let blob = repo_root.join("blobs").join(blob_key(&component.content));
    let (repo_root, entry) = (repo_root.to_owned(), published.join(&component.path));
    perchcore_service_utils::blocking::run(move || -> Result<Published, DownloadError> {
        match destination.symlink_metadata() {
            Ok(_) => {
                let matching = same_file::is_same_file(&destination, &blob).unwrap_or(false)
                    || crate::snapshot_blobs::publishes(&repo_root, &blob, &destination);
                if matching {
                    return Ok(Published::Placed);
                }
                crate::store_fs::quarantine_sync(&destination).map_err(download_io)?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(download_io(error)),
        }
        let blob_metadata = blob.symlink_metadata().map_err(download_io)?;
        if !blob_metadata.is_file() || blob_metadata.file_type().is_symlink() {
            return Err(DownloadError {
                kind: DownloadErrorKind::FileSystem,
                message: format!("verified blob is not a regular file: {}", blob.display()),
                retryable: true,
                resumable: true,
            });
        }
        match link_entry(&blob, &destination) {
            Err(error) if crate::snapshot_blobs::links_unsupported(&error) => {
                crate::snapshot_blobs::relocate(&repo_root, &blob, &destination, &entry).map_err(download_io)?;
                Ok(Published::Moved)
            }
            linked => linked.map(|()| Published::Placed).map_err(download_io),
        }
    })
    .await
}

/// Link the snapshot entry at `destination` to the blob at `blob`: a relative symlink on Unix,
/// a hard link on Windows. A volume that supports neither (exFAT, FAT32) refuses it
/// ([`crate::snapshot_blobs::links_unsupported`]).
fn link_entry(blob: &Path, destination: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        let relative = pathdiff(blob, destination.parent().unwrap_or(Path::new(".")));
        std::os::unix::fs::symlink(relative, destination)
    }
    // Windows tools count each hard link as a file of its own, so a linked model looks twice its size.
    // Refusing to link makes the store keep the one copy in the snapshot entry, as it does on drives
    // without links (`snapshot_blobs::relocate`).
    #[cfg(not(unix))]
    {
        let _ = (blob, destination);
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

fn pathdiff(path: &Path, base: &Path) -> PathBuf {
    let path_components = path.components().collect::<Vec<_>>();
    let base_components = base.components().collect::<Vec<_>>();
    let shared = path_components
        .iter()
        .zip(&base_components)
        .take_while(|(left, right)| left == right)
        .count();
    let mut result = PathBuf::new();
    for _ in shared..base_components.len() {
        result.push("..");
    }
    for component in &path_components[shared..] {
        result.push(component.as_os_str());
    }
    result
}

async fn atomic_json(path: &Path, value: &impl serde::Serialize) -> Result<(), DownloadError> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|error| DownloadError {
        kind: DownloadErrorKind::Internal,
        message: error.to_string(),
        retryable: false,
        resumable: true,
    })?;
    let path = path.to_owned();
    perchcore_service_utils::blocking::run(move || crate::store_fs::publish_file(&path, &bytes))
        .await
        .map_err(download_io)
}

async fn sync_parent(path: &Path) -> Result<(), DownloadError> {
    let Some(parent) = path.parent() else {
        return Ok(());
    };
    sync_directory(parent).await
}

async fn sync_directories(directories: &std::collections::BTreeSet<PathBuf>) -> Result<(), DownloadError> {
    for directory in directories {
        sync_directory(directory).await?;
    }
    Ok(())
}

/// The largest file the volume of the model store at `root` holds, where it is smaller than a
/// model's files may be ([`seismic_io::largest_file`]).
fn largest_file(root: &Path) -> std::io::Result<Option<u64>> {
    seismic_io::largest_file(root)
}

/// Refuse a download of `components` into the model store at `root` before it starts when one of
/// them is larger than a file the store's volume holds: FAT32 keeps at most 4 GiB less a byte in
/// a file. A volume whose kind cannot be read refuses nothing.
async fn ensure_files_fit(root: &Path, components: &[ModelComponent]) -> Result<(), DownloadError> {
    let probed = root.to_owned();
    let largest = match perchcore_service_utils::blocking::run(move || largest_file(&probed)).await {
        Ok(largest) => largest,
        Err(error) => {
            tracing::warn!(root = %root.display(), %error, "the model store's file system is not known");
            None
        }
    };
    let Some(largest) = largest else {
        return Ok(());
    };
    match components.iter().find(|component| component.size_bytes > largest) {
        None => Ok(()),
        // Shown as it is written (`DownloadFailure::Internal`): no other failure says why.
        Some(component) => Err(DownloadError {
            kind: DownloadErrorKind::InvalidRequest,
            message: format!(
                "{} is {:.1} GiB, but the model folder {} is on a FAT32 drive, which can't hold a file over 4 GiB. Choose a model folder on an exFAT, NTFS, APFS or ext4 drive.",
                component.path.display(),
                component.size_bytes as f64 / f64::from(1_u32 << 30),
                root.display(),
            ),
            retryable: false,
            resumable: false,
        }),
    }
}

async fn sync_directory(path: &Path) -> Result<(), DownloadError> {
    #[cfg(unix)]
    {
        let directory = tokio::fs::File::open(path).await.map_err(download_io)?;
        directory.sync_all().await.map_err(download_io)?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

async fn resumable_bytes(repo_root: &Path, components: &[ModelComponent]) -> u64 {
    let mut total = 0_u64;
    for component in components {
        total = total.saturating_add(component_partial_len(repo_root, component).await);
    }
    total
}

async fn component_partial_len(repo_root: &Path, component: &ModelComponent) -> u64 {
    let paths =
        DownloadComponentPaths::new(&repo_root.join("blobs"), &blob_key(&component.content));
    recoverable_download_bytes(&paths, &component.content, component.size_bytes).await
}

async fn recoverable_download_bytes(
    paths: &DownloadComponentPaths,
    content: &ContentIdentity,
    expected_size: u64,
) -> u64 {
    if regular_file_len(&paths.blob).await == Some(expected_size)
        && read_integrity_record(&paths.checkpoint)
            .await
            .and_then(|record| record.restore(content, expected_size))
            .is_some_and(|integrity| integrity.bytes == expected_size)
    {
        return expected_size;
    }
    let Some(partial_len) = regular_file_len(&paths.partial).await else {
        // A whole blob without a checkpoint (put there by the app) takes no more space; the
        // download checks its contents before using it.
        return if regular_file_len(&paths.blob).await == Some(expected_size) { expected_size } else { 0 };
    };
    read_integrity_record(&paths.checkpoint)
        .await
        .and_then(|record| record.restore(content, expected_size))
        .map(|integrity| integrity.bytes)
        .filter(|completed| *completed <= partial_len)
        .unwrap_or(0)
}

/// Set what is at `path` aside, for the store's sweep ([`crate::store_fs::quarantine`]).
async fn quarantine(path: &Path) -> Result<(), DownloadError> {
    crate::store_fs::quarantine(path).await.map_err(download_io)
}

/// Best-effort open-time OS file-cache bypass so multi-GiB model downloads,
/// copies, and integrity checks never flood XNU's Unified Buffer Cache.
fn configure_uncached_file(file: &File, path: &Path) {
    if let Err(error) = seismic_io::bypass_file_cache(file) {
        tracing::warn!(
            path = %path.display(),
            %error,
            "failed to bypass OS file cache for model transfer; continuing cached"
        );
    }
}

/// Opens `path` for bulk sequential reads (integrity verification or local
/// copy) with OS file-cache bypass enabled where supported.
async fn open_uncached_read(path: &Path) -> Result<tokio::fs::File, DownloadError> {
    let owned = path.to_owned();
    let file = perchcore_service_utils::blocking::run(move || -> std::io::Result<File> {
        let file = File::open(&owned)?;
        configure_uncached_file(&file, &owned);
        Ok(file)
    })
    .await
    .map_err(download_io)?;
    Ok(tokio::fs::File::from_std(file))
}

/// Best-effort post-I/O page-cache eviction on platforms that do not bypass
/// the file cache at open time (Linux `POSIX_FADV_DONTNEED`).
async fn release_cached_range(file: &tokio::fs::File, start: u64, end: Option<u64>) {
    if !seismic_io::STREAM_CACHE_NEEDS_RELEASE {
        return;
    }
    let Ok(cloned) = file.try_clone().await else {
        return;
    };
    let std_file = cloned.into_std().await;
    perchcore_service_utils::blocking::run(move || {
        let _ = seismic_io::release_file_cache(&std_file, start, end);
    })
    .await;
}

fn open_partial(path: &Path) -> Result<File, DownloadError> {
    if path
        .symlink_metadata()
        .is_ok_and(|metadata| metadata.file_type().is_symlink())
    {
        return Err(DownloadError {
            kind: DownloadErrorKind::FileSystem,
            message: format!("partial path is a symlink: {}", path.display()),
            retryable: false,
            resumable: false,
        });
    }
    let file = Privacy::Owner
        .options()
        .create(true)
        .read(true)
        .write(true)
        .open(path)
        .map_err(download_io)?;
    configure_uncached_file(&file, path);
    Ok(file)
}

/// Whether a newer operation has taken over this inventory entry, so a settling operation must
/// leave it alone.
fn downloading_by_another(availability: &ModelAvailability, operation_id: &str) -> bool {
    matches!(
        availability,
        ModelAvailability::Downloading { operation_id: current, .. } if current != operation_id
    )
}

fn package_download_key(package: &ModelPackage) -> String {
    let bytes = serde_json::to_vec(package).expect("validated model packages serialize");
    format!("{:x}", Sha256::digest(bytes))
}

pub(crate) fn blob_key(content: &ContentIdentity) -> String {
    match content {
        ContentIdentity::Sha256 { value } => format!("lfs-sha256-{value}"),
        ContentIdentity::Xet { value } => format!("xet-{value}"),
        ContentIdentity::GitOid { value } => format!("git-oid-{value}"),
        ContentIdentity::FileIdentity { value } => format!("file-{value}"),
        ContentIdentity::Unknown => "unknown".to_owned(),
    }
}

fn random_id(prefix: &str) -> Result<String, InventoryError> {
    let mut bytes = [0_u8; 16];
    fill(&mut bytes).map_err(|error| InventoryError::Internal(error.to_string()))?;
    Ok(format!(
        "{prefix}_{}",
        bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    ))
}

fn inventory_download_error(error: InventoryError) -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::Internal,
        message: error.to_string(),
        retryable: false,
        resumable: true,
    }
}

/// A configured Hub credential is presented first. Hugging Face rejects an expired or revoked token
/// outright, even for public repositories, so a rejected credential falls back to anonymous access
/// rather than making every public package unavailable. Also returns whether the resolution that
/// succeeded presented the credential.
async fn resolve_with_credential_fallback<T, F, Fut>(
    credential: Option<HubCredential>,
    anonymous: &hf_hub::HFClient,
    resolve: F,
) -> Result<(T, bool), DownloadError>
where
    F: Fn(hf_hub::HFClient, Option<String>) -> Fut,
    Fut: std::future::Future<Output = Result<T, DownloadError>>,
{
    let Some(credential) = credential else {
        return resolve(anonymous.clone(), None)
            .await
            .map(|resolved| (resolved, false));
    };
    match resolve(credential.client, Some(credential.token)).await {
        Ok(resolved) => Ok((resolved, true)),
        Err(error) if matches!(error.kind, DownloadErrorKind::CredentialRejected) => {
            tracing::warn!(
                reason = %error,
                "Hugging Face rejected the configured token; retrying anonymously"
            );
            resolve(anonymous.clone(), None)
                .await
                .map(|resolved| (resolved, false))
        }
        Err(error) => Err(error.presented_credential(true)),
    }
}

/// A repository revision as the Hub reports it: the commit it resolves to and the content of each
/// file there, the LFS SHA-256 where the file is stored in LFS.
pub(crate) struct HubRevisionFiles {
    pub(crate) commit: String,
    pub(crate) files: std::collections::BTreeMap<String, HubFileContent>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HubFileContent {
    pub(crate) size: Option<u64>,
    pub(crate) sha256: Option<String>,
}

impl ManagedModelStore {
    /// Reads `revision` of `repository` through the same metadata request as acquisition, with
    /// the configured Hub credential when there is one and anonymously when the Hub rejects it.
    pub(crate) async fn hub_revision_files(
        &self,
        repository: &str,
        revision: &str,
    ) -> Result<HubRevisionFiles, String> {
        let (api, _) = resolve_with_credential_fallback(
            self.hub_credential(),
            &self.client,
            |client, token| async move {
                hub_api_metadata(&client, token.as_deref(), repository, revision).await
            },
        )
        .await
        .map_err(|error| error.to_string())?;
        let commit = api
            .sha
            .filter(|commit| is_immutable_commit(commit))
            .ok_or_else(|| {
                format!("Hugging Face did not resolve {repository}@{revision} to a commit")
            })?;
        let files = api
            .siblings
            .into_iter()
            .map(|sibling| {
                let content = match sibling.lfs {
                    Some(lfs) => HubFileContent {
                        size: Some(lfs.size),
                        sha256: Some(lfs.sha256.to_ascii_lowercase()),
                    },
                    None => HubFileContent {
                        size: sibling.size,
                        sha256: None,
                    },
                };
                (sibling.rfilename, content)
            })
            .collect();
        Ok(HubRevisionFiles { commit, files })
    }
}

/// `resolve_package_once`, retried like a component's transfer while its failure is retryable: a
/// connection dropped while the Hub resolves the revision would otherwise fail the download at once.
fn resolve_package<'a>(
    client: &'a hf_hub::HFClient,
    token: Option<&'a str>,
    owner: &'a str,
    name: &'a str,
    repository: &'a str,
    revision: &'a str,
    components: &'a [ModelComponent],
    control: &'a TransferControl,
) -> BoxFuture<'a, Result<(hf_hub::HFRepository<hf_hub::RepoTypeModel>, String), DownloadError>> {
    Box::pin(async move {
        for attempt in 0..MAX_ATTEMPTS {
            match resolve_package_once(
                client, token, owner, name, repository, revision, components, control,
            )
            .await
            {
                Err(error) if error.retryable() && attempt + 1 < MAX_ATTEMPTS => {
                    tracing::warn!(
                        repository,
                        revision,
                        attempt = attempt + 1,
                        error = %error,
                        "resolving the model's revision failed; retrying"
                    );
                    control
                        .backoff(Duration::from_secs(1_u64 << attempt.min(4)))
                        .await?;
                }
                result => return result,
            }
        }
        unreachable!("bounded retry loop returns on its final attempt")
    })
}

async fn resolve_package_once(
    client: &hf_hub::HFClient,
    token: Option<&str>,
    owner: &str,
    name: &str,
    repository: &str,
    revision: &str,
    components: &[ModelComponent],
    control: &TransferControl,
) -> Result<(hf_hub::HFRepository<hf_hub::RepoTypeModel>, String), DownloadError> {
    let repo = client.model(owner.to_owned(), name.to_owned());
    let pinned = resolve_download_revision(
        client, token, &repo, repository, revision, components, None, control,
    )
    .await;
    let commit = match pinned {
        Ok(resolved) => resolved,
        Err(error) if missing_upstream_content(&error) => {
            let resolved = resolve_download_revision(
                client,
                token,
                &repo,
                repository,
                "main",
                components,
                Some(revision),
                control,
            )
            .await?;
            tracing::info!(
                repository,
                pinned_revision = revision,
                resolved_revision = resolved,
                "using content-equivalent current revision for model acquisition"
            );
            resolved
        }
        Err(error) => return Err(error),
    };
    Ok((repo, commit))
}

fn missing_upstream_content(error: &DownloadError) -> bool {
    matches!(error.kind, DownloadErrorKind::MissingSource)
}

async fn resolve_download_revision(
    client: &hf_hub::HFClient,
    token: Option<&str>,
    repo: &hf_hub::HFRepository<hf_hub::RepoTypeModel>,
    repository: &str,
    revision: &str,
    components: &[ModelComponent],
    equivalent_to_revision: Option<&str>,
    control: &TransferControl,
) -> Result<String, DownloadError> {
    let api = match control
        .source_wait(hub_api_metadata(client, token, repository, revision))
        .await
        .and_then(|api| api)
    {
        Ok(api) => api,
        Err(error) if equivalent_to_revision.is_some() && missing_upstream_content(&error) => {
            let pinned = equivalent_to_revision.expect("checked equivalent package");
            return Err(package_unavailable(
                repository,
                pinned,
                None,
                None,
                "current main is unavailable",
            ));
        }
        Err(error) => return Err(error),
    };
    let commit = api.sha.clone().ok_or_else(|| DownloadError {
        kind: DownloadErrorKind::Network,
        message: "Hugging Face repository response did not include a commit".to_owned(),
        retryable: true,
        resumable: false,
    })?;
    if revision == "main" {
        if !is_immutable_commit(&commit) {
            return Err(DownloadError {
                kind: DownloadErrorKind::Network,
                message: "Hugging Face main did not resolve to an immutable commit".to_owned(),
                retryable: true,
                resumable: false,
            });
        }
    } else {
        require_requested_revision(revision, Some(&commit)).map_err(|message| DownloadError {
            kind: DownloadErrorKind::SourceUnavailable,
            message,
            retryable: false,
            resumable: false,
        })?;
    }

    for component in components {
        let metadata = match control
            .source_wait(resolve_remote_metadata(
                repo,
                &api,
                &commit,
                &component.path,
            ))
            .await
            .and_then(|metadata| metadata)
        {
            Ok(metadata) => metadata,
            Err(error) if equivalent_to_revision.is_some() && missing_upstream_content(&error) => {
                let pinned = equivalent_to_revision.expect("checked equivalent package");
                return Err(package_unavailable(
                    repository,
                    pinned,
                    Some(&commit),
                    Some(&component.path),
                    "required file is absent from current main",
                ));
            }
            Err(error) => return Err(error),
        };
        if metadata.size == 0 {
            return Err(DownloadError {
                kind: DownloadErrorKind::SourceUnavailable,
                message: format!(
                    "Hugging Face did not report a non-zero size for {}",
                    component.path.display()
                ),
                retryable: false,
                resumable: false,
            });
        }
        if let Some(pinned) = equivalent_to_revision {
            validate_equivalent_file(repository, pinned, &commit, component, &metadata)?;
        }
    }
    Ok(commit)
}

fn is_immutable_commit(value: &str) -> bool {
    (40..=64).contains(&value.len())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_equivalent_file(
    repository: &str,
    pinned: &str,
    observed: &str,
    expected: &ModelComponent,
    metadata: &ResolvedRemoteMetadata,
) -> Result<(), DownloadError> {
    if metadata.size != expected.size_bytes {
        return Err(package_unavailable(
            repository,
            pinned,
            Some(observed),
            Some(&expected.path),
            "current main reports a different file size",
        ));
    }
    if metadata
        .sha256
        .as_deref()
        .is_none_or(|digest| match &expected.content {
            ContentIdentity::Sha256 { value } => !digest.eq_ignore_ascii_case(value),
            _ => true,
        })
    {
        return Err(package_unavailable(
            repository,
            pinned,
            Some(observed),
            Some(&expected.path),
            "current main reports different file content",
        ));
    }
    Ok(())
}

fn package_unavailable(
    repository: &str,
    pinned: &str,
    observed: Option<&str>,
    path: Option<&Path>,
    reason: &'static str,
) -> DownloadError {
    tracing::warn!(
        repository,
        pinned_revision = pinned,
        observed_revision = observed.unwrap_or("unresolved"),
        path = %path.map_or_else(|| "unknown".to_owned(), |path| path.display().to_string()),
        reason,
        "pinned model package is unavailable and current main is not equivalent"
    );
    DownloadError {
        kind: DownloadErrorKind::SourceUnavailable,
        message: match path {
            Some(path) => format!(
                "the publisher no longer provides the catalog package at {}: {reason}",
                path.display()
            ),
            None => format!("the publisher no longer provides the catalog package: {reason}"),
        },
        retryable: true,
        resumable: false,
    }
}

async fn hub_api_metadata(
    client: &hf_hub::HFClient,
    token: Option<&str>,
    repository: &str,
    revision: &str,
) -> Result<HubApiModel, DownloadError> {
    let url =
        revision_metadata_url(client.endpoint(), repository, revision).map_err(|message| {
            DownloadError {
                kind: DownloadErrorKind::InvalidRequest,
                message,
                retryable: false,
                resumable: false,
            }
        })?;
    let http = crate::inventory::build_metadata_http_client().map_err(download_io)?;
    let mut request = http.get(url).query(&[("blobs", "true")]);
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    let response = request.send().await.map_err(reqwest_download_error)?;
    let status = response.status();
    if status == reqwest::StatusCode::PROXY_AUTHENTICATION_REQUIRED {
        return Err(DownloadError {
            kind: DownloadErrorKind::ProxyAuthenticationRequired,
            message: PROXY_AUTH_REQUIRED_MESSAGE.to_owned(),
            retryable: false,
            resumable: false,
        });
    }
    if status == reqwest::StatusCode::UNAUTHORIZED {
        return Err(DownloadError {
            kind: DownloadErrorKind::CredentialRejected,
            message: format!("Hugging Face repository metadata returned HTTP {status}"),
            retryable: false,
            resumable: false,
        });
    }
    if let Some(refusal) = classify_hub_response_refusal(&response, token.is_some()) {
        return Err(download_refusal_error(
            refusal,
            format!("Hugging Face repository metadata returned HTTP {status}"),
        ));
    }
    if !status.is_success() {
        let retryable = status.as_u16() == 429 || status.is_server_error();
        return Err(DownloadError {
            kind: match status.as_u16() {
                404 => DownloadErrorKind::MissingSource,
                _ if retryable => DownloadErrorKind::Network,
                _ => DownloadErrorKind::InvalidRequest,
            },
            message: format!("Hugging Face repository metadata returned HTTP {status}"),
            retryable,
            resumable: false,
        });
    }
    response.json().await.map_err(reqwest_download_error)
}

fn download_refusal_error(refusal: HubAccessRefusal, default_message: String) -> DownloadError {
    let (kind, message) = match refusal {
        HubAccessRefusal::SignInRequired => (
            DownloadErrorKind::GatedAccessDenied {
                credentialed: false,
            },
            default_message,
        ),
        HubAccessRefusal::TermsRequired => (
            DownloadErrorKind::GatedAccessDenied { credentialed: true },
            default_message,
        ),
        HubAccessRefusal::Forbidden { reason } => {
            let message = hub_forbidden_message(reason.as_deref());
            (DownloadErrorKind::SourceAccessRefused { reason }, message)
        }
    };
    DownloadError {
        kind,
        message,
        retryable: false,
        resumable: false,
    }
}

async fn resolve_remote_metadata(
    repo: &hf_hub::HFRepository<hf_hub::RepoTypeModel>,
    api: &HubApiModel,
    commit: &str,
    path: &Path,
) -> Result<ResolvedRemoteMetadata, DownloadError> {
    let filename = path.to_string_lossy().into_owned();
    match repo
        .get_file_metadata()
        .filepath(filename.clone())
        .revision(commit)
        .send()
        .await
    {
        Ok(metadata) => {
            if metadata.commit_hash != commit {
                return Err(DownloadError {
                    kind: DownloadErrorKind::SourceUnavailable,
                    message: format!("{} resolved outside pinned commit", path.display()),
                    retryable: true,
                    resumable: false,
                });
            }
            let sha256 = (metadata.etag.len() == 64
                && metadata.etag.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .then(|| metadata.etag.to_ascii_lowercase())
            .or_else(|| {
                api.siblings
                    .iter()
                    .find(|sibling| sibling.rfilename == filename)
                    .and_then(|sibling| sibling.lfs.as_ref())
                    .map(|lfs| lfs.sha256.to_ascii_lowercase())
            });
            Ok(ResolvedRemoteMetadata {
                size: metadata.file_size,
                sha256,
            })
        }
        // hf-hub 1.0 follows the HEAD redirect before reading resolver headers. The repository
        // API with `blobs=true` is the narrow fallback when those headers are lost at the CDN.
        Err(HFError::MalformedResponse { .. }) => {
            let sibling = api
                .siblings
                .iter()
                .find(|candidate| candidate.rfilename == filename)
                .ok_or_else(|| DownloadError {
                    kind: DownloadErrorKind::MissingSource,
                    message: format!("Hugging Face repository has no {}", path.display()),
                    retryable: false,
                    resumable: false,
                })?;
            let (size, sha256) = match sibling.lfs.as_ref() {
                Some(lfs) => (lfs.size, Some(lfs.sha256.to_ascii_lowercase())),
                None => (sibling.size.unwrap_or(0), None),
            };
            Ok(ResolvedRemoteMetadata { size, sha256 })
        }
        Err(error) => Err(map_hf_error(error)),
    }
}

fn reqwest_download_error(error: reqwest::Error) -> DownloadError {
    if is_proxy_auth_reqwest_error(&error) {
        return DownloadError {
            kind: DownloadErrorKind::ProxyAuthenticationRequired,
            message: format!("{PROXY_AUTH_REQUIRED_MESSAGE} ({})", error_chain(&error)),
            retryable: false,
            resumable: false,
        };
    }
    DownloadError {
        kind: DownloadErrorKind::Network,
        message: error_chain(&error),
        retryable: error.is_timeout() || error.is_connect() || error.is_request(),
        resumable: false,
    }
}

fn map_hf_error(error: HFError) -> DownloadError {
    if is_proxy_auth_error(&error)
        || matches!(
            &error,
            HFError::Http { context }
                if context.status == reqwest::StatusCode::PROXY_AUTHENTICATION_REQUIRED
        )
    {
        return DownloadError {
            kind: DownloadErrorKind::ProxyAuthenticationRequired,
            message: format!("{PROXY_AUTH_REQUIRED_MESSAGE} ({})", error_chain(&error)),
            retryable: false,
            resumable: false,
        };
    }
    let (kind, retryable) = match &error {
        HFError::AuthRequired { .. } => (DownloadErrorKind::CredentialRejected, false),
        HFError::Forbidden { context } => {
            let kind = match classify_hub_access_refusal(
                context.status,
                context.error_code.as_deref(),
                context.server_message.as_deref(),
                false,
            ) {
                Some(HubAccessRefusal::SignInRequired) => DownloadErrorKind::GatedAccessDenied {
                    credentialed: false,
                },
                Some(HubAccessRefusal::TermsRequired) => DownloadErrorKind::GatedAccessDenied {
                    credentialed: true,
                },
                Some(HubAccessRefusal::Forbidden { reason }) => {
                    DownloadErrorKind::SourceAccessRefused { reason }
                }
                None => DownloadErrorKind::SourceAccessRefused { reason: None },
            };
            (kind, false)
        }
        HFError::RepoNotFound { .. }
        | HFError::RevisionNotFound { .. }
        | HFError::EntryNotFound { .. } => (DownloadErrorKind::MissingSource, false),
        HFError::RateLimited { .. } | HFError::Request { .. } | HFError::Xet { .. } => {
            (DownloadErrorKind::Network, true)
        }
        HFError::Http { context } => {
            let retryable = context.status.as_u16() == 408 || context.status.is_server_error();
            (
                if retryable {
                    DownloadErrorKind::Network
                } else {
                    DownloadErrorKind::SourceUnavailable
                },
                retryable,
            )
        }
        HFError::Io(_) => (DownloadErrorKind::FileSystem, true),
        HFError::MalformedResponse { .. } => (DownloadErrorKind::Network, true),
        _ => (DownloadErrorKind::SourceUnavailable, false),
    };
    DownloadError {
        kind,
        message: error_chain(&error),
        retryable,
        resumable: retryable,
    }
}

fn download_io(error: impl std::fmt::Display) -> DownloadError {
    DownloadError {
        kind: DownloadErrorKind::FileSystem,
        message: error.to_string(),
        retryable: true,
        resumable: true,
    }
}

fn watch_stream(receiver: watch::Receiver<ModelDownloadEvent>) -> DownloadEventStream {
    stream::unfold(
        (receiver, false, false),
        |(mut receiver, started, terminal)| async move {
            if terminal {
                return None;
            }
            if started && receiver.changed().await.is_err() {
                return None;
            }
            let event = receiver.borrow_and_update().clone();
            let terminal = matches!(
                event,
                ModelDownloadEvent::Ready { .. }
                    | ModelDownloadEvent::Cancelled { .. }
                    | ModelDownloadEvent::Failed { .. }
            );
            Some((event, (receiver, true, terminal)))
        },
    )
    .boxed()
}

fn current_model_id(
    event: &ModelDownloadEvent,
) -> Option<perchcore_service_contracts::InventoryEntryId> {
    match event {
        ModelDownloadEvent::CheckingSpace { model_id, .. }
        | ModelDownloadEvent::Progress { model_id, .. } => Some(model_id.clone()),
        ModelDownloadEvent::Ready { model, .. } => Some(model.id.clone()),
        ModelDownloadEvent::Cancelled { model_id, .. } => model_id.clone(),
        ModelDownloadEvent::Failed { model_id, .. } => model_id.clone(),
        ModelDownloadEvent::Resolving { .. } => None,
    }
}

fn progress_totals(event: &ModelDownloadEvent) -> (u64, u64) {
    match event {
        ModelDownloadEvent::CheckingSpace {
            completed_bytes,
            total_bytes,
            ..
        }
        | ModelDownloadEvent::Progress {
            completed_bytes,
            total_bytes,
            ..
        }
        | ModelDownloadEvent::Failed {
            completed_bytes,
            total_bytes,
            ..
        }
        | ModelDownloadEvent::Cancelled {
            completed_bytes,
            total_bytes,
            ..
        } => (*completed_bytes, *total_bytes),
        ModelDownloadEvent::Ready { model, .. } => {
            let total = model
                .location
                .components()
                .iter()
                .map(|item| item.size_bytes)
                .fold(0_u64, u64::saturating_add);
            (total, total)
        }
        ModelDownloadEvent::Resolving { .. } => (0, 0),
    }
}
