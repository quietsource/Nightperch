//! Updates for models added from Hugging Face. An added model is pinned to a repository commit;
//! it has an update when the repository's `main` has moved to a commit where its target file is
//! still present with other content. Checks run in the background, each result is kept for
//! [`CHECK_INTERVAL`], and a check that cannot reach the Hub keeps the last result and says
//! nothing. Once an update has landed and the configuration pins its commit, PerchCore's copy at
//! the commit it replaced is removed.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use perchcore_service_contracts::{InventoryError, ModelSource};
use perchcore_service_contracts::models::{
    AddedModel, HuggingFaceArtifactSelector, HuggingFaceRepositoryId, LoadedPackages, LocalModel,
    LocalModelOrigin, ModelFileRole, ModelPackageId, ModelPackageInstallationOrigin,
    ModelPackageSource, PackageValidation, PackageRemover,
};
use tokio::sync::Notify;

use crate::download::HubFileContent;
use crate::inventory::{InstalledPackageSnapshot, ManagedModelStore};
use crate::model_domains::ModelDomainResolver;

pub(crate) const CHECK_INTERVAL: Duration = Duration::from_secs(6 * 60 * 60);
const RETRY_INTERVAL: Duration = Duration::from_secs(30 * 60);
const SWEEP_INTERVAL: Duration = Duration::from_secs(10 * 60);
const CHECK_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct UpstreamKey {
    repository: String,
    commit: String,
    target: Vec<String>,
}

impl UpstreamKey {
    fn of(added: &AddedModel) -> Self {
        Self {
            repository: added.repository.as_str().to_owned(),
            commit: added.revision.clone(),
            target: crate::candidate_files::split_set(added.path.as_str()),
        }
    }
}

struct UpstreamEntry {
    next_check: Instant,
    update_commit: Option<String>,
    confirmed: bool,
}

/// The last upstream check of each added model, by repository, pinned commit and target.
pub(crate) struct UpstreamUpdates {
    entries: Mutex<BTreeMap<UpstreamKey, UpstreamEntry>>,
    wake: Arc<Notify>,
}

impl UpstreamUpdates {
    pub(crate) fn new() -> Self {
        Self {
            entries: Mutex::new(BTreeMap::new()),
            wake: Arc::new(Notify::new()),
        }
    }

    /// Asks the background task to check due added models and remove replaced copies now.
    pub(crate) fn wake(&self) {
        self.wake.notify_one();
    }

    /// Sets each added model's `update_commit` from the last check of it.
    pub(crate) fn annotate<'a>(
        &self,
        models: impl IntoIterator<Item = &'a mut LocalModel>,
        added: &[AddedModel],
    ) {
        let Ok(entries) = self.entries.lock() else {
            return;
        };
        for model in models {
            let LocalModelOrigin::Added { repository, commit } = &model.origin else {
                continue;
            };
            model.update_commit = added
                .iter()
                .find(|added| added.model_id() == model.model_id)
                .map(UpstreamKey::of)
                .or_else(|| {
                    let perchcore_service_contracts::models::ParsedModelId::HuggingFace {
                        artifact_selector,
                        ..
                    } = model.model_id.parsed()
                    else {
                        return None;
                    };
                    Some(UpstreamKey {
                        repository: repository.as_str().to_owned(),
                        commit: commit.clone(),
                        target: crate::candidate_files::split_set(artifact_selector.as_str()),
                    })
                })
                .and_then(|key| entries.get(&key))
                .and_then(|entry| entry.update_commit.clone());
        }
    }

    /// Checks every added model whose last result is missing or due, and forgets the ones no
    /// longer added. Returns whether any model's update changed.
    pub(crate) async fn check_due(&self, store: &ManagedModelStore, added: &[AddedModel]) -> bool {
        let keys = added.iter().map(UpstreamKey::of).collect::<BTreeSet<_>>();
        let due = {
            let Ok(mut entries) = self.entries.lock() else {
                return false;
            };
            entries.retain(|key, _| keys.contains(key));
            let now = Instant::now();
            keys.into_iter()
                .filter(|key| entries.get(key).is_none_or(|entry| entry.next_check <= now))
                .collect::<Vec<_>>()
        };
        let mut changed = false;
        for key in due {
            let checked = tokio::time::timeout(
                CHECK_TIMEOUT,
                upstream_update(store, &key.repository, &key.commit, &key.target),
            )
            .await
            .unwrap_or_else(|_| Err("the Hugging Face check timed out".to_owned()));
            let Ok(mut entries) = self.entries.lock() else {
                return changed;
            };
            let previous = entries
                .get(&key)
                .and_then(|entry| entry.update_commit.clone());
            let confirmed_before = entries.get(&key).is_some_and(|entry| entry.confirmed);
            let (next_check, update_commit, confirmed) = match checked {
                Ok(update_commit) => (Instant::now() + CHECK_INTERVAL, update_commit, true),
                Err(error) => {
                    tracing::debug!(repository = %key.repository, %error, "upstream update check skipped");
                    (
                        Instant::now() + RETRY_INTERVAL,
                        previous.clone(),
                        confirmed_before,
                    )
                }
            };
            changed |= update_commit != previous;
            entries.insert(
                key,
                UpstreamEntry {
                    next_check,
                    update_commit,
                    confirmed,
                },
            );
        }
        changed
    }

    /// For an added model whose repository has been reached at least once, the newer commit an
    /// update may be fetching, if any; nothing while it never has.
    fn confirmed_update(&self, added: &AddedModel) -> Option<Option<String>> {
        let entries = self.entries.lock().ok()?;
        let entry = entries.get(&UpstreamKey::of(added))?;
        entry.confirmed.then(|| entry.update_commit.clone())
    }
}

/// The commit `main` has moved to when the target of a model pinned at `commit` has other content
/// there. A target file that `main` no longer has is no update: the model cannot follow it.
pub(crate) async fn upstream_update(
    store: &ManagedModelStore,
    repository: &str,
    commit: &str,
    target: &[String],
) -> Result<Option<String>, String> {
    let current = store.hub_revision_files(repository, "main").await?;
    if current.commit == commit {
        return Ok(None);
    }
    let pinned = store.hub_revision_files(repository, commit).await?;
    Ok(target_changed(&pinned.files, &current.files, target).then_some(current.commit))
}

fn target_changed(
    pinned: &BTreeMap<String, HubFileContent>,
    current: &BTreeMap<String, HubFileContent>,
    target: &[String],
) -> bool {
    !target.is_empty()
        && target.iter().all(|path| current.contains_key(path))
        && target
            .iter()
            .any(|path| pinned.get(path) != current.get(path))
}

/// PerchCore's copies of added targets at a commit the configuration no longer pins, once the
/// copy at the pinned commit is installed and valid: the copies an update replaced. `known` gives
/// an added model's update commit as the Hub last confirmed it; a copy at that commit is an update
/// still waiting to be pinned and stays, and nothing is removed for a model the Hub has not
/// confirmed since the service started.
pub(crate) fn replaced_added_packages(
    snapshot: &InstalledPackageSnapshot,
    added: &[AddedModel],
    known: impl Fn(&AddedModel) -> Option<Option<String>>,
) -> Vec<ModelPackageId> {
    fn managed_target(
        record: &crate::inventory::InstalledPackageRecord,
    ) -> Option<(&str, &str, &Path)> {
        if record.installed.origin != ModelPackageInstallationOrigin::PerchCore {
            return None;
        }
        let ModelSource::HuggingFace {
            repository, commit, ..
        } = &record.model.source
        else {
            return None;
        };
        let primary = record
            .installed
            .package
            .files
            .iter()
            .filter(|file| file.role == ModelFileRole::Weights)
            .min_by(|left, right| left.path.cmp(&right.path))?;
        Some((repository.as_str(), commit.as_str(), primary.path.as_path()))
    }
    let mut kept = BTreeMap::<(&str, &Path), (&str, Option<String>)>::new();
    for added in added {
        let Some(update) = known(added) else {
            continue;
        };
        kept.insert(
            (added.repository.as_str(), Path::new(added.path.as_str())),
            (added.revision.as_str(), update),
        );
    }
    let landed = snapshot
        .records
        .values()
        .filter(|record| matches!(record.installed.validation, PackageValidation::Valid))
        .filter_map(managed_target)
        .filter(|(repository, commit, path)| {
            kept.get(&(*repository, *path))
                .is_some_and(|(pinned, _)| pinned == commit)
        })
        .map(|(repository, _, path)| (repository, path))
        .collect::<BTreeSet<_>>();
    snapshot
        .records
        .values()
        .filter(|record| {
            managed_target(record).is_some_and(|(repository, commit, path)| {
                landed.contains(&(repository, path))
                    && kept
                        .get(&(repository, path))
                        .is_some_and(|(pinned, update)| {
                            *pinned != commit && update.as_deref() != Some(commit)
                        })
            })
        })
        .map(|record| record.installed.package.id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

impl ModelDomainResolver {
    /// The commit an added model's update fetches: the one the last check confirmed, or, before
    /// any check has reached the Hub (just after a restart), the one the Hub reports now.
    pub async fn added_model_update(
        &self,
        added: &AddedModel,
    ) -> Result<Option<String>, InventoryError> {
        match self.upstream.confirmed_update(added) {
            Some(update) => Ok(update),
            None => upstream_update(
                &self.inventory,
                added.repository.as_str(),
                &added.revision,
                &UpstreamKey::of(added).target,
            )
            .await
            .map_err(InventoryError::Upstream),
        }
    }
}

/// Effective added models: explicit `configuration.added` plus any valid PerchCore-owned
/// Hugging Face target models already present in `~/.perchcore/models/hub` (e.g. upgraded from
/// v0.3.14 before catalog removal).
fn effective_added_models(
    configured: &[AddedModel],
    snapshot: &InstalledPackageSnapshot,
    architectures: &crate::candidate_files::RecognizedArchitectures,
) -> Vec<AddedModel> {
    let mut added = configured.to_vec();
    let mut seen = configured
        .iter()
        .map(AddedModel::model_id)
        .collect::<BTreeSet<_>>();
    for record in snapshot.records.values() {
        if record.installed.origin != ModelPackageInstallationOrigin::PerchCore
            || record.installed.validation != PackageValidation::Valid
        {
            continue;
        }
        let ModelPackageSource::HuggingFace {
            repository,
            revision,
        } = &record.installed.package.source
        else {
            continue;
        };
        let Some(primary) = record.installed.package.primary_weights() else {
            continue;
        };
        if !record
            .primary
            .as_ref()
            .is_some_and(|p| matches!(p.role(architectures), crate::gguf::GgufRole::Model { .. }))
        {
            continue;
        }
        let (Ok(repo_id), Ok(selector)) = (
            HuggingFaceRepositoryId::new(repository.clone()),
            HuggingFaceArtifactSelector::new(primary.path.to_string_lossy().into_owned()),
        ) else {
            continue;
        };
        let candidate = AddedModel {
            repository: repo_id,
            path: selector,
            revision: revision.clone(),
            projector: record
                .installed
                .package
                .files
                .iter()
                .find(|f| f.role == ModelFileRole::Projector)
                .map(|f| f.path.to_string_lossy().into_owned()),
        };
        if seen.insert(candidate.model_id()) {
            added.push(candidate);
        }
    }
    added
}

/// Runs the checks and the removal of replaced copies in the background for as long as the
/// resolver lives: after every configuration or inventory change, and every few minutes so a
/// result is renewed once it is due. `remover` removes them, as it does every package.
pub(crate) fn start(resolver: &Arc<ModelDomainResolver>, remover: Arc<dyn PackageRemover>) {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return;
    };
    let wake = Arc::clone(&resolver.upstream.wake);
    let resolver = Arc::downgrade(resolver);
    runtime.spawn(async move {
        while let Some(resolver) = Weak::upgrade(&resolver) {
            sweep(&resolver, remover.as_ref()).await;
            drop(resolver);
            tokio::select! {
                () = wake.notified() => {}
                () = tokio::time::sleep(SWEEP_INTERVAL) => {}
            }
        }
    });
}

async fn sweep(resolver: &ModelDomainResolver, remover: &dyn PackageRemover) {
    let Ok(configuration) = resolver.inventory.local_models_configuration() else {
        return;
    };
    let effective_added = resolver
        .inventory
        .installed_packages
        .read()
        .map(|snapshot| {
            effective_added_models(
                &configuration.added,
                &snapshot,
                &resolver.inventory.config.architectures,
            )
        })
        .unwrap_or_else(|_| configuration.added.clone());
    if resolver
        .upstream
        .check_due(&resolver.inventory, &effective_added)
        .await
    {
        resolver.local_models_changed();
    }
    let replaced = resolver
        .inventory
        .installed_packages
        .read()
        .map(|snapshot| {
            replaced_added_packages(&snapshot, &configuration.added, |added| {
                resolver.upstream.confirmed_update(added)
            })
        })
        .unwrap_or_default();
    for package_id in replaced {
        match remover.remove_packages(vec![package_id.clone()], LoadedPackages::Keep).await {
            Ok(freed_bytes) => tracing::info!(
                package_id = %package_id.0,
                freed_bytes,
                "removed the copy an added model's update replaced"
            ),
            Err(error) => tracing::warn!(
                package_id = %package_id.0,
                %error,
                "the copy an added model's update replaced was not removed"
            ),
        }
    }
}
