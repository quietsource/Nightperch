//! Local models: every model on this computer (added via PerchCore or found in an external
//! location), with a canonical `hf:` or `local:` identity, an origin that decides who owns its
//! files, and a serving configuration that includes its attached drafter.
//!
//! A copy's identity is `hf:<owner>/<repository>/<first shard>` when its location records its
//! Hub origin, else `local:<label>:<hash>` (see `copy_model_id`). Copies with the same identity
//! and bytes are one model, represented by the managed store, then the Hugging Face cache, LM
//! Studio, llama.cpp, Ollama and folders, in that order.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use perchcore_service_contracts::models::{
    AddedModel, AttachedDrafter, AttachedDrafterState, ContextChoice, DrafterCandidate,
    DrafterChoice, DrafterPruning, DrafterReference, DrafterVerdict, DrafterWithheldReason,
    EffectiveModel, FoundSource,
    HuggingFaceArtifactSelector, HuggingFaceRepositoryId, InstalledModelPackage,
    KnownUnsupportedReason, LoadedPackages, LocalModel, LocalModelFile, LocalModelOrigin,
    LocalModelRemoval, LocalModelState, LocalModels, LocalModelsConfiguration, LocalModelsResponse,
    ModelAssessmentSubject, ModelDomainInvalidation, ModelFailure, ModelFileRole, ModelId,
    ModelInstallationOwnership, ModelPackage, ModelPackageId, ModelPackageInstallationOrigin,
    ModelServingConfiguration, PackageRemover, PackageValidation, ResolvedModelInstallation,
    ServableModelBundle, ServingProfile, SpeculativeDraftSource, SpeculativeMethod,
    UnsupportedLocalModel, UnsupportedReason,
};
use perchcore_service_contracts::{
    ExternalOrigin, HubFile, InventoryError, ModelLocation, ModelSource,
};

use crate::ManagedModelDownloads;
use crate::candidate_files::RecognizedArchitectures;
use crate::catalog::{RecommendableModelCatalog, explore_model_id, legacy_catalog_id_str};
use crate::developers::DeveloperEvidence;
use crate::gguf::{GgufBaseModel, GgufRole};
use crate::inventory::{
    InstalledPackageRecord, InstalledPackageSnapshot, InstalledPackagesObserver, ManagedModelStore,
    UNSUPPORTED_FORMAT_CODE, UnreadableDirectory, catalog_target, origin_precedence,
};
use crate::local_watch::{RootWatcher, watch_targets};
use crate::model_domains::{ModelDomainResolver, domain_changes};
use crate::model_projection::{effective_configuration_model, resolved_installation};
use crate::package_service::PrimaryEvidence;

const DEFAULT_EXTERNAL_CONTEXT: u32 = 100_000;

/// What the projection knows about one local model, for the enrichment that finds its lineage
/// and the drafter to recommend.
pub struct CustomModelFacts<'a> {
    pub model_id: &'a ModelId,
    pub origin: &'a LocalModelOrigin,
    pub display_name: &'a str,
    pub target: &'a ModelPackage,
    pub hub: Option<&'a HubFile>,
    pub ollama_name: Option<&'a str>,
    pub name: Option<&'a str>,
    pub architecture: Option<&'a str>,
    pub base_models: &'a [GgufBaseModel],
    pub context_choice: ContextChoice,
}

/// A local model's lineage hint, license, its automatic drafter candidates (every candidate the
/// engine binds and admits, in the order automatic choice takes them, the first being the
/// recommended one), any curated drafters it matches, why its recommended drafter was withheld on
/// this machine (if withheld), and the drafter file its configuration chooses by reference.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CustomModelEnrichmentResult {
    pub variant_of: Option<ModelId>,
    pub drafters: Vec<DrafterCandidate>,
    pub curated_drafters: Vec<(DrafterReference, SpeculativeMethod)>,
    pub chosen: Option<DrafterCandidate>,
    pub drafter_withheld_reason: Option<DrafterWithheldReason>,
    pub license: Option<String>,
}

impl CustomModelEnrichmentResult {
    #[must_use]
    pub fn drafter_withheld(&self) -> bool {
        self.drafter_withheld_reason.is_some()
    }

    #[must_use]
    pub fn recommended_drafter(&self) -> Option<&DrafterCandidate> {
        self.drafters.first()
    }

    /// The engine's verdict on `reference` for this model, when it is worked out.
    fn verdict(&self, reference: &DrafterReference) -> Option<&DrafterVerdict> {
        self.drafters
            .iter()
            .chain(&self.chosen)
            .find(|candidate| candidate.reference == *reference)
            .map(|candidate| &candidate.verdict)
    }
}

/// Lineage and drafter recommendation for local models. It is called while the local-models
/// list is projected, so it answers from what it already knows and does no I/O; when its
/// knowledge changes it calls [`ModelDomainResolver::custom_model_enrichment_changed`]. A model
/// whose drafter choice is `Auto` uses the first of its automatic drafters that is on this
/// computer, checked against the files present at each projection.
pub trait CustomModelEnrichment: Send + Sync + 'static {
    fn enrich(&self, model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult;
    /// Whether `enrich` answers from knowledge rather than from not having computed it yet.
    fn knows(&self, _model: &CustomModelFacts<'_>) -> bool {
        true
    }
    /// Whether the local automatic-drafter fit for `(model_id, target_id, context_choice)` has
    /// been evaluated (or failed evaluation) so assessment will not read a stale `Auto` drafter
    /// decision from another context choice.
    fn knows_local_drafter_fit(
        &self,
        _model_id: &ModelId,
        _target_id: &str,
        _context_choice: ContextChoice,
    ) -> bool {
        true
    }
    /// The bytes a drafter reference names, when known, so a copy of them anywhere on this
    /// computer is used as that drafter.
    fn drafter_content(&self, _reference: &DrafterReference) -> Option<DrafterContent> {
        None
    }
    /// Why a not-yet-installed Explore model's recommended drafter is withheld on this machine at
    /// `context_choice`, when withheld.
    fn explore_drafter_withheld_reason(
        &self,
        _model_id: &ModelId,
        _context_choice: ContextChoice,
    ) -> Option<DrafterWithheldReason> {
        None
    }
    /// Whether a not-yet-installed Explore model's recommended drafter is withheld on this machine at
    /// `context_choice`.
    fn explore_drafter_withheld(
        &self,
        model_id: &ModelId,
        context_choice: ContextChoice,
    ) -> bool {
        self.explore_drafter_withheld_reason(model_id, context_choice)
            .is_some()
    }
    /// Whether `explore_drafter_withheld` answers from knowledge at `context_choice` rather than
    /// before fit completed.
    fn knows_explore_drafter_fit(
        &self,
        _model_id: &ModelId,
        _context_choice: ContextChoice,
    ) -> bool {
        true
    }
}

/// The bytes of a drafter's GGUF: the digest of its header and its size, and its Hub SHA-256 when
/// known. A file with these bytes in any location, another app's included, is that drafter, used
/// where it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrafterContent {
    pub header_digest: Option<String>,
    pub sha256: Option<String>,
    pub size_bytes: u64,
}

impl DrafterContent {
    /// The content of a package's single weights file, by the digest its file identity records.
    #[must_use]
    pub fn of_package(package: &ModelPackage) -> Option<Self> {
        let mut weights = package
            .files
            .iter()
            .filter(|file| matches!(file.role, ModelFileRole::Weights | ModelFileRole::Draft));
        let file = weights.next()?;
        if weights.next().is_some() {
            return None;
        }
        Some(Self {
            header_digest: None,
            sha256: Some(file.sha256.clone()),
            size_bytes: file.size_bytes,
        })
    }

    /// These bytes with whatever `other`, describing the same file, knows besides.
    #[must_use]
    pub fn merge(self, other: Option<Self>) -> Self {
        match other {
            Some(other) if other.size_bytes == self.size_bytes => Self {
                header_digest: self.header_digest.or(other.header_digest),
                sha256: self.sha256.or(other.sha256),
                size_bytes: self.size_bytes,
            },
            _ => self,
        }
    }

    /// Whether an installed package's single weights file holds these bytes.
    pub(crate) fn held_by(&self, record: &InstalledPackageRecord) -> bool {
        let Some(file) = Self::of_package(&record.installed.package) else {
            return false;
        };
        file.size_bytes == self.size_bytes
            && (self.header_digest.as_deref().is_some_and(|digest| {
                record
                    .primary
                    .as_ref()
                    .is_some_and(|evidence| evidence.header_digest == digest)
            }) || self.sha256.is_some() && self.sha256 == file.sha256)
    }
}

impl ManagedModelStore {
    /// The file on this computer, in any location, holding these drafter bytes, from the copy
    /// that takes precedence; only a copy whose inspection found it valid.
    #[must_use]
    pub fn installed_drafter_path(&self, content: &DrafterContent) -> Option<PathBuf> {
        let snapshot = self.installed_packages.read().ok()?;
        snapshot
            .records
            .values()
            .filter(|record| content.held_by(record))
            .filter(|record| matches!(record.installed.validation, PackageValidation::Valid))
            .filter_map(|record| occurrence(self.config.root.as_path(), record))
            .min_by_key(|occurrence| occurrence.precedence)
            .map(|occurrence| occurrence.primary)
    }
}

struct NoEnrichment;

impl CustomModelEnrichment for NoEnrichment {
    fn enrich(&self, _model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
        CustomModelEnrichmentResult::default()
    }
}

/// Local-models state the domain resolver shares with the local-models service: the enrichment
/// hook and a generation that advances whenever the projection changes without the inventory
/// changing (configuration and enrichment).
pub(crate) struct LocalModelsContext {
    enrichment: RwLock<Arc<dyn CustomModelEnrichment>>,
    generation: AtomicU64,
    configuration_generation: AtomicU64,
    changes: tokio::sync::watch::Sender<u64>,
}

impl LocalModelsContext {
    pub(crate) fn with_initial_generation(initial_generation: u64) -> Self {
        let (changes, _) = tokio::sync::watch::channel(initial_generation);
        Self {
            enrichment: RwLock::new(Arc::new(NoEnrichment)),
            generation: AtomicU64::new(initial_generation),
            configuration_generation: AtomicU64::new(0),
            changes,
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

impl ModelDomainResolver {
    /// Installs the custom-model enrichment and republishes the local-models list.
    pub fn set_custom_model_enrichment(&self, enrichment: Arc<dyn CustomModelEnrichment>) {
        if let Ok(mut current) = self.local.enrichment.write() {
            *current = enrichment;
        }
        self.custom_model_enrichment_changed();
    }

    /// Why a not-yet-installed Explore model's recommended drafter is withheld on this machine,
    /// when withheld.
    pub fn explore_drafter_withheld_reason(
        &self,
        model_id: &ModelId,
    ) -> Option<DrafterWithheldReason> {
        let context_choice = self.model_context_choice(model_id);
        self.local
            .enrichment
            .read()
            .ok()
            .and_then(|enrichment| enrichment.explore_drafter_withheld_reason(model_id, context_choice))
    }

    /// Whether a not-yet-installed Explore model's recommended drafter is withheld on this machine.
    pub fn explore_drafter_withheld(&self, model_id: &ModelId) -> bool {
        self.explore_drafter_withheld_reason(model_id).is_some()
    }

    /// Whether a not-yet-installed Explore model's drafter fit is known yet for its current
    /// configured context choice.
    pub fn knows_explore_drafter_fit(&self, model_id: &ModelId) -> bool {
        let context_choice = self.model_context_choice(model_id);
        self.local
            .enrichment
            .read()
            .map(|enrichment| enrichment.knows_explore_drafter_fit(model_id, context_choice))
            .unwrap_or(true)
    }

    /// Whether an installed model's local automatic-drafter fit is known for `(target_id, context_choice)`.
    pub fn knows_local_drafter_fit(
        &self,
        model_id: &ModelId,
        target_id: &str,
        context_choice: ContextChoice,
    ) -> bool {
        self.local
            .enrichment
            .read()
            .map(|enrichment| enrichment.knows_local_drafter_fit(model_id, target_id, context_choice))
            .unwrap_or(true)
    }

    /// Republishes the local-models list after the enrichment's knowledge changed.
    pub fn custom_model_enrichment_changed(&self) {
        self.local_models_changed();
    }

    /// Resolves a raw model identifier (canonical `hf:` / `local:` or legacy `<base>:<variant>`)
    /// to its canonical [`ModelId`].
    pub fn resolve_model_id(&self, raw: &str) -> Result<ModelId, InventoryError> {
        if let Ok(id) = raw.parse::<ModelId>() {
            return Ok(id);
        }
        if let Some(definition) = self
            .catalog
            .models
            .iter()
            .find(|definition| legacy_catalog_id_str(definition) == raw)
        {
            return Ok(explore_model_id(definition));
        }
        let retired = self.retired_legacy_aliases()?;
        if let Some(id) = retired.get(raw) {
            return Ok(id.clone());
        }
        Err(InventoryError::NotFound(raw.to_owned()))
    }

    /// Canonical [`ModelId`] for an existing `ModelId` (identity; retained for clarity).
    pub fn canonical_model_id(&self, model_id: ModelId) -> Result<ModelId, InventoryError> {
        Ok(model_id)
    }

    /// The serving configuration for any installed/local model.
    pub fn serving_configuration(
        &self,
        model_id: &ModelId,
    ) -> Result<ModelServingConfiguration, InventoryError> {
        self.custom_serving_configuration(model_id)
    }

    /// The configured drafter choice for `model_id` (`DrafterChoice::Auto` when unconfigured).
    pub fn drafter_choice(&self, model_id: &ModelId) -> Result<DrafterChoice, InventoryError> {
        let configuration = self.inventory.local_models_configuration()?;
        Ok(configuration
            .drafters
            .iter()
            .find(|attachment| attachment.model_id == *model_id)
            .map_or(DrafterChoice::Auto, |attachment| attachment.drafter.clone()))
    }

    /// The configuration to assess for `subject`: the local model's serving configuration if
    /// installed, else the Explore model's desired configuration (with its separate drafter
    /// stripped if withheld).
    pub fn assessment_configuration(
        &self,
        subject: &ModelAssessmentSubject,
    ) -> Result<ModelServingConfiguration, InventoryError> {
        let model_id = subject.model_id();
        if let Ok(configuration) = self.custom_serving_configuration(model_id) {
            return Ok(configuration);
        }
        if let Some(definition) = self
            .catalog
            .models
            .iter()
            .find(|definition| explore_model_id(definition) == *model_id)
        {
            let mut configuration = definition.configuration.clone();
            if self.explore_drafter_withheld(model_id) {
                let target = catalog_target(definition).clone();
                configuration.bundle = ServableModelBundle::Standalone { package: target };
            }
            return Ok(configuration);
        }
        Err(InventoryError::NotFound(model_id.to_string()))
    }

    /// Whether assessing `subject` should wait for Explore drafter fit to finish first.
    pub fn awaits_explore_drafter_fit(&self, subject: &ModelAssessmentSubject) -> bool {
        let model_id = subject.model_id();
        let installed = self.custom_serving_configuration(model_id).is_ok();
        !installed
            && self
                .catalog
                .models
                .iter()
                .any(|definition| {
                    explore_model_id(definition) == *model_id
                        && matches!(
                            definition.configuration.bundle,
                            ServableModelBundle::SpeculativeDecoding { .. }
                        )
                })
            && !self.knows_explore_drafter_fit(model_id)
    }

    /// Whether assessing `subject` should wait for its automatic drafter fit at the current
    /// context choice to finish first (both installed `DrafterChoice::Auto` models and
    /// not-yet-installed Explore models with speculative drafters).
    pub fn awaits_drafter_fit(&self, subject: &ModelAssessmentSubject) -> bool {
        let model_id = subject.model_id();
        if let Ok(configuration) = self.custom_serving_configuration(model_id) {
            if self.drafter_choice(model_id).ok() != Some(DrafterChoice::Auto) {
                return false;
            }
            let target_id = match &configuration.bundle {
                ServableModelBundle::Standalone { package }
                | ServableModelBundle::SpeculativeDecoding { target: package, .. } => &package.id.0,
            };
            let context_choice = self.model_context_choice(model_id);
            return !self.knows_local_drafter_fit(model_id, target_id, context_choice);
        }
        self.awaits_explore_drafter_fit(subject)
    }

    /// Why `model_id` is currently withheld from using its recommended drafter, if withheld.
    pub fn model_drafter_withheld_reason(
        &self,
        model_id: &ModelId,
    ) -> Option<DrafterWithheldReason> {
        if let Ok(projection) = self.local_projection()
            && let Some(projected) = projection
                .models
                .iter()
                .chain(&projection.hidden)
                .find(|projected| {
                    projected.model.model_id == *model_id
                        && !matches!(projected.model.state, LocalModelState::NotInstalled)
                })
        {
            return projected.model.drafter_withheld_reason.or_else(|| {
                projected
                    .model
                    .drafter_withheld
                    .then_some(DrafterWithheldReason::DoesNotFit)
            });
        }
        self.explore_drafter_withheld_reason(model_id)
    }

    /// Whether `model_id` is currently withheld from using its recommended drafter.
    pub fn model_drafter_withheld(&self, model_id: &ModelId) -> bool {
        self.model_drafter_withheld_reason(model_id).is_some()
    }

    /// The serving context choice configured for `model_id` (`Auto` when none is configured).
    pub fn model_context_choice(&self, model_id: &ModelId) -> ContextChoice {
        self.inventory
            .local_models_configuration()
            .ok()
            .and_then(|configuration| {
                configuration
                    .contexts
                    .iter()
                    .find(|attachment| attachment.model_id == *model_id)
                    .map(|attachment| attachment.context)
            })
            .unwrap_or(ContextChoice::Auto)
    }

    /// Whether `model_id` is currently hidden from selection (and excluded from background assessments).
    pub fn is_model_hidden(&self, model_id: &ModelId) -> bool {
        self.local_projection()
            .map(|projection| {
                projection
                    .hidden
                    .iter()
                    .any(|projected| projected.model.model_id == *model_id)
            })
            .unwrap_or(false)
    }

    /// Republishes the local-models list after something it shows changed without the inventory.
    pub(crate) fn local_models_changed(&self) {
        self.local.generation.fetch_add(1, Ordering::AcqRel);
        self.publish_local_change();
    }

    fn publish_local_change(&self) {
        if let Ok(revision) = self.local_revision() {
            self.local.changes.send_replace(revision);
        }
    }

    /// What a custom model's enrichment is computed from on this side: the installed packages
    /// (every file in a location or the store, drafters included) and the local-models
    /// configuration. It advances whenever either changes, and never for the enrichment's own
    /// results, so an enrichment recomputed at a newer revision follows every change to them.
    pub fn custom_model_inputs_revision(&self) -> Result<u64, InventoryError> {
        Ok(self.inventory.installed_packages_response()?.revision
            + self.local.configuration_generation.load(Ordering::Acquire))
    }

    /// Monotonic over both the inventory and the local generation.
    pub(crate) fn local_revision(&self) -> Result<u64, InventoryError> {
        Ok(self.inventory.installed_packages_response()?.revision
            + self.local.generation.load(Ordering::Acquire))
    }

    pub(crate) fn local_projection(&self) -> Result<LocalProjection, InventoryError> {
        let installed = self.inventory.installed_packages_response()?;
        let configuration = self.inventory.local_models_configuration()?;
        let enrichment = self
            .local
            .enrichment
            .read()
            .map_err(|_| InventoryError::Internal("enrichment lock poisoned".to_owned()))?
            .clone();
        let records =
            self.inventory.installed_packages.read().map_err(|_| {
                InventoryError::Internal("installed package lock poisoned".to_owned())
            })?;
        let mut projection = project(
            &records,
            &configuration,
            &self.catalog,
            enrichment.as_ref(),
            &self.inventory,
        );
        self.upstream.annotate(
            projection
                .models
                .iter_mut()
                .chain(&mut projection.hidden)
                .map(|projected| &mut projected.model),
            &configuration.added,
        );
        projection.revision = installed.revision + self.local.generation.load(Ordering::Acquire);
        projection.reconciliation_complete = installed.reconciliation_complete;
        Ok(projection)
    }

    /// The separate drafter packages models use (the drafter each serves with, or downloads with
    /// its target), and whether some model's automatic drafter isn't worked out yet.
    pub(crate) fn custom_drafter_use(&self) -> Result<CustomDrafterUse, InventoryError> {
        let projection = self.local_projection()?;
        let projected = || projection.models.iter().chain(&projection.hidden);
        Ok(CustomDrafterUse {
            used: projected()
                .filter_map(|projected| match &projected.configuration {
                    Ok(configuration) => separate_draft(&configuration.bundle),
                    Err(_) => projected.awaited_drafter.clone(),
                })
                .collect(),
            pending: projected().any(|projected| projected.drafter_pending),
        })
    }

    /// The PerchCore-owned drafter packages no model uses.
    fn unused_drafter_packages(&self) -> Result<Vec<ModelPackageId>, InventoryError> {
        let custom = self.custom_drafter_use()?;
        let mut used = custom.used;
        // A drafter stays while any model here would use it: as its recommended drafter, a
        // curated drafter it matches (even with its drafter turned off), or from its own repo.
        let projection = self.local_projection()?;
        let projected = projection.models.iter().chain(&projection.hidden);
        used.extend(
            projected
                .clone()
                .flat_map(|model| model.candidate_drafters.iter().cloned()),
        );
        if custom.pending {
            // While automatic drafter enrichment is pending for any model, preserve curated
            // drafters until enrichment resolves.
            used.extend(
                self.catalog
                    .models
                    .iter()
                    .filter_map(|definition| separate_draft(&definition.configuration.bundle)),
            );
        }
        let repositories = projected
            .filter_map(|model| model.lineage_repository.as_deref())
            .map(str::to_lowercase)
            .collect::<BTreeSet<_>>();
        let records =
            self.inventory.installed_packages.read().map_err(|_| {
                InventoryError::Internal("installed package lock poisoned".to_owned())
            })?;
        let unused = records
            .records
            .values()
            .filter(|record| record.installed.origin == ModelPackageInstallationOrigin::PerchCore)
            .filter(|record| {
                record
                    .primary
                    .as_ref()
                    .is_some_and(|evidence| {
                        evidence.role(&self.inventory.config.architectures) == GgufRole::Drafter
                    })
            })
            .filter(|record| {
                !matches!(
                    &record.installed.package.source,
                    perchcore_service_contracts::models::ModelPackageSource::HuggingFace { repository, .. }
                        if repositories.contains(&repository.to_lowercase())
                )
            })
            .map(|record| record.installed.package.id.clone())
            .filter(|package_id| !used.contains(package_id))
            .collect::<BTreeSet<_>>();
        Ok(unused.into_iter().collect())
    }

    /// Why drafter pruning may not delete `package_id`, checked against the inventory right
    /// before the deletion and whatever the reference accounting decided. Pruning deletes only a
    /// package of PerchCore's that holds drafter files alone (never a target's weights, which a
    /// model with built-in heads also is), that no model uses, and that shares no file with
    /// another package. Whether a resident model has it loaded is the residency's admission, at
    /// the removal itself.
    pub(crate) fn drafter_prune_refusal(
        &self,
        package_id: &ModelPackageId,
    ) -> Result<Option<&'static str>, InventoryError> {
        let projection = self.local_projection()?;
        let records =
            self.inventory.installed_packages.read().map_err(|_| {
                InventoryError::Internal("installed package lock poisoned".to_owned())
            })?;
        let managed = records
            .records
            .values()
            .filter(|record| {
                &record.installed.package.id == package_id
                    && record.installed.origin == ModelPackageInstallationOrigin::PerchCore
            })
            .collect::<Vec<_>>();
        let Some(package) = managed.first().map(|record| &record.installed.package) else {
            return Ok(Some("PerchCore holds no copy of it"));
        };
        let drafter_only = package
            .files
            .iter()
            .all(|file| matches!(file.role, ModelFileRole::Weights | ModelFileRole::Draft))
            && managed.iter().all(|record| {
                record.primary.as_ref().is_some_and(|evidence| {
                    evidence.role(&self.inventory.config.architectures) == GgufRole::Drafter
                })
            });
        if !drafter_only {
            return Ok(Some("it is not a drafter-only package"));
        }
        let files = package
            .files
            .iter()
            .map(|file| &file.id)
            .collect::<BTreeSet<_>>();
        let holds = |other: &ModelPackage| {
            &other.id == package_id || other.files.iter().any(|file| files.contains(&file.id))
        };
        let used_by_model = projection
            .models
            .iter()
            .chain(&projection.hidden)
            .any(|projected| {
                projected.managed_packages.contains(package_id)
                    || projected.awaited_drafter.as_ref() == Some(package_id)
                    || projected.configuration.as_ref().is_ok_and(|configuration| {
                        crate::model_projection::bundle_packages(&configuration.bundle)
                            .any(|package| holds(package))
                    })
            });
        if used_by_model {
            return Ok(Some("a model uses it"));
        }
        if records.shares_managed_files(package_id, &BTreeSet::new()) {
            return Ok(Some("another package is served from its files"));
        }
        Ok(None)
    }

    /// The Hub repository a custom model's lineage and drafters come from, when its files name
    /// one: its Hugging Face identity's, or an Ollama `hf.co` pull's even when no repository file
    /// has its bytes.
    pub fn custom_model_lineage_repository(
        &self,
        model_id: &ModelId,
    ) -> Result<Option<String>, InventoryError> {
        let projection = self.local_projection()?;
        Ok(projection
            .models
            .iter()
            .chain(&projection.hidden)
            .find(|projected| &projected.model.model_id == model_id)
            .and_then(|projected| projected.lineage_repository.clone()))
    }

    /// The primary file of every place a custom model's bytes are found, each with the folder
    /// its "in this folder" drafters come from. Only this model's own files: another model whose
    /// file shares their header is not one of its places.
    pub fn custom_model_locations(
        &self,
        model_id: &ModelId,
    ) -> Result<Vec<PathBuf>, InventoryError> {
        let projection = self.local_projection()?;
        Ok(projection
            .models
            .into_iter()
            .chain(projection.hidden)
            .find(|projected| &projected.model.model_id == model_id)
            .map(|projected| projected.locations)
            .unwrap_or_default())
    }

    /// The drafter a custom model's download of its drafter fetches: the one its choice serves
    /// with (under `Auto`, the recommended one) when it is not on this computer or has an update.
    /// It is what the projection attaches, so a drafter shown missing is always the one fetched.
    pub fn custom_model_fetched_drafter(
        &self,
        model_id: &ModelId,
    ) -> Result<Option<DrafterReference>, InventoryError> {
        let projection = self.local_projection()?;
        Ok(projection
            .models
            .into_iter()
            .chain(projection.hidden)
            .find(|projected| &projected.model.model_id == model_id)
            .ok_or_else(|| InventoryError::NotFound(model_id.to_string()))?
            .fetched_drafter)
    }

    pub(crate) fn custom_serving_configuration(
        &self,
        model_id: &ModelId,
    ) -> Result<ModelServingConfiguration, InventoryError> {
        let projection = self.local_projection()?;
        let projected = projection
            .models
            .into_iter()
            .chain(projection.hidden)
            .find(|projected| projected.model.model_id == *model_id)
            .ok_or_else(|| InventoryError::NotFound(model_id.to_string()))?;
        if let Some(Withheld { architecture, reason }) = projected.withheld {
            return Err(InventoryError::ModelUnsupported {
                message: reason,
                reasons: vec![UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                    architecture,
                })],
            });
        }
        projected
            .configuration
            .map_err(|failure| InventoryError::ModelOperation {
                code: failure.code,
                message: failure.message,
                retryable: failure.retryable,
            })
    }
}

#[derive(Default)]
pub(crate) struct LocalProjection {
    revision: u64,
    reconciliation_complete: bool,
    models: Vec<ProjectedModel>,
    hidden: Vec<ProjectedModel>,
    unsupported: Vec<UnsupportedLocalModel>,
}

impl LocalProjection {
    pub(crate) fn response(self) -> LocalModelsResponse {
        LocalModelsResponse {
            revision: self.revision,
            reconciliation_complete: self.reconciliation_complete,
            models: self.models.into_iter().map(|model| model.model).collect(),
            hidden: self.hidden.into_iter().map(|model| model.model).collect(),
            unsupported: self.unsupported,
        }
    }
}

pub(crate) struct CustomDrafterUse {
    pub(crate) used: BTreeSet<ModelPackageId>,
    pub(crate) pending: bool,
}

struct ProjectedModel {
    model: LocalModel,
    locations: Vec<PathBuf>,
    lineage_repository: Option<String>,
    candidate_drafters: Vec<ModelPackageId>,
    configuration: Result<ModelServingConfiguration, ModelFailure>,
    withheld: Option<Withheld>,
    managed_packages: Vec<ModelPackageId>,
    drafter_pending: bool,
    awaited_drafter: Option<ModelPackageId>,
    fetched_drafter: Option<DrafterReference>,
}

/// A model whose family is withheld from serving: the architecture its target declares, and the
/// family's reason. It is never served, whatever its configuration.
struct Withheld {
    architecture: String,
    reason: String,
}

/// The Hub file a copy in a location that records its Hub origin (the Hugging Face cache,
/// PerchCore's store) is, at its commit.
#[derive(Clone)]
struct HubIdentity {
    file: HubFile,
    commit: String,
    current: bool,
}

/// One observed occurrence of a package, with what identity needs from it. `id` is the copy's own
/// identity (see `copy_model_id`). `named` is the Hub file the copy is presented as: its Hub
/// identity's, else the one LM Studio's or llama.cpp's layout names, which never identifies it.
/// `lineage_repository` is the Hub repository the copy comes from, for lineage and drafter
/// matching only: its Hub identity's, else one its location names without recording the file's
/// origin (an LM Studio publisher folder, a llama.cpp manifest or file name, an Ollama `hf.co`
/// pull).
struct Occurrence<'a> {
    record: &'a InstalledPackageRecord,
    evidence: Option<&'a PrimaryEvidence>,
    id: Option<ModelId>,
    hub: Option<HubIdentity>,
    named: Option<HubFile>,
    lineage_repository: Option<String>,
    ollama_name: Option<&'a str>,
    base: PathBuf,
    primary: PathBuf,
    primary_size: u64,
    precedence: u8,
}

impl Occurrence<'_> {
    fn origin(&self) -> ModelPackageInstallationOrigin {
        self.record.installed.origin
    }

    /// The same bytes, wherever they are: the model's content digest and its primary file's size.
    fn content_key(&self) -> Option<(String, u64)> {
        self.evidence
            .and_then(|evidence| evidence.local_digest.clone())
            .map(|digest| (digest, self.primary_size))
    }

    fn found_source(&self) -> Option<FoundSource> {
        match self.origin() {
            ModelPackageInstallationOrigin::HuggingFaceCache => Some(FoundSource::HuggingFaceCache),
            ModelPackageInstallationOrigin::LmStudio => Some(FoundSource::LmStudio),
            ModelPackageInstallationOrigin::LlamaCpp => Some(FoundSource::LlamaCpp),
            ModelPackageInstallationOrigin::Ollama => Some(FoundSource::Ollama),
            ModelPackageInstallationOrigin::Folder => Some(FoundSource::Folder {
                path: self.base.clone(),
            }),
            ModelPackageInstallationOrigin::PerchCore => None,
        }
    }

    fn usable(&self) -> Result<(), ModelFailure> {
        match &self.record.installed.validation {
            PackageValidation::Valid => Ok(()),
            PackageValidation::Invalid { failure } | PackageValidation::Unsupported { failure } => {
                Err(failure.clone())
            }
            PackageValidation::Pending => Err(ModelFailure {
                code: "model_inspection_pending".to_owned(),
                message: "the file has not been inspected yet".to_owned(),
                retryable: true,
            }),
        }
    }
}

fn record_base(managed_root: &Path, record: &InstalledPackageRecord) -> Option<PathBuf> {
    crate::service::location_base_path(managed_root, &record.model.location, &record.model.source)
}

fn hub_file(repository: &str, selector: &str) -> Option<HubFile> {
    HuggingFaceRepositoryId::new(repository).ok()?;
    HuggingFaceArtifactSelector::new(selector).ok()?;
    Some(HubFile {
        repository: repository.to_owned(),
        selector: selector.to_owned(),
    })
}

fn occurrence<'a>(
    managed_root: &Path,
    record: &'a InstalledPackageRecord,
) -> Option<Occurrence<'a>> {
    let base = record_base(managed_root, record)?;
    let primary_file = record.installed.package.primary_weights()?;
    let selector = primary_file
        .path
        .components()
        .map(|component| component.as_os_str().to_str())
        .collect::<Option<Vec<_>>>()
        .map(|parts| parts.join("/"));
    let (hub, named, lineage_repository, ollama_name) =
        match (&record.model.location, &record.model.source) {
            (
                ModelLocation::PerchCoreCache { .. } | ModelLocation::HuggingFaceCache { .. },
                ModelSource::HuggingFace {
                    repository,
                    requested_revision,
                    commit,
                    ..
                },
            ) => {
                let hub = selector
                    .as_deref()
                    .and_then(|selector| hub_file(repository, selector))
                    .map(|file| HubIdentity {
                        file,
                        commit: commit.clone(),
                        current: requested_revision == "main",
                    });
                let named = hub.as_ref().map(|hub| hub.file.clone());
                let lineage = named.as_ref().map(|file| file.repository.clone());
                (hub, named, lineage, None)
            }
            // A model in Ollama, LM Studio or llama.cpp outside its hub layout keeps its `local:`
            // identity: a repository its location names (an `hf.co` pull's, a publisher folder's,
            // a manifest's) serves lineage and drafter matching only, and LM Studio's and
            // llama.cpp's Hub file names the model.
            (
                ModelLocation::External {
                    origin: ExternalOrigin::Ollama { name, hub },
                    ..
                },
                _,
            ) => (
                None,
                None,
                hub.as_ref()
                    .map(|file| file.repository.clone())
                    .or_else(|| ollama_hub_repository(name)),
                Some(name.as_str()),
            ),
            (
                ModelLocation::External {
                    origin: ExternalOrigin::LmStudio { hub } | ExternalOrigin::LlamaCpp { hub },
                    ..
                },
                _,
            ) => (
                None,
                hub.clone(),
                hub.as_ref().map(|file| file.repository.clone()),
                None,
            ),
            _ => (None, None, None, None),
        };
    Some(Occurrence {
        record,
        evidence: record.primary.as_ref(),
        id: record.model_id(),
        hub,
        named,
        lineage_repository,
        ollama_name,
        primary: base.join(&primary_file.path),
        primary_size: primary_file.size_bytes,
        base,
        precedence: origin_precedence(record.installed.origin),
    })
}

/// The repository of an Ollama `hf.co/<owner>/<repository>:<tag>` pull, by its name.
fn ollama_hub_repository(name: &str) -> Option<String> {
    let rest = name
        .strip_prefix("hf.co/")
        .or_else(|| name.strip_prefix("huggingface.co/"))?;
    let repository = rest
        .split_once(':')
        .map_or(rest, |(repository, _)| repository);
    HuggingFaceRepositoryId::new(repository).ok()?;
    Some(repository.to_owned())
}

fn same_file(left: &Path, right: &Path) -> bool {
    left == right
        || matches!(
            (left.canonicalize(), right.canonicalize()),
            (Ok(left), Ok(right)) if left == right
        )
}

fn occurrence_rank(occurrence: &Occurrence<'_>) -> (u8, bool, std::cmp::Reverse<u64>) {
    (
        occurrence.precedence,
        !occurrence
            .hub
            .as_ref()
            .is_some_and(|identity| identity.current),
        std::cmp::Reverse(occurrence.record.model.updated_at),
    )
}

/// The copies of one model with the same bytes, best first.
struct CopyGroup<'a> {
    digest: String,
    occurrences: Vec<&'a Occurrence<'a>>,
}

impl<'a> CopyGroup<'a> {
    fn best(&self) -> &'a Occurrence<'a> {
        self.occurrences[0]
    }

    /// The Hub file the model is presented as (see [`Occurrence::named`]).
    fn named(&self) -> Option<&'a HubFile> {
        self.occurrences
            .iter()
            .find_map(|occurrence| occurrence.named.as_ref())
    }

    /// The Hub repository lineage and drafter matching use.
    fn lineage_repository(&self) -> Option<String> {
        self.occurrences
            .iter()
            .find_map(|occurrence| occurrence.lineage_repository.clone())
    }

    /// The added model whose pinned commit these copies are.
    fn added<'d>(&self, added: &'d [AddedModel]) -> Option<&'d AddedModel> {
        added.iter().find(|added| {
            self.occurrences.iter().any(|occurrence| {
                occurrence.hub.as_ref().is_some_and(|identity| {
                    identity.file.repository == added.repository.as_str()
                        && identity.file.selector == added.path.as_str()
                        && identity.commit == added.revision
                })
            })
        })
    }

    /// The Hugging Face repository and commit of any PerchCore-stored copy in `~/.perchcore/models/hub`
    /// (covering both newly added models and v0.3.14 upgrades whose installs predate `config.added`).
    fn managed_hub_target(&self) -> Option<(HuggingFaceRepositoryId, String)> {
        self.occurrences.iter().find_map(|occurrence| {
            if occurrence.origin() != ModelPackageInstallationOrigin::PerchCore {
                return None;
            }
            let hub = occurrence.hub.as_ref()?;
            let repository = HuggingFaceRepositoryId::new(hub.file.repository.clone()).ok()?;
            Some((repository, hub.commit.clone()))
        })
    }
}

fn custom_profile(installed: &InstalledModelPackage) -> ServingProfile {
    ServingProfile {
        context_length: installed
            .package
            .properties
            .maximum_context_length
            .map_or(DEFAULT_EXTERNAL_CONTEXT, crate::gguf::served_ceiling),
    }
}

fn unreadable_failure(occurrence: &Occurrence<'_>) -> String {
    match &occurrence.record.installed.validation {
        PackageValidation::Invalid { failure } | PackageValidation::Unsupported { failure } => {
            failure.message.clone()
        }
        PackageValidation::Valid | PackageValidation::Pending => {
            "the GGUF header could not be read".to_owned()
        }
    }
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("local model")
        .to_owned()
}

/// Maps each canonical `ModelId` to its legacy `<base>:<variant>` alias strings (from current
/// Explore entries and any one-time startup read of `catalog-affiliations.json`).
fn model_legacy_aliases(
    snapshot: &InstalledPackageSnapshot,
    catalog: &RecommendableModelCatalog,
    legacy_package_aliases: &BTreeMap<ModelPackageId, Vec<String>>,
) -> BTreeMap<ModelId, Vec<String>> {
    let mut by_model = BTreeMap::<ModelId, BTreeSet<String>>::new();
    for definition in &catalog.models {
        by_model
            .entry(explore_model_id(definition))
            .or_default()
            .insert(legacy_catalog_id_str(definition));
    }
    if !legacy_package_aliases.is_empty() {
        let mut by_legacy = BTreeMap::<String, BTreeSet<ModelId>>::new();
        for record in snapshot.records.values() {
            if record.installed.origin != ModelPackageInstallationOrigin::PerchCore {
                continue;
            }
            let Some(aliases) = legacy_package_aliases.get(&record.installed.package.id) else {
                continue;
            };
            let Some(model_id) = record.model_id() else {
                continue;
            };
            for alias in aliases {
                by_legacy
                    .entry(alias.clone())
                    .or_default()
                    .insert(model_id.clone());
            }
        }
        for (alias, ids) in by_legacy {
            let mut iter = ids.into_iter();
            if let (Some(id), None) = (iter.next(), iter.next()) {
                by_model.entry(id).or_default().insert(alias);
            }
        }
    }
    by_model
        .into_iter()
        .map(|(id, aliases)| (id, aliases.into_iter().collect()))
        .collect()
}

fn project(
    snapshot: &InstalledPackageSnapshot,
    configuration: &LocalModelsConfiguration,
    catalog: &RecommendableModelCatalog,
    enrichment: &dyn CustomModelEnrichment,
    inventory: &ManagedModelStore,
) -> LocalProjection {
    let managed_root = inventory.config.root.as_path();
    let architectures = &inventory.config.architectures;
    let occurrences = snapshot
        .records
        .values()
        .filter_map(|record| occurrence(managed_root, record))
        .collect::<Vec<_>>();
    let present = snapshot.records.values().fold(
        BTreeMap::<ModelPackageId, &InstalledModelPackage>::new(),
        |mut present, record| {
            present
                .entry(record.installed.package.id.clone())
                .and_modify(|selected| {
                    if origin_precedence(record.installed.origin)
                        < origin_precedence(selected.origin)
                    {
                        *selected = &record.installed;
                    }
                })
                .or_insert(&record.installed);
            present
        },
    );

    let mut projection = LocalProjection::default();
    let mut unsupported_paths = BTreeSet::new();
    let mut groups = BTreeMap::<(ModelId, String, u64), Vec<&Occurrence<'_>>>::new();
    for occurrence in &occurrences {
        match (occurrence.evidence, &occurrence.id, occurrence.content_key()) {
            (Some(evidence), Some(id), Some((digest, size))) => {
                if matches!(evidence.role(architectures), GgufRole::Model { .. }) {
                    groups
                        .entry((id.clone(), digest, size))
                        .or_default()
                        .push(occurrence);
                }
            }
            _ => {
                if let Some(unsupported) = unsupported_model(occurrence, &mut unsupported_paths) {
                    projection.unsupported.push(unsupported);
                }
            }
        }
    }
    for directory in &snapshot.unreadable_directories {
        if unsupported_paths.insert(directory.path.clone()) {
            projection.unsupported.push(unreadable_directory(directory));
        }
    }

    // One model per identity: the added model's pinned commit, else the best-represented bytes
    // (an `hf:` file at two commits is one model).
    let mut identified = BTreeMap::<ModelId, (Option<&AddedModel>, CopyGroup)>::new();
    for ((id, digest, _), mut members) in groups {
        members.sort_by_key(|occurrence| occurrence_rank(occurrence));
        let group = CopyGroup {
            digest,
            occurrences: members,
        };
        let added = group.added(&configuration.added);
        let rank = |added: bool, group: &CopyGroup| {
            (!added, occurrence_rank(group.best()), group.digest.clone())
        };
        match identified.get(&id) {
            Some((existing_added, existing))
                if rank(existing_added.is_some(), existing) <= rank(added.is_some(), &group) => {}
            _ => {
                identified.insert(id, (added, group));
            }
        }
    }

    let hidden = configuration.hidden.iter().collect::<BTreeSet<_>>();
    let legacy_aliases = model_legacy_aliases(
        snapshot,
        catalog,
        inventory.legacy_package_aliases.as_ref(),
    );
    let context = ModelContext {
        configuration,
        architectures,
        catalog,
        legacy_aliases: &legacy_aliases,
        enrichment,
        cache: inventory.derived_cache(),
        occurrences: &occurrences,
        present: &present,
    };
    for (model_id, (added, group)) in identified {
        let hidden_copy = group
            .occurrences
            .iter()
            .any(|occurrence| inventory.hidden_occurrence(occurrence.record));
        let Some(projected) = context.model(model_id, added, &group) else {
            continue;
        };
        if hidden_copy || hidden.contains(&projected.model.model_id) {
            projection.hidden.push(projected);
        } else {
            projection.models.push(projected);
        }
    }
    let listed = projection
        .models
        .iter()
        .chain(&projection.hidden)
        .map(|projected| projected.model.model_id.clone())
        .collect::<BTreeSet<_>>();
    for added in &configuration.added {
        if listed.contains(&added.model_id()) {
            continue;
        }
        let Some(projected) = context.pending_added(added) else {
            continue;
        };
        if hidden.contains(&projected.model.model_id) {
            projection.hidden.push(projected);
        } else {
            projection.models.push(projected);
        }
    }
    projection
}

fn unsupported_model(
    occurrence: &Occurrence<'_>,
    seen: &mut BTreeSet<PathBuf>,
) -> Option<UnsupportedLocalModel> {
    let origin = LocalModelOrigin::Found {
        source: occurrence.found_source()?,
    };
    if !seen.insert(occurrence.primary.clone()) {
        return None;
    }
    let detail = unreadable_failure(occurrence);
    Some(UnsupportedLocalModel {
        display_name: occurrence
            .ollama_name
            .map(str::to_owned)
            .unwrap_or_else(|| file_stem(&occurrence.primary)),
        origin,
        path: occurrence.primary.clone(),
        reasons: vec![UnsupportedReason::Known(unreadable_reason(occurrence))],
        detail,
    })
}

/// A directory inside a location that PerchCore can't read, listed by its path within the location
/// so the person sees which part of it is missing.
fn unreadable_directory(directory: &UnreadableDirectory) -> UnsupportedLocalModel {
    let within = directory
        .path
        .strip_prefix(&directory.root)
        .ok()
        .filter(|relative| !relative.as_os_str().is_empty())
        .unwrap_or(&directory.path);
    UnsupportedLocalModel {
        display_name: within.display().to_string(),
        origin: LocalModelOrigin::Found {
            source: directory.source.clone(),
        },
        path: directory.path.clone(),
        reasons: vec![UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)],
        detail: directory.detail.clone(),
    }
}

fn unreadable_reason(occurrence: &Occurrence<'_>) -> KnownUnsupportedReason {
    match &occurrence.record.installed.validation {
        PackageValidation::Unsupported { failure } if failure.code == UNSUPPORTED_FORMAT_CODE => {
            KnownUnsupportedReason::UnsupportedFormat
        }
        _ => KnownUnsupportedReason::Unreadable,
    }
}

/// What every model's projection consults: the configuration, curated Explore metadata, enrichment,
/// every occurrence (drafters resolve among them) and the installed packages by identity.
struct ModelContext<'a> {
    configuration: &'a LocalModelsConfiguration,
    architectures: &'a RecognizedArchitectures,
    catalog: &'a RecommendableModelCatalog,
    legacy_aliases: &'a BTreeMap<ModelId, Vec<String>>,
    enrichment: &'a dyn CustomModelEnrichment,
    cache: &'a crate::ModelCache,
    occurrences: &'a [Occurrence<'a>],
    present: &'a BTreeMap<ModelPackageId, &'a InstalledModelPackage>,
}

impl ModelContext<'_> {
    fn model(
        &self,
        model_id: ModelId,
        added: Option<&AddedModel>,
        group: &CopyGroup<'_>,
    ) -> Option<ProjectedModel> {
        let ModelContext {
            architectures,
            catalog,
            legacy_aliases,
            enrichment,
            cache,
            occurrences,
            present,
            ..
        } = self;
        let representative = group.best();
        let origin = match added {
            Some(added) => LocalModelOrigin::Added {
                repository: added.repository.clone(),
                commit: added.revision.clone(),
            },
            None => match group.managed_hub_target() {
                Some((repository, commit)) => LocalModelOrigin::Added { repository, commit },
                None => LocalModelOrigin::Found {
                    source: group
                        .occurrences
                        .iter()
                        .find_map(|occurrence| occurrence.found_source())?,
                },
            },
        };
        let installed = &representative.record.installed;
        let evidence = representative.evidence?;
        let hub = group.named();
        let explore_match = catalog
            .models
            .iter()
            .find(|definition| explore_model_id(definition) == model_id);
        let (presented_name, variant_label) = crate::candidate_files::model_presentation(
            &hub.map_or_else(
                || representative.primary.clone(),
                |hub| PathBuf::from(&hub.selector),
            ),
            hub.map(|hub| hub.repository.as_str()),
            evidence.name.as_deref(),
            &evidence.base_models,
            evidence.quantization.as_deref(),
        );
        let inspected = added.and_then(|added| cache.read_model_presentation(&model_id, &added.revision));
        let display_name = match (representative.ollama_name, hub) {
            (Some(name), None) => name.to_owned(),
            _ => presented_name,
        };
        let display_name = explore_match
            .map(|definition| definition.display_name.clone())
            .or_else(|| inspected.as_ref().map(|known| known.display_name.clone()))
            .unwrap_or(display_name);
        let variant_label = explore_match
            .map(|definition| Some(definition.variant_label.clone()))
            .or_else(|| inspected.as_ref().map(|known| Some(known.variant_label.clone())))
            .unwrap_or(variant_label);
        let context_choice = self.context_choice(&model_id);
        let facts = CustomModelFacts {
            model_id: &model_id,
            origin: &origin,
            display_name: &display_name,
            target: &installed.package,
            hub,
            ollama_name: group
                .occurrences
                .iter()
                .find_map(|occurrence| occurrence.ollama_name),
            name: evidence.name.as_deref(),
            architecture: evidence.architecture.as_deref(),
            base_models: &evidence.base_models,
            context_choice,
        };
        let enriched = enrichment.enrich(&facts);
        let enrichment_known = enrichment.knows(&facts);
        let withheld = evidence.architecture.as_deref().and_then(|architecture| {
            Some(Withheld {
                architecture: architecture.to_owned(),
                reason: architectures.withheld(architecture)?.to_owned(),
            })
        });

        let explore_drafter = explore_match.and_then(|definition| match &definition.configuration.bundle {
            ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Separate { draft },
                method,
                ..
            } => crate::catalog::drafter_reference_for_package(draft)
                .map(|reference| (reference, method.clone())),
            ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Embedded,
                method,
                ..
            } => Some((DrafterReference::Embedded, method.clone())),
            ServableModelBundle::Standalone { .. } => None,
        });
        let choice = self.choice(&model_id);
        let resolve = |reference: DrafterReference, method: SpeculativeMethod| {
            let content = enrichment.drafter_content(&reference);
            locate_drafter(reference, content, occurrences).binding(Ok(method))
        };
        let mut automatic = enriched.drafters.iter().filter_map(|candidate| {
            Some(resolve(
                candidate.reference.clone(),
                candidate.method.clone()?,
            ))
        });
        let separate = |resolved: ResolvedDrafter| match resolved.source? {
            SpeculativeDraftSource::Separate { draft } => Some(draft.id),
            SpeculativeDraftSource::Embedded => None,
        };
        let mut candidate_drafters = enriched
            .recommended_drafter()
            .and_then(|candidate| {
                separate(resolve(candidate.reference.clone(), candidate.method.clone()?))
            })
            .into_iter()
            .collect::<Vec<_>>();
        candidate_drafters.extend(enriched.curated_drafters.iter().filter_map(
            |(reference, method)| separate(resolve(reference.clone(), method.clone())),
        ));
        if choice == DrafterChoice::Auto
            && let Some((reference, method)) = &explore_drafter
            && let Some(id) = separate(resolve(reference.clone(), method.clone()))
        {
            candidate_drafters.push(id);
        }
        let mut chosen_pending = false;
        let explore_withheld_reason = (choice == DrafterChoice::Auto)
            .then_some(enriched.drafter_withheld_reason)
            .flatten();
        let (drafter, fetched_drafter) = match &choice {
            DrafterChoice::None => (None, None),
            DrafterChoice::Auto => match automatic.next() {
                None => match explore_drafter {
                    Some((reference, method)) if explore_withheld_reason.is_none() => {
                        let resolved = resolve(reference, method);
                        let fetched = resolved.fetched();
                        (Some(resolved), fetched)
                    }
                    _ => (None, None),
                },
                Some(recommended) => {
                    let fetched = recommended.fetched();
                    let attached = if recommended.source.is_some() {
                        recommended
                    } else {
                        automatic
                            .find(|next| next.source.is_some())
                            .unwrap_or(recommended)
                    };
                    (Some(attached), fetched)
                }
            },
            DrafterChoice::Reference { reference } => {
                let located = locate_drafter(
                    reference.clone(),
                    enrichment.drafter_content(reference),
                    occurrences,
                );
                if let Some(SpeculativeDraftSource::Separate { draft }) = &located.source {
                    candidate_drafters.push(draft.id.clone());
                }
                let fetched = located.fetched();
                let chosen = located.chosen(chosen_method(reference, &enriched));
                chosen_pending = chosen.is_none();
                (chosen, fetched)
            }
        };
        let drafter_withheld_reason = explore_withheld_reason.filter(|_| drafter.is_none());
        let drafter_withheld = drafter_withheld_reason.is_some();

        let profile = explore_match
            .map(|definition| definition.configuration.profile.clone())
            .unwrap_or_else(|| custom_profile(installed));
        let speculative = drafter.as_ref().and_then(|drafter| {
            Some((drafter.source.clone()?, drafter.attached.method.clone()?))
        });
        let bundle = match speculative {
            Some((draft_source, method)) => ServableModelBundle::SpeculativeDecoding {
                target: installed.package.clone(),
                draft_source,
                method,
            },
            None => ServableModelBundle::Standalone {
                package: installed.package.clone(),
            },
        };
        let serving = ModelServingConfiguration {
            bundle,
            profile: profile.clone(),
        };
        let mut installation = resolved_installation(installed);
        if matches!(origin, LocalModelOrigin::Added { .. })
            && group
                .occurrences
                .iter()
                .any(|occurrence| occurrence.origin() != ModelPackageInstallationOrigin::PerchCore)
            && group
                .occurrences
                .iter()
                .any(|occurrence| occurrence.origin() == ModelPackageInstallationOrigin::PerchCore)
        {
            let ResolvedModelInstallation::Resolved { ownership, .. } = &mut installation;
            *ownership = ModelInstallationOwnership::Mixed;
        }
        let (state, configuration) = match effective_configuration_model(&serving, present) {
            EffectiveModel::Ready { model } => (
                LocalModelState::Ready {
                    installation,
                    model,
                },
                Ok(serving),
            ),
            EffectiveModel::Unavailable { failure } => (
                LocalModelState::Unavailable {
                    installation,
                    failure: failure.clone(),
                },
                Err(failure),
            ),
        };

        let file = |role: ModelFileRole| {
            installed
                .package
                .files
                .iter()
                .filter(move |file| file.role == role)
                .map(|file| LocalModelFile {
                    path: representative.base.join(&file.path),
                    size_bytes: file.size_bytes,
                })
        };
        let files = file(ModelFileRole::Weights).collect::<Vec<_>>();
        let projector = file(ModelFileRole::Projector).next();
        let size_bytes = files
            .iter()
            .chain(projector.iter())
            .map(|file| file.size_bytes)
            .fold(0_u64, u64::saturating_add);
        let drafter_pending = (matches!(choice, DrafterChoice::Auto) && !enrichment_known
            || chosen_pending)
            && configuration.is_ok()
            && withheld.is_none();
        let variant_of = inspected
            .as_ref()
            .and_then(|known| known.variant_of.clone())
            .or_else(|| enriched.variant_of.clone());
        let lineage_repository = group.lineage_repository();
        let base_repositories =
            crate::candidate_files::base_model_repositories(&evidence.base_models)
                .into_iter()
                .collect::<Vec<_>>();
        let developer = explore_match
            .map(|definition| definition.developer.clone())
            .or_else(|| {
                crate::model_developers().resolve(DeveloperEvidence {
                    repository: lineage_repository.as_deref(),
                    base_repositories: &base_repositories,
                    variant_of: variant_of.as_ref(),
                    architecture: Some(installed.package.properties.architecture.as_str()),
                })
            });
        Some(ProjectedModel {
            locations: group
                .occurrences
                .iter()
                .map(|occurrence| occurrence.primary.clone())
                .collect(),
            lineage_repository,
            candidate_drafters,
            drafter_pending,
            awaited_drafter: None,
            fetched_drafter,
            managed_packages: group
                .occurrences
                .iter()
                .filter(|occurrence| {
                    occurrence.origin() == ModelPackageInstallationOrigin::PerchCore
                })
                .map(|occurrence| occurrence.record.installed.package.id.clone())
                .collect(),
            model: LocalModel {
                legacy_aliases: legacy_aliases
                    .get(&model_id)
                    .cloned()
                    .unwrap_or_default(),
                context_choice: self.context_choice(&model_id),
                model_id,
                origin,
                display_name,
                variant_label,
                variant_of,
                developer,
                files,
                size_bytes,
                projector,
                drafter_pending: drafter_pending && drafter.is_none(),
                drafter_withheld,
                drafter_withheld_reason,
                drafter: drafter.map(|drafter| drafter.attached),
                recommended_drafter: enriched
                    .recommended_drafter()
                    .filter(|_| choice != DrafterChoice::None)
                    .cloned(),
                license: explore_match
                    .map(|definition| definition.license.clone())
                    .or(enriched.license)
                    .or_else(|| inspected.as_ref().and_then(|known| known.license.clone()))
                    .or_else(|| evidence.license.clone()),
                profile,
                state,
                update_commit: None,
            },
            configuration,
            withheld,
        })
    }
}

impl ModelContext<'_> {
    /// The drafter choice the configuration makes for a model; none is automatic.
    fn choice(&self, model_id: &ModelId) -> DrafterChoice {
        self.configuration
            .drafters
            .iter()
            .find(|attachment| attachment.model_id == *model_id)
            .map_or(DrafterChoice::Auto, |attachment| attachment.drafter.clone())
    }

    /// The context choice the configuration makes for a model; none is automatic.
    fn context_choice(&self, model_id: &ModelId) -> ContextChoice {
        self.configuration
            .contexts
            .iter()
            .find(|attachment| attachment.model_id == *model_id)
            .map_or(ContextChoice::Auto, |attachment| attachment.context)
    }

    /// An added model whose target is not in the store yet: its row exists from the configuration,
    /// so its download shows as installation progress, and it cannot be served until it lands.
    fn pending_added(&self, added: &AddedModel) -> Option<ProjectedModel> {
        let model_id = added.model_id();
        let explore_match = self
            .catalog
            .models
            .iter()
            .find(|definition| explore_model_id(definition) == model_id);
        let choice = self.choice(&model_id);
        let located = match &choice {
            DrafterChoice::Reference { reference } => Some(locate_drafter(
                reference.clone(),
                self.enrichment.drafter_content(reference),
                self.occurrences,
            )),
            DrafterChoice::Auto | DrafterChoice::None => None,
        };
        let awaited_drafter = located
            .as_ref()
            .and_then(|located| match &located.source {
                Some(SpeculativeDraftSource::Separate { draft }) => Some(draft.id.clone()),
                _ => None,
            });
        let drafter = match &choice {
            DrafterChoice::Reference { reference } => located.and_then(|located| {
                located.chosen(chosen_method(
                    reference,
                    &CustomModelEnrichmentResult::default(),
                ))
            }),
            DrafterChoice::Auto | DrafterChoice::None => None,
        }
        .map(|resolved| resolved.attached);
        let (display_name, variant_label) = crate::candidate_files::model_presentation(
            Path::new(added.path.as_str()),
            Some(added.repository.as_str()),
            None,
            &[],
            None,
        );
        let inspected = self.cache.read_model_presentation(&model_id, &added.revision);
        let variant_of = inspected.as_ref().and_then(|known| known.variant_of.clone());
        let developer = explore_match
            .map(|definition| definition.developer.clone())
            .or_else(|| {
                crate::model_developers().resolve(DeveloperEvidence {
                    repository: Some(added.repository.as_str()),
                    base_repositories: &[],
                    variant_of: variant_of.as_ref(),
                    architecture: None,
                })
            });
        Some(ProjectedModel {
            locations: Vec::new(),
            lineage_repository: Some(added.repository.as_str().to_owned()),
            candidate_drafters: Vec::new(),
            model: LocalModel {
                origin: LocalModelOrigin::Added {
                    repository: added.repository.clone(),
                    commit: added.revision.clone(),
                },
                display_name: explore_match
                    .map(|definition| definition.display_name.clone())
                    .or_else(|| inspected.as_ref().map(|known| known.display_name.clone()))
                    .unwrap_or(display_name),
                variant_label: explore_match
                    .map(|definition| Some(definition.variant_label.clone()))
                    .or_else(|| inspected.as_ref().map(|known| Some(known.variant_label.clone())))
                    .unwrap_or(variant_label),
                variant_of,
                developer,
                files: crate::candidate_files::split_set(added.path.as_str())
                    .into_iter()
                    .map(|path| LocalModelFile {
                        path: PathBuf::from(path),
                        size_bytes: 0,
                    })
                    .collect(),
                size_bytes: 0,
                projector: None,
                drafter_pending: drafter.is_none() && choice != DrafterChoice::None,
                drafter_withheld: false,
                drafter_withheld_reason: None,
                drafter,
                recommended_drafter: None,
                license: explore_match
                    .map(|definition| definition.license.clone())
                    .or_else(|| inspected.and_then(|known| known.license)),
                profile: explore_match
                    .map(|definition| definition.configuration.profile.clone())
                    .unwrap_or(ServingProfile {
                        context_length: DEFAULT_EXTERNAL_CONTEXT,
                    }),
                context_choice: self.context_choice(&model_id),
                state: LocalModelState::NotInstalled,
                update_commit: None,
                legacy_aliases: self
                    .legacy_aliases
                    .get(&model_id)
                    .cloned()
                    .unwrap_or_default(),
                model_id: model_id.clone(),
            },
            configuration: Err(ModelFailure {
                code: "model_not_installed".to_owned(),
                message: format!("{model_id} has not finished downloading"),
                retryable: true,
            }),
            withheld: None,
            managed_packages: Vec::new(),
            drafter_pending: false,
            awaited_drafter,
            fetched_drafter: None,
        })
    }
}

/// The separate drafter package a bundle serves with.
pub(crate) fn separate_draft(bundle: &ServableModelBundle) -> Option<ModelPackageId> {
    match bundle {
        ServableModelBundle::SpeculativeDecoding {
            draft_source: SpeculativeDraftSource::Separate { draft },
            ..
        } => Some(draft.id.clone()),
        _ => None,
    }
}

struct ResolvedDrafter {
    attached: AttachedDrafter,
    source: Option<SpeculativeDraftSource>,
}

/// What the engine says a drafter binds with for a model: its method, or why it rejects it.
type DrafterBinding = Result<SpeculativeMethod, (Vec<UnsupportedReason>, String)>;

impl ResolvedDrafter {
    /// This located drafter as the engine binds it: with its method, or rejected and unused.
    fn binding(mut self, binding: DrafterBinding) -> Self {
        match binding {
            Ok(method) => self.attached.method = Some(method),
            Err((reasons, detail)) => {
                self.attached.state = AttachedDrafterState::Rejected { reasons, detail };
                self.source = None;
            }
        }
        self
    }

    /// The reference a download fetches for this drafter: one whose bytes are not on this
    /// computer, or that serves with an earlier revision while a newer one is available.
    fn fetched(&self) -> Option<DrafterReference> {
        (matches!(self.attached.state, AttachedDrafterState::NotInstalled)
            || self.attached.update_available)
            .then(|| self.attached.reference.clone())
    }

    /// A chosen drafter as it binds when `binding` is known; one that can't be used for its own
    /// reasons is shown as it is meanwhile, and any other is not worked out yet.
    fn chosen(self, binding: Option<DrafterBinding>) -> Option<Self> {
        match binding {
            Some(binding) => Some(self.binding(binding)),
            None => matches!(self.attached.state, AttachedDrafterState::Rejected { .. })
                .then_some(self),
        }
    }
}

/// How a drafter chosen by reference binds with a model: built-in heads as MTP, and any other
/// drafter file as the engine's verdict on it for this model says, once it is worked out.
fn chosen_method(
    reference: &DrafterReference,
    enriched: &CustomModelEnrichmentResult,
) -> Option<DrafterBinding> {
    match reference {
        DrafterReference::Embedded => Some(Ok(SpeculativeMethod::Mtp)),
        DrafterReference::HuggingFace { .. } | DrafterReference::Local { .. } => {
            match enriched.verdict(reference)? {
                DrafterVerdict::Bound { method, .. } => Some(Ok(method.clone())),
                DrafterVerdict::Rejected { reasons, detail } => {
                    Some(Err((reasons.clone(), detail.clone())))
                }
                DrafterVerdict::None => None,
            }
        }
    }
}

/// Locates a drafter reference among the files on this computer: the file it names, or any file
/// holding its bytes (`content`), wherever it is. A drafter that is not here yet leaves the model
/// serving without one until it is. How it binds is [`ResolvedDrafter::binding`].
fn locate_drafter(
    reference: DrafterReference,
    content: Option<DrafterContent>,
    occurrences: &[Occurrence<'_>],
) -> ResolvedDrafter {
    let holding = |content: Option<&DrafterContent>, named: &dyn Fn(&Occurrence<'_>) -> bool| {
        occurrences
            .iter()
            .filter(|occurrence| {
                named(occurrence)
                    || content.is_some_and(|content| content.held_by(occurrence.record))
            })
            .min_by_key(|occurrence| occurrence.precedence)
    };
    let separate = |reference: DrafterReference, found: Option<&Occurrence<'_>>| match found {
        None => ResolvedDrafter {
            attached: AttachedDrafter {
                reference,
                method: None,
                state: AttachedDrafterState::NotInstalled,
                update_available: false,
            },
            source: None,
        },
        Some(occurrence) => match occurrence.usable() {
            Ok(()) => ResolvedDrafter {
                attached: AttachedDrafter {
                    reference,
                    method: None,
                    state: AttachedDrafterState::Ready,
                    update_available: false,
                },
                source: Some(SpeculativeDraftSource::Separate {
                    draft: occurrence.record.installed.package.clone(),
                }),
            },
            Err(failure) => ResolvedDrafter {
                attached: AttachedDrafter {
                    reference,
                    method: None,
                    state: AttachedDrafterState::Rejected {
                        reasons: vec![UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)],
                        detail: failure.message,
                    },
                    update_available: false,
                },
                source: None,
            },
        },
    };
    // Built-in prediction heads are always present; whether the engine binds them is its drafter
    // verdict for the model's assessment, never decided here.
    let embedded = |reference: DrafterReference| ResolvedDrafter {
        attached: AttachedDrafter {
            reference,
            method: None,
            state: AttachedDrafterState::Ready,
            update_available: false,
        },
        source: Some(SpeculativeDraftSource::Embedded),
    };
    match &reference {
        DrafterReference::Embedded => embedded(reference),
        DrafterReference::HuggingFace {
            repository,
            commit,
            path,
        } => {
            let found = holding(content.as_ref(), &|occurrence| {
                occurrence.hub.as_ref().is_some_and(|identity| {
                    identity.file.repository.eq_ignore_ascii_case(repository.as_str())
                        && identity.file.selector == *path
                        && identity.commit == *commit
                })
            });
            match found {
                Some(current) => separate(reference, Some(current)),
                None => {
                    // An earlier revision of the same Hugging Face drafter file keeps serving
                    // with `update_available: true` until it is updated.
                    let earlier = holding(None, &|occurrence| {
                        occurrence.hub.as_ref().is_some_and(|identity| {
                            identity.file.repository.eq_ignore_ascii_case(repository.as_str())
                                && identity.file.selector == *path
                                && identity.commit != *commit
                        })
                    });
                    match earlier {
                        Some(earlier) => {
                            let mut resolved = separate(reference, Some(earlier));
                            resolved.attached.update_available = true;
                            resolved
                        }
                        None => separate(reference, None),
                    }
                }
            }
        }
        DrafterReference::Local { path } => {
            let found = holding(None, &|occurrence| same_file(&occurrence.primary, path));
            separate(reference, found)
        }
    }
}

pub struct ManagedLocalModels {
    resolver: Arc<ModelDomainResolver>,
    downloads: Arc<ManagedModelDownloads>,
    remover: Arc<dyn PackageRemover>,
    inventory_observer: Mutex<Option<Arc<dyn InstalledPackagesObserver>>>,
    watcher: Mutex<Option<RootWatcher>>,
    unwatched: Mutex<BTreeSet<PathBuf>>,
    readable: Mutex<BTreeMap<PathBuf, bool>>,
    this: Weak<Self>,
}

impl ManagedLocalModels {
    /// `remover` deletes packages with the residency's admission.
    pub(crate) fn new(
        resolver: Arc<ModelDomainResolver>,
        downloads: Arc<ManagedModelDownloads>,
        remover: Arc<dyn PackageRemover>,
    ) -> Arc<Self> {
        let models = Arc::new_cyclic(|this| Self {
            resolver,
            downloads,
            remover,
            inventory_observer: Mutex::new(None),
            watcher: Mutex::new(None),
            unwatched: Mutex::new(BTreeSet::new()),
            readable: Mutex::new(BTreeMap::new()),
            this: this.clone(),
        });
        models.rewatch();
        models.observe_readable_roots();
        models.start_root_recheck();
        models
    }

    pub(crate) fn attach_inventory_observer(
        &self,
        observer: Arc<dyn InstalledPackagesObserver>,
    ) -> Result<(), InventoryError> {
        self.inventory()
            .set_installed_packages_observer(Arc::downgrade(&observer))?;
        if let Ok(mut guard) = self.inventory_observer.lock() {
            *guard = Some(observer);
        }
        Ok(())
    }

    /// Records which enabled locations can be read now, the baseline `recheck_roots` compares to.
    fn observe_readable_roots(&self) {
        let Ok(configuration) = self.inventory().local_models_configuration() else {
            return;
        };
        if let Ok(mut readable) = self.readable.lock() {
            *readable = configuration
                .roots
                .iter()
                .filter(|root| root.enabled)
                .map(|root| (root.path.clone(), std::fs::read_dir(&root.path).is_ok()))
                .collect();
        }
    }

    /// Checks the enabled locations periodically: one that becomes readable, or appears, is scanned
    /// right away, and one whose watch could not start is rescanned every `UNWATCHED_RESCAN`.
    fn start_root_recheck(&self) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let this = self.this.clone();
        runtime.spawn(async move {
            let mut interval = tokio::time::interval(crate::local_watch::ROOT_RECHECK);
            let mut last_unwatched_rescan = tokio::time::Instant::now();
            loop {
                interval.tick().await;
                let Some(models) = this.upgrade() else {
                    return;
                };
                let rescan_unwatched =
                    last_unwatched_rescan.elapsed() >= crate::local_watch::UNWATCHED_RESCAN;
                if rescan_unwatched {
                    last_unwatched_rescan = tokio::time::Instant::now();
                }
                models.recheck_roots(rescan_unwatched).await;
            }
        });
    }

    /// Rescans the enabled locations that became readable since the last check, and with
    /// `rescan_unwatched` the ones whose watch could not start.
    pub(crate) async fn recheck_roots(self: Arc<Self>, rescan_unwatched: bool) {
        let Ok(configuration) = self.inventory().local_models_configuration() else {
            return;
        };
        let mut affected = BTreeSet::new();
        if let Ok(mut readable) = self.readable.lock() {
            let enabled = configuration
                .roots
                .iter()
                .filter(|root| root.enabled)
                .map(|root| root.path.clone())
                .collect::<BTreeSet<_>>();
            readable.retain(|path, _| enabled.contains(path));
            for path in enabled {
                let now = std::fs::read_dir(&path).is_ok();
                if readable.insert(path.clone(), now) == Some(false) && now {
                    affected.insert(crate::identity::stable_path(&path));
                }
            }
        }
        if rescan_unwatched && let Ok(unwatched) = self.unwatched.lock() {
            affected.extend(unwatched.iter().cloned());
        }
        if !affected.is_empty() {
            self.rescan_after_change(affected).await;
        }
    }

    pub(crate) fn installed_packages_changed(&self, _revision: u64) {
        self.resolver.publish_local_change();
        self.resolver.upstream.wake();
    }

    fn inventory(&self) -> &ManagedModelStore {
        &self.resolver.inventory
    }

    /// Watches the enabled locations and declared files of the current configuration. A watch
    /// event rescans after the location has been quiet briefly, so a copy in progress settles
    /// into one reconciliation.
    fn rewatch(&self) {
        let Ok(configuration) = self.inventory().local_models_configuration() else {
            return;
        };
        let targets = watch_targets(&configuration);
        let Ok(mut watcher) = self.watcher.lock() else {
            return;
        };
        // A watch that could not start (an unreadable location, say) is retried on every rewatch.
        if watcher.as_ref().is_some_and(|watcher| {
            watcher.targets() == targets.as_slice() && watcher.unwatched().is_empty()
        }) {
            return;
        }
        let interests = targets
            .iter()
            .map(|target| target.interest.clone())
            .collect::<BTreeSet<_>>();
        let prior_errors = watcher
            .as_ref()
            .map(|existing| existing.watch_errors().clone())
            .unwrap_or_default();
        let was_unstarted = watcher.is_none()
            && self
                .unwatched
                .lock()
                .is_ok_and(|unwatched| !unwatched.is_empty());
        let this = self.this.clone();
        *watcher = RootWatcher::start(targets, &prior_errors, move |affected| {
            if let Some(models) = this.upgrade() {
                perchcore_service_utils::owner::spawn("a custom model rescan", async move { models.rescan_after_change(affected).await });
            }
        });
        let unwatched = match watcher.as_ref() {
            Some(watcher) => watcher.unwatched().clone(),
            None => {
                if !was_unstarted {
                    tracing::warn!(
                        "model location watcher could not start; every location is rescanned periodically"
                    );
                }
                interests
            }
        };
        if let Ok(mut current) = self.unwatched.lock() {
            *current = unwatched;
        }
    }

    async fn rewatch_async(&self) {
        if let Some(models) = self.this.upgrade() {
            let _ = tokio::task::spawn_blocking(move || models.rewatch()).await;
        } else {
            self.rewatch();
        }
    }

    async fn rescan_after_change(self: Arc<Self>, affected: BTreeSet<PathBuf>) {
        if let Err(error) = self.inventory().rescan_model_roots(affected).await {
            tracing::warn!(%error, "model location rescan failed");
        }
        self.rewatch_async().await;
    }

    fn snapshot(&self) -> Result<LocalModelsResponse, InventoryError> {
        Ok(self.resolver.local_projection()?.response())
    }

}

impl LocalModels for ManagedLocalModels {
    fn configuration(&self) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
        Box::pin(async { self.inventory().local_models_configuration() })
    }

    fn configure(
        &self,
        configuration: LocalModelsConfiguration,
    ) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
        Box::pin(async move {
            if self
                .inventory()
                .configure_local_models(configuration.clone())
                .await?
            {
                self.resolver
                    .local
                    .configuration_generation
                    .fetch_add(1, Ordering::AcqRel);
                self.resolver
                    .local
                    .generation
                    .fetch_add(1, Ordering::AcqRel);
                self.resolver.publish_local_change();
                self.resolver.upstream.wake();
                self.rewatch_async().await;
            }
            Ok(configuration)
        })
    }

    fn list_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
        Box::pin(async { self.snapshot() })
    }

    fn refresh_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
        Box::pin(async move {
            self.inventory().rescan_model_inventory().await?;
            self.rewatch_async().await;
            self.snapshot()
        })
    }

    /// Deletes PerchCore-owned files of a model (target, unshared projector, and unshared
    /// drafters). Files in external locations are never touched.
    fn remove_local(
        &self,
        model_id: &ModelId,
    ) -> BoxFuture<'_, Result<LocalModelRemoval, InventoryError>> {
        let model_id = model_id.clone();
        Box::pin(async move {
            self.inventory().ensure_installed_model_inventory().await?;
            let model_id = self.resolver.canonical_model_id(model_id)?;
            self.downloads.forget_requests_for(&model_id);
            let projection = self.resolver.local_projection()?;
            let projected = projection
                .models
                .iter()
                .chain(&projection.hidden)
                .find(|projected| projected.model.model_id == model_id)
                .ok_or_else(|| InventoryError::NotFound(model_id.to_string()))?;
            if !matches!(projected.model.origin, LocalModelOrigin::Added { .. }) {
                return Err(InventoryError::Unsupported(format!(
                    "{model_id} is not an added model; its files belong to their location"
                )));
            }
            let packages = projected.managed_packages.clone();
            let removed = !packages.is_empty();
            let freed_bytes = match removed {
                true => self.remover.remove_packages(packages, LoadedPackages::Stop).await?,
                false => 0,
            };
            // Clean up any PerchCore-owned drafters no remaining model references.
            let mut total_freed = freed_bytes;
            if let Ok(unused_drafters) = self.resolver.unused_drafter_packages() {
                for package_id in unused_drafters {
                    if self.resolver.drafter_prune_refusal(&package_id).ok().flatten().is_none()
                        && let Ok(freed) = self
                            .remover
                            .remove_packages(vec![package_id], LoadedPackages::Keep)
                            .await
                    {
                        total_freed = total_freed.saturating_add(freed);
                    }
                }
            }
            Ok(LocalModelRemoval {
                model_id,
                removed,
                freed_bytes: total_freed,
            })
        })
    }

    fn prune_drafters(&self) -> BoxFuture<'_, Result<DrafterPruning, InventoryError>> {
        Box::pin(async move {
            self.inventory().ensure_installed_model_inventory().await?;
            let unused = self.resolver.unused_drafter_packages()?;
            let mut removed = Vec::new();
            let mut freed_bytes = 0_u64;
            for package_id in unused {
                if let Some(reason) = self.resolver.drafter_prune_refusal(&package_id)? {
                    tracing::warn!(package_id = %package_id.0, reason, "drafter pruning kept a package it may not delete");
                    continue;
                }
                match self.remover.remove_packages(vec![package_id.clone()], LoadedPackages::Keep).await {
                    Ok(freed) => {
                        freed_bytes = freed_bytes.saturating_add(freed);
                        removed.push(package_id);
                    }
                    Err(InventoryError::Loaded(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            Ok(DrafterPruning {
                removed,
                freed_bytes,
            })
        })
    }

    fn watch_local(&self) -> BoxStream<'static, ModelDomainInvalidation> {
        let receiver = self.resolver.local.changes.subscribe();
        let initial = self.resolver.local_revision().unwrap_or_default();
        domain_changes(initial, receiver)
    }
}
