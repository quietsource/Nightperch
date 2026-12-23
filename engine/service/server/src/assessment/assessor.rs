//! Per-target model assessment: exact material resolution, the per-profile cache, deduplication
//! of concurrent equivalent work, and the engine's analytical assessment on the blocking pool.
//!
//! Assessment reads only GGUF headers (the release catalog's header bundle before download,
//! installed files after), opens no device and loads no model.

use std::path::PathBuf;
use std::sync::Arc;

use futures_util::future::BoxFuture;

use perchcore_engine::assessment::{
    AssessmentSetup, AssessmentStructure, ContextRungAssessment,
    DrafterVerdict as EngineDrafterVerdict, HeaderExtent as EngineHeaderExtent,
    ModelAssessment as EngineAssessment, ModelAssessmentError,
    ModelCapabilities as EngineCapabilities, ModelExecution, ModelPackagePaths,
    ModelResidency as EngineResidency, Performance, PreparedModelAssessment,
    ProjectorVerdict as EngineProjectorVerdict, SpeculativeMethod as EngineSpeculativeMethod,
    assess_context_rungs, assess_tight_fit_context, context_rungs,
    finish_model_assessment_at_tiers, header_refusal, prepare_model_assessment,
    prepare_model_assessment_from,
};
use perchcore_artifacts::gguf::{Directory, HeaderSource};
use perchcore_engine::error::{UnsupportedModel, UnsupportedReason as EngineUnsupportedReason};
use perchcore_engine::fingerprint::ModelFingerprint as EngineModelFingerprint;
use perchcore_engine::options::{ModelMethod, PROFILE_SEQUENCES};
use perchcore_executor::assessment::{DomainFit, ExecutionFit, ExecutionShortfall, PerformanceEstimate};
use perchcore_service_contracts::models::{
    AssessmentEnvironmentId, ColdExperts, ContextChoice, DrafterVerdict, DrafterWithheldReason,
    InstalledModelPackages as _, KernelStatic, KnownUnsupportedReason, MemoryAssessment,
    MemoryBreakdown, ModelAssessment, ModelAssessmentId, ModelAssessmentProfile, ModelBundleInput,
    ModelCapabilities, ModelFailure, ModelFingerprint, ModelPackageOperand, ModelPerformance,
    ModelPlacement, ModelReasoningCapabilities, ModelResidency, ModelServingConfiguration,
    PerformanceEvidence, ProjectorVerdict, ResolvedServableModelBundle, ServableModelBundle,
    SpeculativeDraftSource, SpeculativeDraftSourceInput, SpeculativeMethod, StreamedBank,
    StreamedBankParts, TightFitContext, UnsupportedReason, WeightTypeCount,
};
use perchcore_service_contracts::{ComponentRole, InventoryError, MemoryDomainId, ResolvedModel};
use perchcore_service_models::{
    CachedModelAssessment, HeaderExtent, HeaderVerdicts, ManagedModelStore, ModelDomainResolver,
    ReleaseBundleHeaders, ReleaseCatalog, ServableModelBundleKey,
    servable_model_bundle_key_for_bundle,
};
use sha2::{Digest, Sha256};

use super::environment::AssessmentEnvironment;

/// The service's performance depths: 25K, 50K and 75K where the context admits them, then the
/// full context. ACN ranking reads `min(50_000, context)`, which this set contains. A profile
/// asks for the depths of its ceiling; a model is estimated at those of the context it is served
/// at.
pub fn performance_depths(context_length: u32) -> Vec<u32> {
    let mut depths = [25_000, 50_000, 75_000]
        .into_iter()
        .filter(|depth| *depth < context_length)
        .collect::<Vec<_>>();
    depths.push(context_length);
    depths
}

/// One exact unit of assessment work: an environment, a resolved bundle and one profile.
#[derive(Clone)]
pub struct AssessmentWork {
    pub key: AssessmentWorkKey,
    pub environment: Arc<AssessmentEnvironment>,
    pub profile: ModelAssessmentProfile,
    pub configuration: ModelServingConfiguration,
}

pub type PreparationResult = Result<Arc<PreparedModelAssessment>, ModelFailure>;

fn preparation_failure(error: ModelAssessmentError) -> ModelFailure {
    inventory_model_failure(preparation_error(error))
}

/// An engine failure that produced no verdict. Material that is truncated or not a GGUF is never
/// worth retrying; other failures may be.
pub(crate) fn preparation_error(error: ModelAssessmentError) -> InventoryError {
    let (code, retryable) = match &error {
        ModelAssessmentError::Artifact(artifact) if artifact.unreadable() => {
            ("unreadable_artifact", false)
        }
        _ => ("assessment_failed", true),
    };
    InventoryError::ModelOperation {
        code: code.to_owned(),
        message: error.to_string(),
        retryable,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AssessmentWorkKey(pub String);

impl AssessmentWorkKey {
    pub fn new(
        environment: &AssessmentEnvironmentId,
        bundle: &ServableModelBundleKey,
        profile: &ModelAssessmentProfile,
    ) -> Self {
        Self(
            serde_json::to_string(&(&environment.0, &bundle.0, profile))
                .expect("assessment work identity is serializable"),
        )
    }
}

pub struct AssessmentOutcome {
    pub key: AssessmentWorkKey,
    pub result: Result<CachedModelAssessment, ModelFailure>,
}

const MAX_PREPARATION_CACHE_ENTRIES: usize = 256;

static LOADS_IN_PROGRESS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Held while a model is being loaded: catalog sizing below the frontier tier waits, so the
/// load a person is watching does not compete with it for CPU, memory and disk.
pub(crate) struct LoadInProgress;

impl LoadInProgress {
    pub(crate) fn begin() -> Self {
        LOADS_IN_PROGRESS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self
    }
}

impl Drop for LoadInProgress {
    fn drop(&mut self) {
        LOADS_IN_PROGRESS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Strict 4-tier priority ordering for model assessment and preparation CPU work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AssessmentPriority {
    /// Live Explore/Search, card expand/hover, ListContextRungs, ListDrafterCandidates, model load.
    Interactive = 0,
    /// Ready local models + top-ECI global & top-3 US catalog ladders + their drafter fits.
    CatalogFrontier = 1,
    /// Remaining lower-ECI catalog ladders, tail refinish, custom enrichment.
    BackgroundCatalog = 2,
    /// Concurrency-1 background Popular HF warming; yields to all higher tiers.
    IdleDrip = 3,
}

impl AssessmentPriority {
    const TIERS: [Self; 4] = [
        Self::Interactive,
        Self::CatalogFrontier,
        Self::BackgroundCatalog,
        Self::IdleDrip,
    ];

    #[inline]
    const fn index(self) -> usize {
        self as usize
    }
}

struct SchedulerState {
    active_total: usize,
    active_background: usize,
    active_idle_drip: usize,
    waiters: [std::collections::VecDeque<tokio::sync::oneshot::Sender<SchedulerPermit>>; 4],
}

impl SchedulerState {
    fn has_live_waiters(&mut self, tier: usize) -> bool {
        let queue = &mut self.waiters[tier];
        while queue
            .front()
            .is_some_and(tokio::sync::oneshot::Sender::is_closed)
        {
            queue.pop_front();
        }
        !queue.is_empty()
    }

    fn has_higher_waiter(&mut self, priority: AssessmentPriority) -> bool {
        (0..priority.index()).any(|tier| self.has_live_waiters(tier))
    }

    fn can_admit(
        &mut self,
        priority: AssessmentPriority,
        background_concurrency: usize,
        total_cap: usize,
    ) -> bool {
        if self.active_total >= total_cap || self.has_higher_waiter(priority) {
            return false;
        }
        match priority {
            AssessmentPriority::Interactive => true,
            AssessmentPriority::CatalogFrontier | AssessmentPriority::BackgroundCatalog => {
                self.active_background < background_concurrency
            }
            AssessmentPriority::IdleDrip => {
                self.active_background < background_concurrency && self.active_idle_drip == 0
            }
        }
    }

    fn record_admit(&mut self, priority: AssessmentPriority) {
        self.active_total += 1;
        if priority != AssessmentPriority::Interactive {
            self.active_background += 1;
        }
        if priority == AssessmentPriority::IdleDrip {
            self.active_idle_drip += 1;
        }
    }

    fn record_release(&mut self, priority: AssessmentPriority) {
        self.active_total -= 1;
        if priority != AssessmentPriority::Interactive {
            self.active_background -= 1;
        }
        if priority == AssessmentPriority::IdleDrip {
            self.active_idle_drip -= 1;
        }
    }
}

/// Single-owner 4-tier priority scheduler for assessment work:
/// - Background tiers (`CatalogFrontier`, `BackgroundCatalog`, `IdleDrip`) never exceed
///   `background_concurrency`.
/// - `Interactive` strictly dequeues ahead of lower tiers and may use up to `total_cap`
///   (`(background_concurrency + 1).min(quota)`), giving live user requests a reserved fast lane
///   even when `background_concurrency == 1`.
/// - `IdleDrip` is strictly capped at concurrency 1 and only admitted when no higher-tier waiter
///   is queued.
pub(crate) struct AssessmentScheduler {
    background_concurrency: usize,
    total_cap: usize,
    state: std::sync::Mutex<SchedulerState>,
}

/// RAII permit owned by an admitted task (or in flight inside a wakeup oneshot channel). Dropping it
/// always releases the slot and wakes the highest-priority eligible waiter without leaking permits
/// on caller cancellation.
pub(crate) struct SchedulerPermit {
    scheduler: Option<Arc<AssessmentScheduler>>,
    priority: AssessmentPriority,
}

impl SchedulerPermit {
    fn defuse(mut self) {
        self.scheduler = None;
    }
}

impl Drop for SchedulerPermit {
    fn drop(&mut self) {
        if let Some(scheduler) = self.scheduler.take() {
            scheduler.release(self.priority);
        }
    }
}

impl AssessmentScheduler {
    pub(crate) fn new(background_concurrency: usize, total_cap: usize) -> Arc<Self> {
        let background_concurrency = background_concurrency.max(1);
        let total_cap = total_cap.max(background_concurrency);
        Arc::new(Self {
            background_concurrency,
            total_cap,
            state: std::sync::Mutex::new(SchedulerState {
                active_total: 0,
                active_background: 0,
                active_idle_drip: 0,
                waiters: std::array::from_fn(|_| std::collections::VecDeque::new()),
            }),
        })
    }

    pub(crate) fn for_host() -> Arc<Self> {
        let budget = crate::machine_budget::MachineBudget::host();
        let quota = budget
            .share(crate::machine_budget::Duty::Serving)
            .get()
            .get();
        let background_concurrency = budget.service_split().assessment_concurrency.get();
        let total_cap = (background_concurrency + 1).min(quota).max(1);
        Self::new(background_concurrency, total_cap)
    }

    pub(crate) async fn acquire(
        self: &Arc<Self>,
        priority: AssessmentPriority,
    ) -> SchedulerPermit {
        // A load never waits on these two tiers, so holding them back cannot deadlock it.
        while priority >= AssessmentPriority::BackgroundCatalog
            && LOADS_IN_PROGRESS.load(std::sync::atomic::Ordering::SeqCst) > 0
        {
            tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        }
        let rx = {
            let mut state = self
                .state
                .lock()
                .expect("assessment scheduler lock poisoned");
            if !state.has_live_waiters(priority.index())
                && state.can_admit(priority, self.background_concurrency, self.total_cap)
            {
                state.record_admit(priority);
                return SchedulerPermit {
                    scheduler: Some(Arc::clone(self)),
                    priority,
                };
            }
            let (tx, rx) = tokio::sync::oneshot::channel();
            state.waiters[priority.index()].push_back(tx);
            rx
        };
        rx.await
            .expect("assessment scheduler waiter sender dropped without waking")
    }

    fn release(self: &Arc<Self>, priority: AssessmentPriority) {
        let mut state = self
            .state
            .lock()
            .expect("assessment scheduler lock poisoned");
        state.record_release(priority);
        dispatch_locked(self, &mut state);
    }

}

fn dispatch_locked(scheduler: &Arc<AssessmentScheduler>, state: &mut SchedulerState) {
    for priority in AssessmentPriority::TIERS {
        loop {
            if !state.can_admit(
                priority,
                scheduler.background_concurrency,
                scheduler.total_cap,
            ) {
                break;
            }
            let Some(tx) = state.waiters[priority.index()].pop_front() else {
                break;
            };
            if tx.is_closed() {
                continue;
            }
            state.record_admit(priority);
            let permit = SchedulerPermit {
                scheduler: Some(Arc::clone(scheduler)),
                priority,
            };
            if let Err(returned) = tx.send(permit) {
                returned.defuse();
                state.record_release(priority);
            }
        }
    }
}

/// Assesses resolved targets in the current environment: one structure, under whatever the
/// measurement job has stored of the machine.
pub struct ModelAssessor {
    models: Arc<ManagedModelStore>,
    model_domains: Arc<ModelDomainResolver>,
    release_catalog: Arc<ReleaseCatalog>,
    environment: tokio::sync::watch::Sender<Arc<AssessmentEnvironment>>,
    work_gates: super::KeyedGate<String>,
    /// Shared per-(structure, bundle) preparation cache so the assessment pool, candidate drafter
    /// checks and post-measurement refinishes never prepare the same bundle twice.
    preparations: std::sync::Mutex<
        super::BoundedMap<
            (Arc<str>, ServableModelBundleKey),
            Arc<tokio::sync::OnceCell<Arc<PreparedModelAssessment>>>,
        >,
    >,
    /// Shared concurrency cap across all background assessment loops (catalog assessment,
    /// post-measurement refinish, Explore drafter fits, and custom-model enrichment) so
    /// concurrent subscribers cannot fan out and saturate desktop CPUs.
    background_concurrency: usize,
    background_scheduler: Arc<AssessmentScheduler>,
    /// Single-owner 4-tier priority scheduler for synchronous engine assessment closures
    /// (`prepare_model_assessment*`, `finish_model_assessment_at_tiers`, `assess_tight_fit_context`,
    /// `assess_context_rungs`). Kept separate from `background_scheduler` so leaf preparations
    /// never deadlock when invoked from background tasks that already hold a background permit.
    preparation_scheduler: Arc<AssessmentScheduler>,
}

impl ModelAssessor {
    /// The assessor of targets in `environment`.
    pub fn new(
        models: Arc<ManagedModelStore>,
        model_domains: Arc<ModelDomainResolver>,
        release_catalog: Arc<ReleaseCatalog>,
        environment: Arc<AssessmentEnvironment>,
    ) -> Self {
        let (environment, _) = tokio::sync::watch::channel(environment);
        let background_concurrency = super::background_assessment_concurrency();
        Self {
            models,
            model_domains,
            release_catalog,
            environment,
            work_gates: super::KeyedGate::new(),
            preparations: std::sync::Mutex::new(super::BoundedMap::new(
                MAX_PREPARATION_CACHE_ENTRIES,
            )),
            background_concurrency,
            background_scheduler: AssessmentScheduler::new(
                background_concurrency,
                background_concurrency,
            ),
            preparation_scheduler: AssessmentScheduler::for_host(),
        }
    }

    /// Maximum concurrent background assessment tasks allowed across all pools sharing this
    /// assessor.
    pub(crate) fn background_concurrency(&self) -> usize {
        self.background_concurrency
    }

    /// Acquire one permit from the shared background assessment scheduler at `priority`.
    pub(crate) async fn acquire_background_permit(
        &self,
        priority: AssessmentPriority,
    ) -> SchedulerPermit {
        self.background_scheduler.acquire(priority).await
    }

    /// Execute one synchronous engine assessment closure (`prepare_model_assessment*`,
    /// `finish_model_assessment_at_tiers`, `assess_tight_fit_context`, `assess_context_rungs`) on
    /// the blocking pool under `preparation_scheduler` at `priority`.
    pub(crate) async fn run_preparation_with_priority<T, F>(
        &self,
        priority: AssessmentPriority,
        work: F,
    ) -> T
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        run_with_preparation_permit(&self.preparation_scheduler, priority, work).await
    }

    /// Execute one synchronous engine assessment closure under `preparation_scheduler` at
    /// `priority`, aborting immediately without consuming CPU if `cancelled` is set before
    /// queuing, after waking, or inside the blocking closure before calling `work`.
    pub(crate) async fn run_preparation_cancellable_with_priority<T, F>(
        &self,
        priority: AssessmentPriority,
        cancelled: &Arc<std::sync::atomic::AtomicBool>,
        work: F,
    ) -> Option<T>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        run_with_preparation_permit_cancellable(
            &self.preparation_scheduler,
            priority,
            cancelled,
            work,
        )
        .await
    }

    /// The environment new work is assessed in.
    pub fn environment(&self) -> Arc<AssessmentEnvironment> {
        Arc::clone(&self.environment.borrow())
    }

    /// Observe transitions to new assessment environments (such as when hardware measurements
    /// finish and [`Self::adopt`] moves the assessor to a measured environment).
    pub fn watch_environment(&self) -> tokio::sync::watch::Receiver<Arc<AssessmentEnvironment>> {
        self.environment.subscribe()
    }

    /// Assess new work under `stored`, what the stored records give assessment now
    /// ([`AssessmentEnvironment::stored`]). The new environment when its identity differs from
    /// the current one's; `None` when the records change nothing of it.
    pub fn adopt(&self, stored: AssessmentSetup) -> Option<Arc<AssessmentEnvironment>> {
        let mut moved = None;
        self.environment.send_if_modified(|current| {
            let next = current.stored(stored);
            let changed = next.id != current.id;
            let next = Arc::new(next);
            if changed {
                moved = Some(Arc::clone(&next));
            }
            *current = next;
            changed
        });
        moved
    }

    pub fn models(&self) -> &Arc<ManagedModelStore> {
        &self.models
    }

    pub fn release_catalog(&self) -> &Arc<ReleaseCatalog> {
        &self.release_catalog
    }

    /// Release cached model preparations and decompressed release planner headers,
    /// then ask the platform allocator to return freed pages to the OS so
    /// `perchcore-main` does not hold gigabytes of stale planning graphs when a
    /// worker measures available RAM.
    pub fn release_caches(&self) {
        {
            let mut cells = self
                .preparations
                .lock()
                .expect("assessment preparations lock poisoned");
            cells.clear();
        }
        self.release_catalog.release_cached_headers();
        crate::allocator::release_now();
    }

    /// Resolve a bundle's exact material: release headers for a catalog bundle, installed files
    /// or source-backed previews for everything else.
    pub fn resolve_material<'a>(
        &'a self,
        bundle: ServableModelBundle,
    ) -> BoxFuture<'a, Result<ResolvedServableModelBundle, InventoryError>> {
        Box::pin(async move {
            let bundle_key = servable_model_bundle_key_for_bundle(&bundle);
            self.resolve(&bundle_key, bundle).await
        })
    }

    /// Whether `subject`'s configuration still waits on its Explore drafter's fit.
    pub fn awaits_explore_drafter_fit(
        &self,
        subject: &perchcore_service_contracts::models::ModelAssessmentSubject,
    ) -> bool {
        self.model_domains.awaits_explore_drafter_fit(subject)
    }

    /// Whether `subject`'s configuration still waits on its automatic drafter fit at its current
    /// configured context choice.
    pub fn awaits_drafter_fit(
        &self,
        subject: &perchcore_service_contracts::models::ModelAssessmentSubject,
    ) -> bool {
        self.model_domains.awaits_drafter_fit(subject)
    }

    /// Why `model_id` is currently withheld from using its recommended drafter, if withheld.
    pub fn model_drafter_withheld_reason(
        &self,
        model_id: &perchcore_service_contracts::models::ModelId,
    ) -> Option<DrafterWithheldReason> {
        self.model_domains.model_drafter_withheld_reason(model_id)
    }

    /// Whether `model_id` is currently withheld from using its recommended drafter.
    pub fn model_drafter_withheld(
        &self,
        model_id: &perchcore_service_contracts::models::ModelId,
    ) -> bool {
        self.model_domains.model_drafter_withheld(model_id)
    }

    /// The serving context choice configured for `model_id` (`Auto` when none is set).
    pub fn model_context_choice(
        &self,
        model_id: &perchcore_service_contracts::models::ModelId,
    ) -> ContextChoice {
        self.model_domains.model_context_choice(model_id)
    }

    pub fn configuration_for(
        &self,
        subject: &perchcore_service_contracts::models::ModelAssessmentSubject,
    ) -> Result<ModelServingConfiguration, InventoryError> {
        self.model_domains.assessment_configuration(subject)
    }

    /// The work of assessing `configuration` at `profile` and `context_choice` in `environment`.
    pub fn work_for(
        environment: &Arc<AssessmentEnvironment>,
        configuration: ModelServingConfiguration,
        profile: perchcore_service_contracts::models::ServingProfile,
        context_choice: ContextChoice,
    ) -> AssessmentWork {
        let profile = ModelAssessmentProfile {
            performance_context_tokens: performance_depths(profile.context_length),
            profile,
            context_choice,
        };
        let bundle = servable_model_bundle_key_for_bundle(&configuration.bundle);
        AssessmentWork {
            key: AssessmentWorkKey::new(&environment.id, &bundle, &profile),
            environment: Arc::clone(environment),
            profile,
            configuration,
        }
    }

    /// Evaluate every selectable context rung for `bundle` in the current environment, reusing the
    /// preparation cache.
    pub(crate) async fn assess_rungs_for_bundle(
        &self,
        bundle: ServableModelBundle,
        priority: AssessmentPriority,
    ) -> Result<Option<(u32, Vec<ContextRungAssessment>)>, InventoryError> {
        let environment = self.environment();
        let prepared = Box::pin(self.prepare_bundle_cached_with_priority(
            &environment,
            bundle,
            priority,
        ))
        .await
        .map_err(|failure| InventoryError::ModelOperation {
            code: failure.code,
            message: failure.message,
            retryable: failure.retryable,
        })?;
        self.assess_rungs_prepared(prepared, environment, priority)
            .await
    }

    pub(crate) fn preparation_cell(
        &self,
        key: &(Arc<str>, ServableModelBundleKey),
    ) -> Arc<tokio::sync::OnceCell<Arc<PreparedModelAssessment>>> {
        let mut cells = self
            .preparations
            .lock()
            .expect("assessment preparations lock poisoned");
        Arc::clone(
            cells.get_or_insert_with(key.clone(), || Arc::new(tokio::sync::OnceCell::new())),
        )
    }

    /// Resolve and prepare `bundle` on `environment`'s structure at `priority`, reusing any prior
    /// preparation for `(environment.structure_id, bundle_key)` and deduplicating concurrent work.
    pub async fn prepare_bundle_cached_with_priority(
        &self,
        environment: &AssessmentEnvironment,
        bundle: ServableModelBundle,
        priority: AssessmentPriority,
    ) -> PreparationResult {
        let bundle_key = servable_model_bundle_key_for_bundle(&bundle);
        let cache_key = (Arc::clone(&environment.structure_id), bundle_key.clone());
        let cell = self.preparation_cell(&cache_key);
        let structure = Arc::clone(&environment.setup.structure);
        let result = cell
            .get_or_try_init(|| {
                self.prepare_bundle_uncached(structure, bundle_key, bundle, priority)
            })
            .await
            .map(Arc::clone);
        if result.is_err() {
            let mut cells = self
                .preparations
                .lock()
                .expect("assessment preparations lock poisoned");
            if cells
                .get(&cache_key)
                .is_some_and(|cached| Arc::ptr_eq(cached, &cell))
            {
                cells.remove(&cache_key);
            }
        }
        result
    }

    /// Resolve and prepare one bundle from its headers on `structure`, all a preparation reads
    /// of its environment.
    async fn prepare_bundle_uncached(
        &self,
        structure: Arc<AssessmentStructure>,
        bundle_key: ServableModelBundleKey,
        bundle: ServableModelBundle,
        priority: AssessmentPriority,
    ) -> PreparationResult {
        if let Some(headers) = self
            .release_catalog
            .bundle_headers(&bundle)
            .map_err(assessment_drop_failure)?
        {
            let package =
                engine_release_material(&bundle, &headers).map_err(assessment_drop_failure)?;
            let prepared = self
                .run_preparation_with_priority(priority, move || {
                    prepare_model_assessment_from(&package, &headers, &structure)
                })
                .await
                .map_err(preparation_failure)?;
            return Ok(Arc::new(prepared));
        }
        let resolved = self
            .resolve(&bundle_key, bundle)
            .await
            .map_err(assessment_drop_failure)?;
        let package = engine_material(&resolved).map_err(assessment_drop_failure)?;
        let prepared = self
            .run_preparation_with_priority(priority, move || {
                // The resolved material (a catalog bundle's materialized headers) lives until
                // preparation has read it.
                let _material = resolved;
                prepare_model_assessment(&package, &structure)
            })
            .await
            .map_err(preparation_failure)?;
        Ok(Arc::new(prepared))
    }

    /// Prepare `paths` against `headers` on `structure`, also returning the target's training
    /// context length when the model is unsupported.
    pub(crate) fn prepare_from_headers(
        paths: &ModelPackagePaths,
        headers: &dyn HeaderSource,
        structure: &AssessmentStructure,
    ) -> Result<(PreparedModelAssessment, u32), InventoryError> {
        let prepared =
            prepare_model_assessment_from(paths, headers, structure).map_err(preparation_error)?;
        let fallback_context = match &prepared {
            PreparedModelAssessment::Unsupported { .. } => match headers.header(paths.target()) {
                Ok(header) => {
                    perchcore_service_models::gguf::training_context_length(&header.directory)
                        .unwrap_or_default()
                }
                Err(perchcore_artifacts::Error::UnknownTensorTypes { directory, .. }) => {
                    perchcore_service_models::gguf::training_context_length(&directory)
                        .unwrap_or_default()
                }
                Err(
                    perchcore_artifacts::Error::Invalid(_)
                    | perchcore_artifacts::Error::Split(_)
                    | perchcore_artifacts::Error::Truncated { .. }
                    | perchcore_artifacts::Error::AmbiguousProjectors(_)
                    | perchcore_artifacts::Error::ShortPayload
                    | perchcore_artifacts::Error::TrailingPayload,
                ) => 0,
                Err(
                    error @ (perchcore_artifacts::Error::Io(_)
                    | perchcore_artifacts::Error::PayloadRead { .. }
                    | perchcore_artifacts::Error::DamagedPayload { .. }
                    | perchcore_artifacts::Error::DigestOfNonText),
                ) => return Err(preparation_error(ModelAssessmentError::Artifact(error))),
            },
            PreparedModelAssessment::Planned { .. } => 0,
        };
        Ok((prepared, fallback_context))
    }

    /// One attempt at `work` at [`AssessmentPriority::Interactive`] (for on-demand serving/load
    /// paths). `Ok` carries the target's terminal disposition; `Err` is an operational failure the
    /// pool records as `Dropped`.
    pub async fn assess(&self, work: AssessmentWork) -> Result<AssessmentOutcome, InventoryError> {
        self.assess_with_priority(work, AssessmentPriority::Interactive)
            .await
    }

    /// One attempt at `work` scheduled at `priority`. `Ok` carries the target's terminal
    /// disposition; `Err` is an operational failure the pool records as `Dropped`.
    pub async fn assess_with_priority(
        &self,
        work: AssessmentWork,
        priority: AssessmentPriority,
    ) -> Result<AssessmentOutcome, InventoryError> {
        let AssessmentWork {
            key,
            environment,
            profile,
            configuration,
        } = work;
        let bundle_key = servable_model_bundle_key_for_bundle(&configuration.bundle);
        // The exact work identity is the assessment's identity, so it keys the cache.
        let evidence = key.0.clone();
        if let Some(cached) = self.read_cached_assessment(&evidence).await {
            return Ok(AssessmentOutcome {
                key,
                result: Ok(cached),
            });
        }
        // Serialize misses for one exact target in one environment; a waiter rechecks the cache
        // after admission so overlapping equivalent work reuses the owner's result.
        let gate_key = serde_json::to_string(&(&bundle_key.0, &environment.id.0))
            .expect("assessment gate identity is serializable");
        let _gate = self.work_gates.lock(gate_key).await;
        if let Some(cached) = self.read_cached_assessment(&evidence).await {
            return Ok(AssessmentOutcome {
                key,
                result: Ok(cached),
            });
        }
        let prepared = match Box::pin(self.prepare_bundle_cached_with_priority(
            &environment,
            configuration.bundle,
            priority,
        ))
        .await
        {
            Ok(prepared) => prepared,
            Err(failure) => {
                return Ok(AssessmentOutcome {
                    key,
                    result: Err(failure),
                });
            }
        };
        let assessed = Box::pin(assess_prepared(
            &self.preparation_scheduler,
            priority,
            prepared,
            &bundle_key,
            profile,
            environment,
        ))
        .await?;
        let assessed = Box::pin(self.write_cached_assessment(evidence, assessed)).await;
        Ok(AssessmentOutcome {
            key,
            result: Ok(assessed),
        })
    }

    async fn read_cached_assessment(&self, evidence: &str) -> Option<CachedModelAssessment> {
        let models = Arc::clone(&self.models);
        let evidence = evidence.to_owned();
        perchcore_service_utils::blocking::run(move || models.read_model_assessment(&evidence)).await
    }

    async fn write_cached_assessment(
        &self,
        evidence: String,
        assessed: CachedModelAssessment,
    ) -> CachedModelAssessment {
        let models = Arc::clone(&self.models);
        perchcore_service_utils::blocking::run(move || {
            models.write_model_assessment(&evidence, &assessed);
            assessed
        })
        .await
    }

    /// The bundle's exact material: the release catalog's header bundle for catalog bundles,
    /// installed files for everything else.
    async fn resolve(
        &self,
        bundle_key: &ServableModelBundleKey,
        bundle: ServableModelBundle,
    ) -> Result<ResolvedServableModelBundle, InventoryError> {
        let release_catalog = Arc::clone(&self.release_catalog);
        let release_key = bundle_key.clone();
        let release =
            perchcore_service_utils::blocking::run(move || release_catalog.resolve_bundle(&release_key))
                .await?;
        match release {
            Some(resolved) => Ok(resolved),
            None => self.models.resolve_bundle(bundle_input(bundle)).await,
        }
    }
}

fn bundle_method(
    bundle: &ServableModelBundle,
    has_draft: bool,
) -> Result<ModelMethod, InventoryError> {
    match bundle {
        ServableModelBundle::Standalone { .. } => Ok(ModelMethod::Plain),
        ServableModelBundle::SpeculativeDecoding {
            draft_source,
            method,
            ..
        } => match (draft_source, method, has_draft) {
            (SpeculativeDraftSource::Embedded, SpeculativeMethod::Mtp, false) => {
                Ok(ModelMethod::Mtp)
            }
            (SpeculativeDraftSource::Separate { .. }, method, true) => Ok(match method {
                SpeculativeMethod::DFlash => ModelMethod::DFlash,
                SpeculativeMethod::DFlash2 => ModelMethod::DFlash2,
                SpeculativeMethod::DSpark => ModelMethod::DSpark,
                SpeculativeMethod::LiLiCorr => ModelMethod::LiLiCorr,
                SpeculativeMethod::Mtp => ModelMethod::Mtp,
            }),
            (SpeculativeDraftSource::Embedded, _, _) => Err(InventoryError::InvalidRequest(
                "an embedded draft is an MTP head; DFlash, DFlash2, DSpark and LiLiCorr need a separate draft"
                    .to_owned(),
            )),
            (SpeculativeDraftSource::Separate { .. }, _, false) => Err(InventoryError::Integrity(
                "a separate-draft bundle resolved without its draft".to_owned(),
            )),
        },
    }
}

fn engine_release_material(
    bundle: &ServableModelBundle,
    headers: &ReleaseBundleHeaders,
) -> Result<ModelPackagePaths, InventoryError> {
    let method = bundle_method(bundle, headers.draft().is_some())?;
    Ok(ModelPackagePaths {
        target_shards: headers.target_shards().to_vec(),
        projector: headers.projector().map(PathBuf::from),
        draft: headers.draft().map(PathBuf::from),
        method,
    })
}

/// The components the engine reads: the target GGUF (a split target by its first shard, beside
/// which the engine finds the others), its projector and a separate draft, with the method the
/// bundle declares. A standalone package is served plain, even when its file carries MTP heads:
/// heads are used only through a bundle that declares them. A speculative bundle declares its
/// method, and the engine rejects a draft that does not implement it rather than serving the
/// target plain.
pub(crate) fn engine_material(
    resolved: &ResolvedServableModelBundle,
) -> Result<ModelPackagePaths, InventoryError> {
    let method = bundle_method(&resolved.bundle, resolved.draft_model.is_some())?;
    let draft = match (&resolved.bundle, &resolved.draft_model) {
        (
            ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Separate { .. },
                ..
            },
            Some(draft),
        ) => Some(draft_weights(draft)?),
        _ => None,
    };
    let components = &resolved.target_model.components;
    let mut target_components = components
        .iter()
        .filter(|component| {
            matches!(
                component.role,
                ComponentRole::Weights | ComponentRole::Shard
            )
        })
        .collect::<Vec<_>>();
    target_components.sort_by_key(|component| (component.shard_index.unwrap_or(0), &component.path));
    let target_shards = target_components
        .into_iter()
        .map(|component| component.path.clone())
        .collect::<Vec<_>>();
    if target_shards.is_empty() {
        return Err(InventoryError::NotReady(
            "model has no runnable weights".to_owned(),
        ));
    }
    let projectors = components
        .iter()
        .filter(|component| component.role == ComponentRole::Projector)
        .map(|component| component.path.clone())
        .collect::<Vec<PathBuf>>();
    let projector = match projectors.as_slice() {
        [] => None,
        [projector] => Some(projector.clone()),
        _ => {
            return Err(InventoryError::InvalidRequest(
                "model resolves more than one projector".to_owned(),
            ));
        }
    };
    Ok(ModelPackagePaths {
        target_shards,
        projector,
        draft,
        method,
    })
}

/// A separate draft package's one GGUF.
fn draft_weights(draft: &ResolvedModel) -> Result<PathBuf, InventoryError> {
    let weights = draft
        .components
        .iter()
        .filter(|component| {
            matches!(
                component.role,
                ComponentRole::Weights | ComponentRole::Draft
            )
        })
        .map(|component| component.path.clone())
        .collect::<Vec<_>>();
    match weights.as_slice() {
        [path] => Ok(path.clone()),
        [] => Err(InventoryError::NotReady(
            "the draft has no runnable weights".to_owned(),
        )),
        _ => Err(InventoryError::InvalidRequest(
            "the draft resolves more than one weights file".to_owned(),
        )),
    }
}

impl ModelAssessor {
    pub(crate) async fn assess_rungs_prepared(
        &self,
        prepared: Arc<PreparedModelAssessment>,
        environment: Arc<AssessmentEnvironment>,
        priority: AssessmentPriority,
    ) -> Result<Option<(u32, Vec<ContextRungAssessment>)>, InventoryError> {
        let context_limit = match prepared.as_ref() {
            PreparedModelAssessment::Unsupported { .. } => return Ok(None),
            PreparedModelAssessment::Planned { facts, .. } => facts.context_limit,
        };
        let depths = performance_depths(context_limit);
        let engine_environment = Arc::clone(&environment);
        let rungs = self
            .run_preparation_with_priority(priority, move || {
                assess_context_rungs(&prepared, &engine_environment.setup, &depths, PROFILE_SEQUENCES)
            })
            .await
            .map_err(|error| InventoryError::ModelOperation {
                code: "assessment_failed".to_owned(),
                message: error.to_string(),
                retryable: true,
            })?;
        Ok(rungs.map(|rungs| (context_limit, rungs)))
    }
}

pub(crate) fn tiers_for_choice(
    prepared: &PreparedModelAssessment,
    context_choice: ContextChoice,
) -> Result<Option<Vec<u32>>, InventoryError> {
    let ContextChoice::Fixed { tokens } = context_choice else {
        return Ok(None);
    };
    let PreparedModelAssessment::Planned { facts, .. } = prepared else {
        return Ok(None);
    };
    let valid = context_rungs(facts.context_limit);
    if !valid.contains(&tokens) {
        return Err(InventoryError::InvalidRequest(format!(
            "{tokens} is not a supported context rung for this model (max {})",
            facts.context_limit
        )));
    }
    Ok(Some(vec![tokens]))
}

pub(crate) fn tight_fit_from_execution(execution: Option<ModelExecution>) -> Option<TightFitContext> {
    let ModelExecution::Fits { fit, residency } = execution? else {
        return None;
    };
    let samples = match &residency {
        EngineResidency::Resident { performance }
        | EngineResidency::Streamed { performance, .. } => match performance {
            Performance::Estimated(samples) => Some(samples.as_slice()),
            Performance::Pending | Performance::Unavailable { .. } => None,
        },
    };
    let estimated_tokens_per_second = samples.and_then(|samples| {
        samples
            .iter()
            .find(|sample| sample.context_tokens == fit.fit_context_tokens)
            .or_else(|| samples.last())
            .map(|sample| sample.tokens_per_second)
    });
    Some(TightFitContext {
        tokens: fit.fit_context_tokens,
        estimated_tokens_per_second,
    })
}

async fn assess_prepared(
    scheduler: &Arc<AssessmentScheduler>,
    priority: AssessmentPriority,
    prepared: Arc<PreparedModelAssessment>,
    bundle_key: &ServableModelBundleKey,
    profile: ModelAssessmentProfile,
    environment: Arc<AssessmentEnvironment>,
) -> Result<CachedModelAssessment, InventoryError> {
    let tiers_override = tiers_for_choice(&prepared, profile.context_choice)?;
    let depths = profile.performance_context_tokens.clone();
    let check_tight_fit = profile.context_choice.is_auto();
    let engine_environment = Arc::clone(&environment);
    let started = std::time::Instant::now();
    let assessed = run_with_preparation_permit(scheduler, priority, move || {
        let setup = &engine_environment.setup;
        let outcome = finish_model_assessment_at_tiers(
            &prepared,
            setup,
            tiers_override.as_deref(),
            &depths,
            PROFILE_SEQUENCES,
        )?;
        let tight_fit = if check_tight_fit
            && matches!(
                outcome,
                EngineAssessment::Assessed {
                    execution: ModelExecution::DoesNotFit(_),
                    ..
                }
            ) {
            assess_tight_fit_context(&prepared, setup, &depths, PROFILE_SEQUENCES)?
        } else {
            None
        };
        Ok::<_, ModelAssessmentError>((outcome, tight_fit))
    })
    .await;
    tracing::info!(
        target.id = %bundle_key.0,
        assessment_microseconds = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
        outcome = if assessed.is_ok() { "assessed" } else { "failed" },
        "engine model assessment completed"
    );
    if let Err(error) = &assessed {
        tracing::warn!(
            target.id = %bundle_key.0,
            %error,
            "engine model assessment failed"
        );
    }
    let (assessed, tight_fit) = assessed.map_err(|error| InventoryError::ModelOperation {
        code: "assessment_failed".to_owned(),
        message: error.to_string(),
        retryable: true,
    })?;
    model_assessment_with_tight_fit(
        assessed,
        tight_fit_from_execution(tight_fit),
        bundle_key,
        profile,
        &environment,
    )
}

/// Map the engine's complete result onto the service contract.
pub(crate) fn model_assessment(
    assessed: EngineAssessment,
    bundle_key: &ServableModelBundleKey,
    requested: ModelAssessmentProfile,
    environment: &AssessmentEnvironment,
) -> Result<CachedModelAssessment, InventoryError> {
    model_assessment_with_tight_fit(assessed, None, bundle_key, requested, environment)
}

pub(crate) fn model_assessment_with_tight_fit(
    assessed: EngineAssessment,
    tight_fit_context: Option<TightFitContext>,
    bundle_key: &ServableModelBundleKey,
    requested: ModelAssessmentProfile,
    environment: &AssessmentEnvironment,
) -> Result<CachedModelAssessment, InventoryError> {
    let (facts, execution) = match assessed {
        EngineAssessment::Unsupported {
            unsupported,
            fingerprint,
        } => {
            return Ok(unsupported_model(
                requested,
                unsupported,
                fingerprint.as_ref().map(model_fingerprint),
            ));
        }
        EngineAssessment::Assessed { facts, execution } => (facts, execution),
    };
    if facts.context_limit != requested.profile.context_length {
        return Err(InventoryError::ModelOperation {
            code: "assessment_context_mismatch".to_owned(),
            message: format!(
                "the engine serves {} context tokens but the profile names {}",
                facts.context_limit, requested.profile.context_length
            ),
            retryable: false,
        });
    }
    let projector = projector_verdict(facts.projector);
    let drafter = drafter_verdict(facts.drafter);
    let assessment_id = assessment_id(bundle_key, &requested, &environment.id);
    let profile = requested.profile;
    let assessment = match execution {
        ModelExecution::Fits {
            fit:
                ExecutionFit {
                    fit_context_tokens,
                    domains,
                    breakdown,
                    placement,
                    ..
                },
            residency,
        } => ModelAssessment::Fits {
            profile,
            served: perchcore_service_contracts::models::ServingProfile {
                context_length: fit_context_tokens,
            },
            assessment_id,
            memory: memory_assessments(&domains, environment),
            memory_breakdown: MemoryBreakdown {
                weights_bytes: breakdown.weights_bytes,
                context_bytes: breakdown.context_bytes,
                overhead_bytes: breakdown.overhead_bytes,
            },
            placement: map_model_placement(&placement, facts.mesh.as_ref()),
            residency: model_residency(residency, &performance_depths(fit_context_tokens))?,
            projector,
            drafter,
        },
        ModelExecution::DoesNotFit(ExecutionShortfall {
            fit_context_tokens,
            domains,
            limiting,
            deficit_bytes,
        }) => ModelAssessment::DoesNotFit {
            profile,
            shortfall: perchcore_service_contracts::models::ServingProfile {
                context_length: fit_context_tokens,
            },
            assessment_id,
            memory: memory_assessments(&domains, environment),
            limiting_resource: domain_id(limiting, environment).as_str().to_owned(),
            deficit_bytes: deficit_bytes.get(),
            projector,
            drafter,
            tight_fit_context,
        },
    };
    Ok(CachedModelAssessment {
        capabilities: capabilities(facts.capabilities),
        template_fingerprint: facts.template_fingerprint,
        fingerprint: facts.fingerprint.as_ref().map(model_fingerprint),
        profile: assessment,
    })
}

/// A package the engine cannot execute has no engine-derived capabilities or template.
fn unsupported_reason(reason: EngineUnsupportedReason) -> UnsupportedReason {
    UnsupportedReason::Known(match reason {
        EngineUnsupportedReason::Architecture { architecture } => {
            KnownUnsupportedReason::Architecture { architecture }
        }
        EngineUnsupportedReason::WeightTypes { types } => KnownUnsupportedReason::WeightTypes {
            types: types
                .into_iter()
                .map(|count| WeightTypeCount {
                    ggml_type: count.ggml_type,
                    tensor_count: count.tensor_count,
                })
                .collect(),
        },
        EngineUnsupportedReason::RopeScaling { kind } => {
            KnownUnsupportedReason::RopeScaling { kind }
        }
        EngineUnsupportedReason::UnrecognizedTensor { name } => {
            KnownUnsupportedReason::UnrecognizedTensor { name }
        }
        EngineUnsupportedReason::UnrecognizedMetadata { key } => {
            KnownUnsupportedReason::UnrecognizedMetadata { key }
        }
        EngineUnsupportedReason::Tokenizer { model, pre } => {
            KnownUnsupportedReason::Tokenizer { model, pre }
        }
        EngineUnsupportedReason::MissingMetadata { key } => {
            KnownUnsupportedReason::MissingMetadata { key }
        }
        EngineUnsupportedReason::ChatTemplate => KnownUnsupportedReason::ChatTemplate,
        EngineUnsupportedReason::KernelDomain {
            backend,
            entry,
            elements: _,
            statics,
        } => KnownUnsupportedReason::KernelDomain {
            backend,
            entry,
            statics: statics
                .into_iter()
                .map(|(name, value)| KernelStatic { name, value })
                .collect(),
        },
        EngineUnsupportedReason::Backend { backend } => KnownUnsupportedReason::Backend { backend },
        EngineUnsupportedReason::Unreadable => KnownUnsupportedReason::Unreadable,
        EngineUnsupportedReason::TargetMismatch { detail } => {
            KnownUnsupportedReason::TargetMismatch { detail }
        }
        EngineUnsupportedReason::TiedOutputHead => KnownUnsupportedReason::TiedOutputHead,
        EngineUnsupportedReason::DraftArchitecture { architecture } => {
            KnownUnsupportedReason::DraftArchitecture { architecture }
        }
    })
}

/// The engine's refusal of a model file's header alone, which search shows on a result: the
/// header interpretation assessment admits a target by, without weight types or this machine.
pub struct EngineHeaderVerdicts;

impl HeaderVerdicts for EngineHeaderVerdicts {
    fn identity(&self) -> String {
        crate::build_identity::native_build()
    }

    fn refusal(&self, header: &Directory, extent: HeaderExtent) -> Vec<UnsupportedReason> {
        let extent = match extent {
            HeaderExtent::Whole => EngineHeaderExtent::Whole,
            HeaderExtent::Leading => EngineHeaderExtent::Leading,
        };
        header_refusal(header, extent)
            .map(|unsupported| unsupported_reasons(unsupported).0)
            .unwrap_or_default()
    }
}

fn unsupported_reasons(unsupported: UnsupportedModel) -> (Vec<UnsupportedReason>, String) {
    (
        unsupported
            .reasons
            .into_iter()
            .map(unsupported_reason)
            .collect(),
        unsupported.detail,
    )
}

fn projector_verdict(verdict: EngineProjectorVerdict) -> ProjectorVerdict {
    match verdict {
        EngineProjectorVerdict::None => ProjectorVerdict::None,
        EngineProjectorVerdict::Bound => ProjectorVerdict::Bound,
        EngineProjectorVerdict::Rejected(unsupported) => {
            let (reasons, detail) = unsupported_reasons(unsupported);
            ProjectorVerdict::Rejected { reasons, detail }
        }
    }
}

fn drafter_verdict(verdict: EngineDrafterVerdict) -> DrafterVerdict {
    match verdict {
        EngineDrafterVerdict::None => DrafterVerdict::None,
        EngineDrafterVerdict::Bound {
            method,
            memory_bytes,
        } => DrafterVerdict::Bound {
            method: match method {
                EngineSpeculativeMethod::Mtp => SpeculativeMethod::Mtp,
                EngineSpeculativeMethod::DFlash => SpeculativeMethod::DFlash,
                EngineSpeculativeMethod::DFlash2 => SpeculativeMethod::DFlash2,
                EngineSpeculativeMethod::DSpark => SpeculativeMethod::DSpark,
                EngineSpeculativeMethod::LiLiCorr => SpeculativeMethod::LiLiCorr,
            },
            memory_bytes,
        },
        EngineDrafterVerdict::Rejected(unsupported) => {
            let (reasons, detail) = unsupported_reasons(unsupported);
            DrafterVerdict::Rejected { reasons, detail }
        }
    }
}

/// The contract's form of the engine's fingerprint, which shares its every field: it
/// destructures its source and builds its target whole, so a field either form gains or loses
/// fails to compile until it follows.
pub(crate) fn model_fingerprint(fingerprint: &EngineModelFingerprint) -> ModelFingerprint {
    let EngineModelFingerprint {
        architecture,
        block_count,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        vocab_size,
        expert_count,
        tokenizer_digest,
    } = fingerprint.clone();
    ModelFingerprint {
        architecture,
        block_count,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        vocab_size,
        expert_count,
        tokenizer_digest,
    }
}

fn unsupported_model(
    requested: ModelAssessmentProfile,
    unsupported: UnsupportedModel,
    fingerprint: Option<ModelFingerprint>,
) -> CachedModelAssessment {
    let (reasons, detail) = unsupported_reasons(unsupported);
    // A file the engine refused before establishing a context (and with no training context in its
    // header) has no serving profile, never a zero-token one.
    let profile = Some(requested.profile).filter(|profile| profile.context_length > 0);
    unsupported_assessment(profile, reasons, detail, fingerprint)
}

/// A file whose header or bytes cannot be read: refused before the engine sees it, without a
/// serving profile.
pub(crate) fn unreadable_assessment(detail: String) -> CachedModelAssessment {
    refused_assessment(
        vec![UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)],
        detail,
    )
}

/// A model refused for `reasons` before the engine sees it, without a serving profile.
pub(crate) fn refused_assessment(
    reasons: Vec<UnsupportedReason>,
    detail: String,
) -> CachedModelAssessment {
    unsupported_assessment(None, reasons, detail, None)
}

fn unsupported_assessment(
    profile: Option<perchcore_service_contracts::models::ServingProfile>,
    reasons: Vec<UnsupportedReason>,
    detail: String,
    fingerprint: Option<ModelFingerprint>,
) -> CachedModelAssessment {
    CachedModelAssessment {
        capabilities: ModelCapabilities {
            vision: false,
            tools: false,
            structured_output: false,
            reasoning: ModelReasoningCapabilities {
                supported: false,
                efforts: Vec::new(),
                default_effort: None,
            },
        },
        template_fingerprint: String::new(),
        fingerprint,
        profile: ModelAssessment::Unsupported {
            profile,
            reasons,
            detail,
        },
    }
}

fn capabilities(capabilities: EngineCapabilities) -> ModelCapabilities {
    ModelCapabilities {
        vision: capabilities.vision,
        tools: capabilities.tools,
        structured_output: capabilities.structured_output,
        reasoning: ModelReasoningCapabilities {
            supported: capabilities.reasoning.supported(),
            efforts: capabilities.reasoning.efforts,
            default_effort: capabilities.reasoning.default_effort,
        },
    }
}

fn domain_id(domain: seismic::StoreId, environment: &AssessmentEnvironment) -> MemoryDomainId {
    crate::memory_domains::store_domain_id(&environment.setup.structure.topology, domain)
}

/// How a fitting model holds its weights on the contract, with its speed held so.
pub(crate) fn map_model_residency(
    residency: EngineResidency,
    depths: &[u32],
) -> Result<ModelResidency, InventoryError> {
    model_residency(residency, depths)
}

pub(crate) fn map_model_placement(
    placement: &perchcore_executor::assessment::ModelPlacement,
    mesh: Option<&perchcore_engine::assessment::MeshAssessmentSummary>,
) -> ModelPlacement {
    ModelPlacement {
        device_bytes: placement.device_bytes,
        host_bytes: placement.host_bytes,
        disk_bytes: placement.disk_bytes,
        lookup_disk_bytes: placement.lookup_disk_bytes,
        mesh: mesh.map(|m| perchcore_service_contracts::models::ModelMeshPlacement {
            gpu_count: u32::try_from(m.gpu_count).unwrap_or(1),
            devices: m
                .devices
                .iter()
                .map(|sel| perchcore_service_contracts::HardwareDeviceId::new(sel.to_string()))
                .collect(),
            split_percents: m.split_percents.clone(),
            gpu_split_bytes: m.gpu_split_bytes.clone(),
            interconnect: m.interconnect.map(crate::assessment::environment::hardware_interconnect),
            single_gpu_reason: m.single_gpu_reason.clone(),
        }),
    }
}

fn model_residency(
    residency: EngineResidency,
    depths: &[u32],
) -> Result<ModelResidency, InventoryError> {
    Ok(match residency {
        EngineResidency::Resident { performance } => ModelResidency::Resident {
            performance: model_performance(performance, depths)?,
        },
        EngineResidency::Streamed {
            shares,
            performance,
            floor_performance,
            ..
        } => ModelResidency::Streamed {
            bank: streamed_bank(shares),
            performance: model_performance(performance, depths)?.into(),
            floor_performance: model_performance(floor_performance, depths)?.into(),
        },
    })
}

/// A streamed fit's bank on the contract, whose bounds its shares uphold.
fn streamed_bank(shares: perchcore_executor::assessment::ExpertShares) -> StreamedBank {
    StreamedBankParts {
        experts: shares.experts(),
        slots: shares.slots(),
        floor_slots: shares.floor(),
        cold_experts: match shares.cold() {
            perchcore_executor::assessment::ColdSource::HostTier { cache_bytes, .. } => ColdExperts::HostRam { cache_bytes: *cache_bytes },
            perchcore_executor::assessment::ColdSource::File(_) => ColdExperts::Disk,
        },
    }
    .try_into()
    .expect("expert shares uphold a streamed bank's bounds")
}

/// A fitting model's speed on the contract: estimated at exactly the requested depths, pending,
/// or unavailable with why.
fn model_performance(
    performance: Performance,
    depths: &[u32],
) -> Result<ModelPerformance, InventoryError> {
    Ok(match performance {
        Performance::Pending => ModelPerformance::Pending,
        Performance::Unavailable { reason } => ModelPerformance::Unavailable {
            failure: ModelFailure {
                code: "performance_unavailable".to_owned(),
                message: reason,
                retryable: false,
            },
        },
        Performance::Estimated(estimates) => {
            let samples = estimates
                .iter()
                .map(performance_evidence)
                .collect::<Vec<_>>();
            if samples
                .iter()
                .map(|sample| sample.context_tokens)
                .ne(depths.iter().copied())
            {
                return Err(InventoryError::ModelOperation {
                    code: "assessment_incomplete".to_owned(),
                    message: "the engine did not estimate every requested depth".to_owned(),
                    retryable: false,
                });
            }
            ModelPerformance::Estimated { samples }
        }
    })
}

fn memory_assessments(
    domains: &[DomainFit],
    environment: &AssessmentEnvironment,
) -> Vec<MemoryAssessment> {
    domains
        .iter()
        .map(|domain| MemoryAssessment {
            memory_domain_id: domain_id(domain.domain, environment),
            capacity_bytes: domain.capacity_bytes,
            required_bytes: domain.required_bytes,
            remaining_bytes: domain.remaining_bytes,
        })
        .collect()
}

fn performance_evidence(estimate: &PerformanceEstimate) -> PerformanceEvidence {
    PerformanceEvidence {
        context_tokens: estimate.context_tokens,
        estimated_tokens_per_second: estimate.tokens_per_second,
    }
}

fn assessment_id(
    bundle_key: &ServableModelBundleKey,
    profile: &ModelAssessmentProfile,
    environment: &AssessmentEnvironmentId,
) -> ModelAssessmentId {
    let mut digest = Sha256::new();
    digest.update(bundle_key.0.as_bytes());
    digest.update(profile.profile.context_length.to_le_bytes());
    match profile.context_choice {
        ContextChoice::Auto => digest.update([0u8]),
        ContextChoice::Fixed { tokens } => {
            digest.update([1u8]);
            digest.update(tokens.to_le_bytes());
        }
    }
    digest.update(environment.0.as_bytes());
    for context_tokens in &profile.performance_context_tokens {
        digest.update(context_tokens.to_le_bytes());
    }
    ModelAssessmentId(format!("assessment_{:x}", digest.finalize()))
}

fn bundle_input(bundle: ServableModelBundle) -> ModelBundleInput {
    match bundle {
        ServableModelBundle::Standalone { package } => ModelBundleInput::Standalone {
            package: ModelPackageOperand::SourceBacked { package },
        },
        ServableModelBundle::SpeculativeDecoding {
            target,
            draft_source,
            method,
        } => ModelBundleInput::SpeculativeDecoding {
            target: ModelPackageOperand::SourceBacked { package: target },
            draft_source: match draft_source {
                SpeculativeDraftSource::Embedded => SpeculativeDraftSourceInput::Embedded,
                SpeculativeDraftSource::Separate { draft } => {
                    SpeculativeDraftSourceInput::Separate {
                        draft: ModelPackageOperand::SourceBacked { package: draft },
                    }
                }
            },
            method,
        },
    }
}

/// The dropped disposition of a target whose material could not be resolved.
pub fn assessment_drop_failure(error: InventoryError) -> ModelFailure {
    match error {
        error @ (InventoryError::InvalidId(_)
        | InventoryError::InvalidRequest(_)
        | InventoryError::NotFound(_)) => ModelFailure {
            code: "invalid_target".to_owned(),
            message: error.to_string(),
            retryable: false,
        },
        InventoryError::ModelOperation {
            code,
            message,
            retryable: false,
        } => ModelFailure {
            code,
            message,
            retryable: false,
        },
        error => inventory_model_failure(error),
    }
}

pub fn inventory_model_failure(error: InventoryError) -> ModelFailure {
    let (code, retryable) = match &error {
        InventoryError::InvalidId(_) => ("invalid_id".to_owned(), false),
        InventoryError::InvalidRequest(_) => ("invalid_request".to_owned(), false),
        InventoryError::NotFound(_) => ("not_found".to_owned(), false),
        InventoryError::NotReady(_) => ("not_ready".to_owned(), true),
        InventoryError::Busy(_) => ("busy".to_owned(), true),
        InventoryError::Loaded(_) => ("already_loaded".to_owned(), false),
        InventoryError::DeletionUnsafe(_) => ("deletion_unsafe".to_owned(), false),
        InventoryError::Unsupported(_) => ("unsupported".to_owned(), false),
        InventoryError::DoesNotFit(_) => ("model_does_not_fit".to_owned(), false),
        InventoryError::ModelUnsupported { .. } => ("model_unsupported".to_owned(), false),
        InventoryError::Io(_) => ("io_failed".to_owned(), true),
        InventoryError::Upstream(_) => ("upstream_failed".to_owned(), true),
        InventoryError::Integrity(_) => ("integrity_failed".to_owned(), false),
        InventoryError::ConcurrentMutation(_) => ("concurrent_mutation".to_owned(), true),
        InventoryError::ModelOperation {
            code, retryable, ..
        } => (code.clone(), *retryable),
        InventoryError::Internal(_) => ("internal".to_owned(), true),
    };
    ModelFailure {
        code,
        message: error.to_string(),
        retryable,
    }
}

async fn run_with_preparation_permit<T, F>(
    scheduler: &Arc<AssessmentScheduler>,
    priority: AssessmentPriority,
    work: F,
) -> T
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let permit = scheduler.acquire(priority).await;
    // Move the permit into the blocking closure so cancelling the caller future (e.g. a
    // search recommendation timeout) cannot release the permit before the blocking thread
    // finishes. Throttled heap trimming runs at most once every 3s (never per-prep storm),
    // alongside full release on settle (`release_caches`).
    perchcore_service_utils::blocking::run(move || {
        let output = {
            let _permit = permit;
            work()
        };
        crate::allocator::release_throttled();
        output
    })
    .await
}

async fn run_with_preparation_permit_cancellable<T, F>(
    scheduler: &Arc<AssessmentScheduler>,
    priority: AssessmentPriority,
    cancelled: &Arc<std::sync::atomic::AtomicBool>,
    work: F,
) -> Option<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    use std::sync::atomic::Ordering;

    if cancelled.load(Ordering::Relaxed) {
        return None;
    }
    let permit = scheduler.acquire(priority).await;
    if cancelled.load(Ordering::Relaxed) {
        return None;
    }
    let cancelled = Arc::clone(cancelled);
    perchcore_service_utils::blocking::run(move || {
        let output = {
            let _permit = permit;
            if cancelled.load(Ordering::Relaxed) {
                return None;
            }
            Some(work())
        };
        crate::allocator::release_throttled();
        output
    })
    .await
}
