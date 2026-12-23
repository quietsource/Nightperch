//! The automatic assessment pool: one revisioned snapshot over the current catalog and custom-model
//! sources in the service's current environment, with exact-work reconciliation, deduplication,
//! per-target deadlines, publication guards and one-attempt `Dropped` semantics. When the
//! measurement job stores this machine's measurements, every assessed model is finished again
//! under the new environment and published together in one revision.

pub mod assessor;
pub mod candidates;
pub mod catalog_kernels;
pub mod environment;
mod inspection_progress;
pub mod measurement;

use std::sync::{Arc, Mutex};

use futures_util::{StreamExt, future::BoxFuture, stream::BoxStream};
use perchcore_service_contracts::InventoryError;
use perchcore_service_contracts::models::{
    AssessmentEnvironmentId, ContextChoice, DrafterWithheldReason, ExploreCatalog, ExploreModel,
    LocalModel,
    LocalModelState, LocalModels, MeasurementState, ModelAssessmentDomainSnapshot,
    ModelAssessmentEntry, ModelAssessmentEntryState, ModelAssessmentSubject, ModelAssessments,
    ModelAssessmentsInvalidation, ModelAssessmentsSnapshot, ModelFailure as DomainModelFailure,
    ModelId, ServingProfile,
};
use perchcore_service_models::CachedModelAssessment;

use assessor::{
    AssessmentOutcome, AssessmentPriority, AssessmentWork, AssessmentWorkKey, ModelAssessor,
    inventory_model_failure,
};
use environment::AssessmentEnvironment;
use measurement::MeasurementStatus;

use crate::device_lock::{DeviceLock, DeviceShare};

/// Bounds one target's whole attempt: material resolution and the engine's arithmetic.
const MODEL_ASSESSMENT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);
const MODEL_ASSESSMENT_SOURCE_RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(1);

/// Serializes concurrent async work per key, dropping idle gates as soon as their last holder
/// finishes.
pub(crate) struct KeyedGate<K> {
    gates: tokio::sync::Mutex<std::collections::BTreeMap<K, std::sync::Weak<tokio::sync::Mutex<()>>>>,
}

impl<K> Default for KeyedGate<K> {
    fn default() -> Self {
        Self {
            gates: tokio::sync::Mutex::new(std::collections::BTreeMap::new()),
        }
    }
}

impl<K: Ord> KeyedGate<K> {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) async fn lock(&self, key: K) -> tokio::sync::OwnedMutexGuard<()> {
        let gate = {
            let mut gates = self.gates.lock().await;
            gates.retain(|_, gate| gate.strong_count() > 0);
            if let Some(gate) = gates.get(&key).and_then(std::sync::Weak::upgrade) {
                gate
            } else {
                let gate = Arc::new(tokio::sync::Mutex::new(()));
                gates.insert(key, Arc::downgrade(&gate));
                gate
            }
        };
        gate.lock_owned().await
    }
}

/// A bounded key-value cache that evicts the oldest inserted entry when full.
pub(crate) struct BoundedMap<K, V> {
    capacity: usize,
    next_seq: u64,
    entries: std::collections::BTreeMap<K, (u64, V)>,
}

impl<K: Ord + Clone, V> BoundedMap<K, V> {
    pub(crate) fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "bounded cache capacity must be non-zero");
        Self {
            capacity,
            next_seq: 0,
            entries: std::collections::BTreeMap::new(),
        }
    }

    pub(crate) fn get(&self, key: &K) -> Option<&V> {
        self.entries.get(key).map(|(_, value)| value)
    }

    pub(crate) fn insert(&mut self, key: K, value: V) -> Option<V> {
        if !self.entries.contains_key(&key) {
            self.evict_if_full();
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.entries.insert(key, (seq, value)).map(|(_, old)| old)
    }

    pub(crate) fn get_or_insert_with(&mut self, key: K, make: impl FnOnce() -> V) -> &V {
        if !self.entries.contains_key(&key) {
            self.evict_if_full();
            let seq = self.next_seq;
            self.next_seq = self.next_seq.saturating_add(1);
            self.entries.insert(key.clone(), (seq, make()));
        }
        &self.entries.get(&key).expect("entry just inserted").1
    }

    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        self.entries.remove(key).map(|(_, value)| value)
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    fn evict_if_full(&mut self) {
        if self.entries.len() < self.capacity {
            return;
        }
        if let Some(oldest) = self
            .entries
            .iter()
            .min_by_key(|(_, (seq, _))| *seq)
            .map(|(key, _)| key.clone())
        {
            self.entries.remove(&oldest);
        }
    }
}

/// Top global catalog ladders (by descending intelligence) promoted into
/// [`AssessmentPriority::CatalogFrontier`].
pub(crate) const FRONTIER_GLOBAL_LADDERS: usize = 6;
/// Top US-developer catalog ladders (by descending intelligence) promoted into
/// [`AssessmentPriority::CatalogFrontier`] so toggling US-only Picks is also fast.
pub(crate) const FRONTIER_US_LADDERS: usize = 3;

/// Priority and ordering metadata for one catalog/local assessment target, shared across
/// initial scheduling, bounded queue draining, and incremental post-measurement refinish.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CatalogScheduleKey {
    pub(crate) priority: AssessmentPriority,
    pub(crate) order_rank: usize,
    pub(crate) batch_group: String,
}

impl Default for CatalogScheduleKey {
    fn default() -> Self {
        Self {
            priority: AssessmentPriority::BackgroundCatalog,
            order_rank: usize::MAX,
            batch_group: String::new(),
        }
    }
}

/// Order catalog items by descending `intelligence` (ECI), promoting the top
/// [`FRONTIER_GLOBAL_LADDERS`] global ladders and top [`FRONTIER_US_LADDERS`] US-developer
/// ladders into [`AssessmentPriority::CatalogFrontier`], and grouping all rungs of each ladder
/// together so each ladder settles completely before moving to the next.
pub(crate) fn prioritize_catalog_items<T>(
    items: Vec<T>,
    meta: impl Fn(&T) -> (&str, u32, &str),
) -> Vec<(T, AssessmentPriority)> {
    let mut ladders: std::collections::HashMap<String, (u32, bool, usize)> =
        std::collections::HashMap::new();
    for (index, item) in items.iter().enumerate() {
        let (group_id, intelligence, country) = meta(item);
        let is_us = country.eq_ignore_ascii_case("US");
        ladders
            .entry(group_id.to_owned())
            .and_modify(|entry| {
                entry.0 = entry.0.max(intelligence);
                entry.1 |= is_us;
            })
            .or_insert((intelligence, is_us, index));
    }

    let mut ranked_ladders: Vec<(String, u32, bool, usize)> = ladders
        .iter()
        .map(|(group_id, &(intelligence, is_us, first_seen))| {
            (group_id.clone(), intelligence, is_us, first_seen)
        })
        .collect();
    ranked_ladders.sort_by_key(|(_, intelligence, _, first_seen)| {
        (std::cmp::Reverse(*intelligence), *first_seen)
    });

    let mut frontier_ladders = std::collections::HashSet::new();
    for (group_id, _, _, _) in ranked_ladders.iter().take(FRONTIER_GLOBAL_LADDERS) {
        frontier_ladders.insert(group_id.clone());
    }
    for (group_id, _, _, _) in ranked_ladders
        .iter()
        .filter(|(_, _, is_us, _)| *is_us)
        .take(FRONTIER_US_LADDERS)
    {
        frontier_ladders.insert(group_id.clone());
    }

    let mut keyed: Vec<(AssessmentPriority, std::cmp::Reverse<u32>, usize, usize, T)> = items
        .into_iter()
        .enumerate()
        .map(|(item_index, item)| {
            let (priority, intelligence, first_seen) = {
                let (group_id, _, _) = meta(&item);
                let &(intelligence, _, first_seen) = ladders
                    .get(group_id)
                    .expect("ladder metadata recorded for every item");
                let priority = if frontier_ladders.contains(group_id) {
                    AssessmentPriority::CatalogFrontier
                } else {
                    AssessmentPriority::BackgroundCatalog
                };
                (priority, intelligence, first_seen)
            };
            (
                priority,
                std::cmp::Reverse(intelligence),
                first_seen,
                item_index,
                item,
            )
        })
        .collect();
    keyed.sort_by_key(|(priority, rev_intel, first_seen, item_index, _)| {
        (*priority, *rev_intel, *first_seen, *item_index)
    });
    keyed
        .into_iter()
        .map(|(priority, _, _, _, item)| (item, priority))
        .collect()
}

struct AssessmentTarget {
    entry: ModelAssessmentEntry,
    key: AssessmentWorkKey,
    work: Option<AssessmentWork>,
    drafter_withheld_reason: Option<DrafterWithheldReason>,
    context_choice: ContextChoice,
    schedule: CatalogScheduleKey,
}

struct CandidateSpec {
    subject: ModelAssessmentSubject,
    profile: ServingProfile,
    schedule: CatalogScheduleKey,
}

#[derive(Clone)]
struct ScheduledWork {
    work: AssessmentWork,
    schedule: CatalogScheduleKey,
}

/// Every model to assess in strict priority order: ready local models first
/// (`CatalogFrontier`), then not-yet-installed Explore models ordered by descending ECI with top
/// global and top-3 US ladders promoted into `CatalogFrontier`.
fn model_candidates(
    local_models: Vec<LocalModel>,
    hidden_models: Vec<LocalModel>,
    explore_models: Vec<ExploreModel>,
) -> Vec<CandidateSpec> {
    let mut seen = std::collections::BTreeSet::new();
    let mut candidates = Vec::new();
    for model in &hidden_models {
        seen.insert(model.model_id.clone());
    }
    for model in local_models {
        match model.state {
            LocalModelState::Ready { model: ready, .. } => {
                seen.insert(model.model_id.clone());
                let order_rank = candidates.len();
                candidates.push(CandidateSpec {
                    subject: ModelAssessmentSubject {
                        model_id: model.model_id,
                    },
                    profile: ready.profile,
                    schedule: CatalogScheduleKey {
                        priority: AssessmentPriority::CatalogFrontier,
                        order_rank,
                        batch_group: "__local__".to_owned(),
                    },
                });
            }
            LocalModelState::Unavailable { .. } => {
                seen.insert(model.model_id.clone());
            }
            LocalModelState::NotInstalled => {}
        }
    }
    let unseen_explore = explore_models
        .into_iter()
        .filter(|explore| seen.insert(explore.id.clone()))
        .collect::<Vec<_>>();
    for (explore, priority) in prioritize_catalog_items(unseen_explore, |explore| {
        (
            explore.group_id.as_str(),
            explore.intelligence,
            explore.developer.country.as_str(),
        )
    }) {
        let order_rank = candidates.len();
        candidates.push(CandidateSpec {
            subject: ModelAssessmentSubject {
                model_id: explore.id,
            },
            profile: explore.desired.profile,
            schedule: CatalogScheduleKey {
                priority,
                order_rank,
                batch_group: explore.group_id,
            },
        });
    }
    candidates
}

struct AssessmentPoolCurrent {
    snapshot: ModelAssessmentsSnapshot,
    entry_keys: std::collections::BTreeMap<ModelAssessmentSubject, AssessmentWorkKey>,
    entry_withheld:
        std::collections::BTreeMap<ModelAssessmentSubject, Option<DrafterWithheldReason>>,
    entry_context_choices: std::collections::BTreeMap<ModelAssessmentSubject, ContextChoice>,
    entry_schedules: std::collections::BTreeMap<ModelAssessmentSubject, CatalogScheduleKey>,
    /// The work of every key an entry references, with its preparation: a new environment
    /// finishes each assessed model again from it.
    works: std::collections::BTreeMap<AssessmentWorkKey, AssessmentWork>,
    revalidating: std::collections::BTreeSet<ModelAssessmentSubject>,
    read_failed: bool,
}

/// The entry state of a model with `assessment` as its verdict.
fn assessed_state(
    assessment: &CachedModelAssessment,
    drafter_withheld_reason: Option<DrafterWithheldReason>,
    context_choice: ContextChoice,
) -> ModelAssessmentEntryState {
    ModelAssessmentEntryState::Assessed {
        capabilities: assessment.capabilities.clone(),
        template_fingerprint: assessment.template_fingerprint.clone(),
        fingerprint: assessment.fingerprint.clone(),
        drafter_withheld: drafter_withheld_reason.is_some(),
        context_choice,
        drafter_withheld_reason,
        profiles: vec![assessment.profile.clone()],
    }
}

fn assessment_domain_entries(domain: &ModelAssessmentDomainSnapshot) -> &[ModelAssessmentEntry] {
    match domain {
        ModelAssessmentDomainSnapshot::Available { entries, .. } => entries,
        ModelAssessmentDomainSnapshot::Pending { .. } => &[],
    }
}

impl AssessmentPoolCurrent {
    fn retained_terminal_states(
        &self,
    ) -> std::collections::BTreeMap<
        (AssessmentWorkKey, Option<DrafterWithheldReason>),
        ModelAssessmentEntryState,
    > {
        assessment_domain_entries(&self.snapshot.models)
            .iter()
            .filter(|entry| !self.revalidating.contains(&entry.subject))
            .filter_map(|entry| {
                let key = self.entry_keys.get(&entry.subject)?;
                let withheld = self
                    .entry_withheld
                    .get(&entry.subject)
                    .copied()
                    .flatten();
                Some(((key.clone(), withheld), entry.state.clone()))
            })
            .filter(|(_, state)| {
                matches!(
                    state,
                    ModelAssessmentEntryState::Assessed { .. } | ModelAssessmentEntryState::Dropped
                )
            })
            .collect()
    }

    fn replace_models(&mut self, source_revision: u64, targets: &[AssessmentTarget]) -> bool {
        let retained = self.retained_terminal_states();
        let work_by_entry = targets
            .iter()
            .map(|target| (target.entry.subject.clone(), target.key.clone()))
            .collect::<std::collections::BTreeMap<_, _>>();
        let withheld_by_entry = targets
            .iter()
            .map(|target| {
                (
                    target.entry.subject.clone(),
                    target.drafter_withheld_reason,
                )
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let context_choices_by_entry = targets
            .iter()
            .map(|target| (target.entry.subject.clone(), target.context_choice))
            .collect::<std::collections::BTreeMap<_, _>>();
        let schedules_by_entry = targets
            .iter()
            .map(|target| (target.entry.subject.clone(), target.schedule.clone()))
            .collect::<std::collections::BTreeMap<_, _>>();
        let previous_results = assessment_domain_entries(&self.snapshot.models)
            .iter()
            .filter(|entry| matches!(entry.state, ModelAssessmentEntryState::Assessed { .. }))
            .map(|entry| (entry.subject.clone(), entry.state.clone()))
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut revalidating = std::collections::BTreeSet::new();
        let entries = targets
            .iter()
            .map(|target| {
                let mut entry = target.entry.clone();
                if let Some(state) =
                    retained.get(&(target.key.clone(), target.drafter_withheld_reason))
                {
                    entry.state = state.clone();
                } else if matches!(entry.state, ModelAssessmentEntryState::Assessing)
                    && let Some(state) = previous_results.get(&entry.subject)
                {
                    entry.state = state.clone();
                    revalidating.insert(entry.subject.clone());
                }
                entry
            })
            .collect::<Vec<_>>();
        let next = ModelAssessmentDomainSnapshot::Available {
            source_revision,
            entries,
        };
        self.entry_schedules = schedules_by_entry;
        if self.snapshot.models == next
            && self.entry_keys == work_by_entry
            && self.entry_withheld == withheld_by_entry
            && self.entry_context_choices == context_choices_by_entry
        {
            return false;
        }
        self.entry_keys = work_by_entry;
        self.entry_withheld = withheld_by_entry;
        self.entry_context_choices = context_choices_by_entry;
        self.revalidating = revalidating;
        for target in targets {
            if let Some(work) = &target.work {
                self.works
                    .entry(work.key.clone())
                    .or_insert_with(|| work.clone());
            }
        }
        self.retain_referenced_works();
        self.snapshot.models = next;
        true
    }

    fn retain_referenced_works(&mut self) {
        let referenced = self
            .entry_keys
            .values()
            .collect::<std::collections::BTreeSet<_>>();
        self.works.retain(|key, _| referenced.contains(key));
    }

    fn assessed_keys(&self) -> std::collections::BTreeSet<AssessmentWorkKey> {
        assessment_domain_entries(&self.snapshot.models)
            .iter()
            .filter(|entry| {
                matches!(entry.state, ModelAssessmentEntryState::Assessed { .. })
                    && !self.revalidating.contains(&entry.subject)
            })
            .filter_map(|entry| self.entry_keys.get(&entry.subject).cloned())
            .collect()
    }

    fn rekey_unassessed(
        &mut self,
        rekeyed: &std::collections::BTreeMap<AssessmentWorkKey, AssessmentWork>,
        assessed: &std::collections::BTreeSet<AssessmentWorkKey>,
    ) {
        for key in self.entry_keys.values_mut() {
            if assessed.contains(key) {
                continue;
            }
            if let Some(work) = rekeyed.get(key) {
                *key = work.key.clone();
            }
        }
        self.works.extend(
            rekeyed
                .iter()
                .filter(|(old, _)| !assessed.contains(*old))
                .map(|(_, work)| (work.key.clone(), work.clone())),
        );
        self.retain_referenced_works();
    }

    fn republish_batch(
        &mut self,
        environment: &AssessmentEnvironmentId,
        measurement: MeasurementState,
        rekeyed: &std::collections::BTreeMap<AssessmentWorkKey, AssessmentWorkKey>,
        outcomes: &[AssessmentOutcome],
        finalize_environment: bool,
    ) -> AppliedAssessmentOutcome {
        let mut outcomes_by_key = std::collections::HashMap::with_capacity(outcomes.len());
        for outcome in outcomes {
            outcomes_by_key.entry(&outcome.key).or_insert(outcome);
        }
        let mut applied = AppliedAssessmentOutcome::default();
        if let ModelAssessmentDomainSnapshot::Available { entries, .. } = &mut self.snapshot.models
        {
            for entry in entries.iter_mut() {
                let Some(entry_key) = self.entry_keys.get_mut(&entry.subject) else {
                    continue;
                };
                if let Some(next_key) = rekeyed.get(&*entry_key) {
                    *entry_key = next_key.clone();
                    entry.state = ModelAssessmentEntryState::Assessing;
                }
                if let Some(outcome) = outcomes_by_key.get(&*entry_key)
                    && (matches!(entry.state, ModelAssessmentEntryState::Assessing)
                        || self.revalidating.remove(&entry.subject))
                {
                    let withheld = self
                        .entry_withheld
                        .get(&entry.subject)
                        .copied()
                        .flatten();
                    let context_choice = self
                        .entry_context_choices
                        .get(&entry.subject)
                        .copied()
                        .unwrap_or(ContextChoice::Auto);
                    apply_entry_outcome(entry, outcome, withheld, context_choice, &mut applied);
                }
            }
        }
        self.retain_referenced_works();
        applied.changed = true;
        if finalize_environment {
            self.snapshot.environment_id = environment.clone();
        }
        self.snapshot.measurement = measurement;
        applied
    }

    fn set_models_pending(&mut self, source_revision: u64) -> bool {
        let next = ModelAssessmentDomainSnapshot::Pending { source_revision };
        if self.snapshot.models == next {
            return false;
        }
        self.entry_keys.clear();
        self.entry_withheld.clear();
        self.entry_context_choices.clear();
        self.entry_schedules.clear();
        self.revalidating.clear();
        self.retain_referenced_works();
        self.snapshot.models = next;
        true
    }

    fn settled(&self) -> bool {
        matches!(
            &self.snapshot.models,
            ModelAssessmentDomainSnapshot::Available { .. }
        ) && assessment_domain_entries(&self.snapshot.models)
            .iter()
            .all(|entry| !self.awaits_outcome(entry))
    }

    /// Whether cached model preparations and release planner headers can be released without
    /// forcing an imminent post-measurement `refinish` to re-prepare every model from scratch.
    fn can_release_caches(&self, active_environment_id: &AssessmentEnvironmentId) -> bool {
        self.settled()
            && matches!(
                self.snapshot.measurement,
                MeasurementState::Measured | MeasurementState::Failed { .. }
            )
            && self.snapshot.environment_id == *active_environment_id
    }

    fn awaits_outcome(&self, entry: &ModelAssessmentEntry) -> bool {
        matches!(entry.state, ModelAssessmentEntryState::Assessing)
            || self.revalidating.contains(&entry.subject)
    }

    fn assessing_keys(&self) -> std::collections::HashSet<AssessmentWorkKey> {
        assessment_domain_entries(&self.snapshot.models)
            .iter()
            .filter(|entry| self.awaits_outcome(entry))
            .filter_map(|entry| self.entry_keys.get(&entry.subject).cloned())
            .collect()
    }

    fn dropped_keys(&self) -> std::collections::BTreeMap<ModelAssessmentSubject, AssessmentWorkKey> {
        assessment_domain_entries(&self.snapshot.models)
            .iter()
            .filter(|entry| matches!(entry.state, ModelAssessmentEntryState::Dropped))
            .filter_map(|entry| {
                self.entry_keys
                    .get(&entry.subject)
                    .map(|key| (entry.subject.clone(), key.clone()))
            })
            .collect()
    }

    fn apply_outcome(&mut self, outcome: &AssessmentOutcome) -> AppliedAssessmentOutcome {
        let mut applied = AppliedAssessmentOutcome::default();
        if let ModelAssessmentDomainSnapshot::Available { entries, .. } = &mut self.snapshot.models
        {
            for entry in entries.iter_mut() {
                if self.entry_keys.get(&entry.subject) == Some(&outcome.key)
                    && (matches!(entry.state, ModelAssessmentEntryState::Assessing)
                        || self.revalidating.remove(&entry.subject))
                {
                    let withheld = self
                        .entry_withheld
                        .get(&entry.subject)
                        .copied()
                        .flatten();
                    let context_choice = self
                        .entry_context_choices
                        .get(&entry.subject)
                        .copied()
                        .unwrap_or(ContextChoice::Auto);
                    apply_entry_outcome(entry, outcome, withheld, context_choice, &mut applied);
                }
            }
        }
        applied
    }
}

fn apply_entry_outcome(
    entry: &mut ModelAssessmentEntry,
    outcome: &AssessmentOutcome,
    drafter_withheld_reason: Option<DrafterWithheldReason>,
    context_choice: ContextChoice,
    applied: &mut AppliedAssessmentOutcome,
) {
    match &outcome.result {
        Ok(assessment) => {
            entry.state = assessed_state(assessment, drafter_withheld_reason, context_choice);
        }
        Err(failure) => {
            entry.state = ModelAssessmentEntryState::Dropped;
            applied
                .dropped_models
                .push((entry.subject.model_id().clone(), failure.clone()));
        }
    }
    applied.changed = true;
}

#[derive(Default)]
struct AppliedAssessmentOutcome {
    changed: bool,
    dropped_models: Vec<(ModelId, DomainModelFailure)>,
}

pub struct ManagedModelAssessments {
    assessor: Arc<ModelAssessor>,
    explore: Arc<dyn ExploreCatalog>,
    local: Arc<dyn LocalModels>,
    current: std::sync::RwLock<AssessmentPoolCurrent>,
    changes: tokio::sync::watch::Sender<u64>,
    active: Mutex<ActiveAssessments>,
    owner_task: Mutex<Option<perchcore_service_utils::owner::Owner>>,
    host: HostDevice,
}

/// The device the measurement job times, where it is the host's own cores (a CPU executor): the
/// pool's work runs on them too. On a 4-vCPU EPYC 7763 the catalog's 73 models turned a 9.6 s
/// point into 226 s, and every record the job stored then would price this machine for good. So
/// a job starts only once the pool has settled (every slice read and no entry assessing, which
/// [`Self::settled`] reports), and each later attempt, the pool's or a candidate's
/// (`candidates::ManagedModelCandidates`, whose drafter fits are worked out for minutes after a
/// start), shares the device, waiting for a running job to end rather than preempting it: a job
/// is tens of seconds, and one ended at every arrival would be measured in pieces. A GPU's points run on the GPU: the pool shares nothing with them, and is always
/// settled for them.
#[derive(Clone)]
pub struct HostDevice {
    device: Option<DeviceLock>,
    settled: Arc<tokio::sync::watch::Sender<bool>>,
}

impl HostDevice {
    /// The measured device `device`, which is the host's cores where `host` holds.
    pub fn new(device: &DeviceLock, host: bool) -> Self {
        Self {
            device: host.then(|| device.clone()),
            settled: Arc::new(tokio::sync::watch::Sender::new(!host)),
        }
    }

    /// Whether the pool has settled, as it changes: the measurement job waits for it.
    pub fn settled(&self) -> tokio::sync::watch::Receiver<bool> {
        self.settled.subscribe()
    }

    /// A share of the device for one attempt, where it is the host's cores, once no job holds
    /// it.
    async fn share(&self) -> Option<DeviceShare> {
        match &self.device {
            Some(device) => Some(device.share_after_measurement().await),
            None => None,
        }
    }

    /// Note the pool's state `current`, where the device is the host's cores.
    fn observe(&self, current: &AssessmentPoolCurrent) {
        if self.device.is_some() {
            self.settled.send_if_modified(|settled| {
                let now = current.settled();
                std::mem::replace(settled, now) != now
            });
        }
    }
}

struct ActiveAssessment {
    id: u64,
    abort: Option<perchcore_service_utils::owner::Owner>,
}

struct ActiveAssessments {
    next_id: u64,
    entries: std::collections::BTreeMap<AssessmentWorkKey, ActiveAssessment>,
    /// Bounded priority queue stored in reverse priority order so `pop()` yields the highest
    /// priority (lowest `(priority, order_rank)`) item in O(1).
    pending: Vec<ScheduledWork>,
    refinish_task: Option<perchcore_service_utils::owner::Owner>,
}

impl ActiveAssessments {
    fn new() -> Self {
        Self {
            next_id: 1,
            entries: std::collections::BTreeMap::new(),
            pending: Vec::new(),
            refinish_task: None,
        }
    }

    fn replace_refinish(&mut self, task: perchcore_service_utils::owner::Owner) {
        if let Some(previous) = self.refinish_task.replace(task) {
            previous.abort();
        }
    }

    fn enqueue(
        &mut self,
        items: Vec<ScheduledWork>,
        assessing: &std::collections::HashSet<AssessmentWorkKey>,
    ) {
        let mut by_key: std::collections::BTreeMap<AssessmentWorkKey, ScheduledWork> =
            std::mem::take(&mut self.pending)
                .into_iter()
                .filter(|item| {
                    assessing.contains(&item.work.key) && !self.entries.contains_key(&item.work.key)
                })
                .map(|item| (item.work.key.clone(), item))
                .collect();
        for item in items {
            if assessing.contains(&item.work.key) && !self.entries.contains_key(&item.work.key) {
                by_key.insert(item.work.key.clone(), item);
            }
        }
        let mut next: Vec<ScheduledWork> = by_key.into_values().collect();
        next.sort_by_key(|item| {
            (
                std::cmp::Reverse(item.schedule.priority),
                std::cmp::Reverse(item.schedule.order_rank),
            )
        });
        self.pending = next;
    }

    fn pop_next(
        &mut self,
        assessing: &std::collections::HashSet<AssessmentWorkKey>,
    ) -> Option<(ScheduledWork, u64)> {
        while let Some(item) = self.pending.pop() {
            if !assessing.contains(&item.work.key) {
                continue;
            }
            if let Some(id) = self.admit(item.work.key.clone()) {
                return Some((item, id));
            }
        }
        None
    }

    fn admit(&mut self, key: AssessmentWorkKey) -> Option<u64> {
        if self.entries.contains_key(&key) {
            return None;
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.entries
            .insert(key, ActiveAssessment { id, abort: None });
        Some(id)
    }

    fn attach(
        &mut self,
        key: &AssessmentWorkKey,
        id: u64,
        abort: perchcore_service_utils::owner::Owner,
    ) -> Result<(), perchcore_service_utils::owner::Owner> {
        let Some(entry) = self.entries.get_mut(key).filter(|entry| entry.id == id) else {
            return Err(abort);
        };
        entry.abort = Some(abort);
        Ok(())
    }

    fn finish(&mut self, key: &AssessmentWorkKey, id: u64) {
        if self.entries.get(key).is_some_and(|entry| entry.id == id) {
            self.entries.remove(key);
        }
    }

    fn cancel_unreferenced(&mut self, referenced: &std::collections::BTreeSet<AssessmentWorkKey>) {
        self.entries.retain(|key, entry| {
            let keep = referenced.contains(key);
            if !keep && let Some(handle) = &entry.abort {
                handle.abort();
            }
            keep
        });
        self.pending
            .retain(|item| referenced.contains(&item.work.key));
    }
}

impl ManagedModelAssessments {
    /// Start the pool in the assessor's environment, adopting each new one `measurement`
    /// brings, each attempt sharing `host`. Both source slices are `Pending` until their first
    /// read.
    pub fn start(
        assessor: Arc<ModelAssessor>,
        explore: Arc<dyn ExploreCatalog>,
        local: Arc<dyn LocalModels>,
        measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
        host: HostDevice,
    ) -> Arc<Self> {
        let (changes, _) = tokio::sync::watch::channel(0);
        let environment_id = assessor.environment().id.clone();
        let state = measurement.borrow().state.clone();
        let service = Arc::new(Self {
            assessor,
            explore,
            local,
            current: std::sync::RwLock::new(AssessmentPoolCurrent {
                snapshot: ModelAssessmentsSnapshot {
                    revision: 0,
                    environment_id,
                    models: ModelAssessmentDomainSnapshot::Pending { source_revision: 0 },
                    measurement: state,
                },
                entry_keys: std::collections::BTreeMap::new(),
                entry_withheld: std::collections::BTreeMap::new(),
                entry_context_choices: std::collections::BTreeMap::new(),
                entry_schedules: std::collections::BTreeMap::new(),
                works: std::collections::BTreeMap::new(),
                revalidating: std::collections::BTreeSet::new(),
                read_failed: false,
            }),
            changes,
            active: Mutex::new(ActiveAssessments::new()),
            owner_task: Mutex::new(None),
            host,
        });
        let owner = Arc::clone(&service);
        let task = perchcore_service_utils::owner::spawn("the assessment pool", async move { owner.run(measurement).await });
        *service.owner_task.lock().expect("assessment owner lock poisoned") = Some(task);
        service
    }

    /// Stop the assessment pool and cancel all in-flight assessment tasks.
    pub fn shutdown(&self) {
        if let Some(task) = self.owner_task.lock().expect("assessment owner lock poisoned").take() {
            task.abort();
        }
        let mut active = self.active.lock().expect("active assessments lock poisoned");
        active.cancel_unreferenced(&std::collections::BTreeSet::new());
        if let Some(refinish) = active.refinish_task.take() {
            refinish.abort();
        }
        drop(active);
        self.assessor.release_caches();
    }

    fn publish(&self, mutate: impl FnOnce(&mut AssessmentPoolCurrent) -> bool) -> bool {
        let active_environment_id = self.assessor.environment().id.clone();
        let mut current = self
            .current
            .write()
            .expect("assessment state lock poisoned");
        let was_releasable = current.can_release_caches(&active_environment_id);
        if !mutate(&mut current) {
            return false;
        }
        current.snapshot.revision = current.snapshot.revision.saturating_add(1);
        let revision = current.snapshot.revision;
        let now_releasable = current.can_release_caches(&active_environment_id);
        self.host.observe(&current);
        drop(current);
        if !was_releasable && now_releasable {
            self.assessor.release_caches();
        }
        self.changes.send_replace(revision);
        true
    }

    fn target_entry(
        &self,
        candidate: CandidateSpec,
        dropped: &std::collections::BTreeMap<ModelAssessmentSubject, AssessmentWorkKey>,
    ) -> AssessmentTarget {
        let CandidateSpec {
            subject,
            profile,
            schedule,
        } = candidate;
        let drafter_withheld_reason = self
            .assessor
            .model_drafter_withheld_reason(subject.model_id());
        let context_choice = self.assessor.model_context_choice(subject.model_id());
        let unresolved_key = AssessmentWorkKey(
            serde_json::to_string(&(&subject, &profile, "unresolved"))
                .expect("assessment target identity is serializable"),
        );
        if dropped.get(&subject) == Some(&unresolved_key) {
            return AssessmentTarget {
                entry: ModelAssessmentEntry {
                    subject,
                    state: ModelAssessmentEntryState::Dropped,
                },
                key: unresolved_key,
                work: None,
                drafter_withheld_reason,
                context_choice,
                schedule,
            };
        }
        if self.assessor.awaits_drafter_fit(&subject) {
            return AssessmentTarget {
                key: AssessmentWorkKey(
                    serde_json::to_string(&(
                        &subject,
                        &profile,
                        context_choice,
                        "awaiting drafter fit",
                    ))
                    .expect("assessment target identity is serializable"),
                ),
                entry: ModelAssessmentEntry {
                    subject,
                    state: ModelAssessmentEntryState::Assessing,
                },
                work: None,
                drafter_withheld_reason,
                context_choice,
                schedule,
            };
        }
        let environment = self.assessor.environment();
        match self.assessor.configuration_for(&subject) {
            Ok(configuration) => {
                let work =
                    ModelAssessor::work_for(&environment, configuration, profile, context_choice);
                AssessmentTarget {
                    entry: ModelAssessmentEntry {
                        subject,
                        state: ModelAssessmentEntryState::Assessing,
                    },
                    key: work.key.clone(),
                    work: Some(work),
                    drafter_withheld_reason,
                    context_choice,
                    schedule,
                }
            }
            Err(InventoryError::ModelUnsupported { message, reasons }) => AssessmentTarget {
                key: AssessmentWorkKey(
                    serde_json::to_string(&(&subject, &profile, "refused"))
                        .expect("assessment target identity is serializable"),
                ),
                entry: ModelAssessmentEntry {
                    subject,
                    state: assessed_state(
                        &assessor::refused_assessment(reasons, message),
                        None,
                        context_choice,
                    ),
                },
                work: None,
                drafter_withheld_reason: None,
                context_choice,
                schedule,
            },
            Err(error) => {
                let failure = inventory_model_failure(error);
                tracing::warn!(
                    model.id = %subject.model_id().as_str(),
                    failure.code = %failure.code,
                    failure.message = %failure.message,
                    "model assessment dropped"
                );
                AssessmentTarget {
                    entry: ModelAssessmentEntry {
                        subject,
                        state: ModelAssessmentEntryState::Dropped,
                    },
                    key: unresolved_key,
                    work: None,
                    drafter_withheld_reason,
                    context_choice,
                    schedule,
                }
            }
        }
    }

    async fn reconcile_models(self: &Arc<Self>) -> Result<(), InventoryError> {
        let local = self.local.list_local().await?;
        if !local.reconciliation_complete {
            self.publish(|current| current.set_models_pending(local.revision));
            self.cancel_unreferenced();
            return Ok(());
        }
        let explore = self.explore.explore().await?;
        let dropped = self
            .current
            .read()
            .expect("assessment state lock poisoned")
            .dropped_keys();
        let targets = model_candidates(local.models, local.hidden, explore.models)
            .into_iter()
            .map(|candidate| self.target_entry(candidate, &dropped))
            .collect::<Vec<_>>();
        let work = targets
            .iter()
            .filter_map(|target| {
                Some(ScheduledWork {
                    work: target.work.clone()?,
                    schedule: target.schedule.clone(),
                })
            })
            .collect::<Vec<_>>();
        self.publish(|current| current.replace_models(local.revision, &targets));
        self.cancel_unreferenced();
        self.schedule(work);
        Ok(())
    }

    async fn read_source(self: &Arc<Self>) {
        let read = self.reconcile_models().await;
        let mut current = self
            .current
            .write()
            .expect("assessment state lock poisoned");
        match read {
            Ok(()) => current.read_failed = false,
            Err(error) => {
                tracing::warn!(%error, "model assessment source read failed");
                current.read_failed = true;
            }
        }
    }

    fn schedule(self: &Arc<Self>, work: Vec<ScheduledWork>) {
        if work.is_empty() {
            self.drain_queue();
            return;
        }
        let assessing = self
            .current
            .read()
            .expect("assessment state lock poisoned")
            .assessing_keys();
        {
            let mut active = self.active.lock().expect("assessment owner lock poisoned");
            active.enqueue(work, &assessing);
        }
        self.drain_queue();
    }

    /// Admit up to `background_concurrency` highest-priority queued assessments instead of
    /// spawning all 73 catalog tasks upfront.
    fn drain_queue(self: &Arc<Self>) {
        let concurrency = self.assessor.background_concurrency();
        let assessing = self
            .current
            .read()
            .expect("assessment state lock poisoned")
            .assessing_keys();
        let mut to_spawn = Vec::new();
        {
            let mut active = self.active.lock().expect("assessment owner lock poisoned");
            while active.entries.len() < concurrency {
                let Some((item, active_id)) = active.pop_next(&assessing) else {
                    break;
                };
                to_spawn.push((item, active_id));
            }
        }
        for (item, active_id) in to_spawn {
            let service = Arc::clone(self);
            let task_key = item.work.key.clone();
            let runner_key = task_key.clone();
            let priority = item.schedule.priority;
            let abort = perchcore_service_utils::owner::spawn("an assessment attempt", async move {
                if let Some(outcome) = service.attempt(item.work, priority).await {
                    service.publish_outcome(outcome);
                }
                {
                    let mut active = service
                        .active
                        .lock()
                        .expect("assessment owner lock poisoned");
                    active.finish(&runner_key, active_id);
                }
                service.drain_queue();
            });
            let mut active = self.active.lock().expect("assessment owner lock poisoned");
            if let Err(abort) = active.attach(&task_key, active_id, abort) {
                abort.abort();
            }
        }
    }

    /// One attempt at `item` within the shared background concurrency cap and the target
    /// deadline, sharing the host's device where it is measured; `None` when the pool is closing.
    async fn attempt(
        &self,
        item: AssessmentWork,
        priority: AssessmentPriority,
    ) -> Option<AssessmentOutcome> {
        let _permit = self.assessor.acquire_background_permit(priority).await;
        self.run_attempt(item, priority).await
    }

    /// Execute one assessment attempt (after admission / concurrency control), sharing the host's
    /// device where it is measured.
    async fn run_attempt(
        &self,
        item: AssessmentWork,
        priority: AssessmentPriority,
    ) -> Option<AssessmentOutcome> {
        let _share = self.host.share().await;
        let key = item.key.clone();
        Some(
            tokio::time::timeout(
                MODEL_ASSESSMENT_TIMEOUT,
                self.assessor.assess_with_priority(item, priority),
            )
            .await
            .unwrap_or_else(|_| {
                Err(InventoryError::ModelOperation {
                    code: "assessment_deadline".to_owned(),
                    message: "model assessment target deadline expired".to_owned(),
                    retryable: true,
                })
            })
            .unwrap_or_else(|error| AssessmentOutcome {
                key,
                result: Err(inventory_model_failure(error)),
            }),
        )
    }

    /// Adopt what the measurement job reports (`measurement`'s current status): its state, and
    /// a new environment when its measurements change the current one.
    fn adopt_measurement(
        self: &Arc<Self>,
        measurement: &mut tokio::sync::watch::Receiver<MeasurementStatus>,
    ) {
        let status = measurement.borrow_and_update().clone();
        match self.assessor.adopt(status.measurements) {
            Some(environment) => self.adopt_environment(environment, measurement.clone()),
            None => {
                self.publish(|current| {
                    let changed = current.snapshot.measurement != status.state;
                    current.snapshot.measurement = status.state;
                    changed
                });
            }
        }
    }

    /// Move the pool to `environment`: work not yet assessed moves at once, and every assessed
    /// model is finished again in it ([`Self::refinish`]): arithmetic over its preparation, which
    /// every environment of one structure shares.
    fn adopt_environment(
        self: &Arc<Self>,
        environment: Arc<AssessmentEnvironment>,
        measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
    ) {
        let (unassessed, refinished) = {
            let mut current = self
                .current
                .write()
                .expect("assessment state lock poisoned");
            let schedule_by_key: std::collections::BTreeMap<AssessmentWorkKey, CatalogScheduleKey> =
                current
                    .entry_keys
                    .iter()
                    .filter_map(|(subject, key)| {
                        let schedule = current.entry_schedules.get(subject)?.clone();
                        Some((key.clone(), schedule))
                    })
                    .collect();
            let rekeyed = current
                .works
                .iter()
                .map(|(key, work)| {
                    let next = ModelAssessor::work_for(
                        &environment,
                        work.configuration.clone(),
                        work.profile.profile.clone(),
                        work.profile.context_choice,
                    );
                    (key.clone(), next)
                })
                .collect::<std::collections::BTreeMap<_, _>>();
            let assessed = current.assessed_keys();
            current.rekey_unassessed(&rekeyed, &assessed);
            let mut unassessed = Vec::new();
            let mut refinished = Vec::new();
            for (old_key, work) in rekeyed {
                let schedule = schedule_by_key
                    .get(&old_key)
                    .cloned()
                    .unwrap_or_default();
                if assessed.contains(&old_key) {
                    refinished.push((old_key, work, schedule));
                } else {
                    unassessed.push(ScheduledWork { work, schedule });
                }
            }
            (unassessed, refinished)
        };
        self.cancel_unreferenced();
        self.refinish(environment, refinished, measurement);
        self.schedule(unassessed);
    }

    /// Finish each assessed model's work in `environment` again in descending-ECI / frontier-first
    /// order, publishing each ladder batch incrementally without passing entries back through
    /// `Assessing`. `snapshot.environment_id` advances only on the final batch so consumers
    /// checking `environment_id` never observe un-refinished entries under the new environment ID.
    fn refinish(
        self: &Arc<Self>,
        environment: Arc<AssessmentEnvironment>,
        refinished: Vec<(AssessmentWorkKey, AssessmentWork, CatalogScheduleKey)>,
        measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
    ) {
        let service = Arc::clone(self);
        let batches = group_refinish_batches(refinished);
        let handle = perchcore_service_utils::owner::spawn("an assessment refinish", async move {
            if batches.is_empty() {
                let mut current = service
                    .current
                    .write()
                    .expect("assessment state lock poisoned");
                if service.assessor.environment().id != environment.id {
                    return;
                }
                let state = measurement.borrow().state.clone();
                current.republish_batch(
                    &environment.id,
                    state,
                    &std::collections::BTreeMap::new(),
                    &[],
                    true,
                );
                current.snapshot.revision = current.snapshot.revision.saturating_add(1);
                let revision = current.snapshot.revision;
                let now_releasable = current.can_release_caches(&environment.id);
                service.host.observe(&current);
                drop(current);
                if now_releasable {
                    service.assessor.release_caches();
                }
                service.changes.send_replace(revision);
                return;
            }
            // Share the assessor's bounded background permit pool with unassessed preparations
            // and Explore drafter fits so environment adoption never fans out across >cap tasks.
            let concurrency = service.assessor.background_concurrency();
            let total_batches = batches.len();
            for (batch_index, batch) in batches.into_iter().enumerate() {
                if service.assessor.environment().id != environment.id {
                    return;
                }
                let is_final = batch_index + 1 == total_batches;
                let batch_items: Vec<(AssessmentWork, AssessmentPriority)> = batch
                    .iter()
                    .map(|(_, work, schedule)| (work.clone(), schedule.priority))
                    .collect();
                let outcomes = futures_util::stream::iter(batch_items)
                .map(|(work, priority)| {
                    let service = Arc::clone(&service);
                    async move { service.attempt(work, priority).await }
                })
                .buffer_unordered(concurrency)
                .collect::<Vec<_>>()
                .await;
                let Some(outcomes) = outcomes.into_iter().collect::<Option<Vec<_>>>() else {
                    return;
                };
                let mut current = service
                    .current
                    .write()
                    .expect("assessment state lock poisoned");
                // The environment moved on while these were finished: its own adoption finishes
                // the assessed models again.
                if service.assessor.environment().id != environment.id {
                    return;
                }
                let keys = batch
                    .iter()
                    .map(|(old, work, _)| (old.clone(), work.key.clone()))
                    .collect();
                current
                    .works
                    .extend(batch.into_iter().map(|(_, work, _)| (work.key.clone(), work)));
                let state = measurement.borrow().state.clone();
                let applied = current.republish_batch(
                    &environment.id,
                    state,
                    &keys,
                    &outcomes,
                    is_final,
                );
                current.snapshot.revision = current.snapshot.revision.saturating_add(1);
                let revision = current.snapshot.revision;
                let now_releasable = current.can_release_caches(&environment.id);
                service.host.observe(&current);
                drop(current);
                if is_final && now_releasable {
                    service.assessor.release_caches();
                }
                log_dropped_models(applied.dropped_models);
                service.changes.send_replace(revision);
            }
        });
        self.active
            .lock()
            .expect("assessment owner lock poisoned")
            .replace_refinish(handle);
    }

    fn publish_outcome(&self, outcome: AssessmentOutcome) {
        let active_environment_id = self.assessor.environment().id.clone();
        let mut current = self
            .current
            .write()
            .expect("assessment state lock poisoned");
        let was_releasable = current.can_release_caches(&active_environment_id);
        let applied = current.apply_outcome(&outcome);
        if !applied.changed {
            return;
        }
        current.snapshot.revision = current.snapshot.revision.saturating_add(1);
        let revision = current.snapshot.revision;
        let now_releasable = current.can_release_caches(&active_environment_id);
        self.host.observe(&current);
        drop(current);
        if !was_releasable && now_releasable {
            self.assessor.release_caches();
        }
        log_dropped_models(applied.dropped_models);
        self.changes.send_replace(revision);
    }

    fn cancel_unreferenced(&self) {
        let referenced = {
            let current = self.current.read().expect("assessment state lock poisoned");
            current
                .entry_keys
                .values()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>()
        };
        let mut active = self.active.lock().expect("assessment owner lock poisoned");
        active.cancel_unreferenced(&referenced);
    }

    async fn run(
        self: Arc<Self>,
        mut measurement: tokio::sync::watch::Receiver<MeasurementStatus>,
    ) {
        let mut discovered = self.local.watch_local().skip(1);
        self.adopt_measurement(&mut measurement);
        self.read_source().await;
        let mut source_retry = tokio::time::interval(MODEL_ASSESSMENT_SOURCE_RETRY_DELAY);
        source_retry.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        source_retry.tick().await;
        let mut reporting = true;
        loop {
            tokio::select! {
                event = discovered.next() => match event {
                    Some(_) => self.read_source().await,
                    None => return,
                },
                changed = measurement.changed(), if reporting => match changed {
                    Ok(()) => self.adopt_measurement(&mut measurement),
                    Err(_) => reporting = false,
                },
                _ = source_retry.tick() => {
                    let failed = self
                        .current
                        .read()
                        .expect("assessment state lock poisoned")
                        .read_failed;
                    if failed {
                        self.read_source().await;
                    }
                },
            }
        }
    }
}

impl ModelAssessments for ManagedModelAssessments {
    fn snapshot(&self) -> BoxFuture<'_, Result<ModelAssessmentsSnapshot, InventoryError>> {
        Box::pin(async {
            Ok(self
                .current
                .read()
                .map_err(|_| InventoryError::Internal("assessment state lock poisoned".to_owned()))?
                .snapshot
                .clone())
        })
    }

    fn watch(&self) -> BoxStream<'static, ModelAssessmentsInvalidation> {
        let receiver = self.changes.subscribe();
        let initial = self
            .current
            .read()
            .map(|state| state.snapshot.revision)
            .unwrap_or_default();
        let changes = futures_util::stream::unfold(receiver, |mut receiver| async move {
            receiver.changed().await.ok()?;
            let revision = *receiver.borrow_and_update();
            Some((ModelAssessmentsInvalidation { revision }, receiver))
        });
        Box::pin(
            futures_util::stream::once(async move {
                ModelAssessmentsInvalidation { revision: initial }
            })
            .chain(changes),
        )
    }
}

fn group_refinish_batches(
    mut items: Vec<(AssessmentWorkKey, AssessmentWork, CatalogScheduleKey)>,
) -> Vec<Vec<(AssessmentWorkKey, AssessmentWork, CatalogScheduleKey)>> {
    items.sort_by_key(|(_, _, schedule)| (schedule.priority, schedule.order_rank));
    let mut batches: Vec<Vec<(AssessmentWorkKey, AssessmentWork, CatalogScheduleKey)>> = Vec::new();
    for item in items {
        let same_group = batches
            .last()
            .and_then(|batch| batch.first())
            .is_some_and(|first| {
                first.2.priority == item.2.priority && first.2.batch_group == item.2.batch_group
            });
        if same_group {
            batches.last_mut().expect("batch exists").push(item);
        } else {
            batches.push(vec![item]);
        }
    }
    batches
}

fn log_dropped_models(dropped: Vec<(ModelId, DomainModelFailure)>) {
    for (model_id, failure) in dropped {
        tracing::warn!(
            model.id = %model_id.as_str(),
            failure.code = %failure.code,
            failure.message = %failure.message,
            "model assessment dropped"
        );
    }
}

pub(crate) fn background_assessment_concurrency() -> usize {
    crate::machine_budget::MachineBudget::host()
        .service_split()
        .assessment_concurrency
        .get()
}
