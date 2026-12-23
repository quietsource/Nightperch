//! A device's recorded graphs of sealed-plan submissions (CUDA graphs,
//! Vulkan secondary command buffers, Metal schedules), by shape: keyed by
//! what fixes a graph's form (`ReplayKeys`), never by the storage it binds,
//! each shape keeping graphs by the parameters they bind (`bound`: on CUDA
//! and Vulkan every buffer address its launches take, on CUDA the run's
//! plan and encoded launches too). A run whose binding a graph of its shape
//! holds replays it as it is; another binding takes a graph of its shape
//! that may be updated now ([`RecordedGraph::updates_in_flight`]), updated
//! first; only where none may is a graph recorded, at a shape's first use
//! or once every graph of it is in flight. A CUDA graph is instantiated
//! over placeholder storage, bound to nothing until its first replay
//! ([`RecordedGraph::recorded_bound`]), and only once the device's queued
//! work has drained (`prepare`, [`Replays::record`]): every run, of any
//! place, slot, class or request, replays one, with no wait ever, since
//! CUDA updates only a graph whose launches completed, by its completion
//! event.
//!
//! The graphs kept are bounded by the device's graph budget
//! ([`super::GraphHold`]): what its owners hold, every graph their runs in
//! flight can need. A submission's own graphs past it break an invariant;
//! graphs beyond it that no submission needs are released, the least
//! recently replayed first, as a submission records and as a hold shrinks
//! ([`Replays::fit_to`]).

use crate::api::CallError;
use seismic_compiler::graph_cost::{GraphCensus, GraphCost};
use std::any::Any;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

/// Strong completion-owned resource handle retained in a [`BindingLease`].
pub(crate) type OwnedDep = Arc<dyn Any + Send + Sync>;

/// Non-owning weak dependency cached on a bound graph instance so retirement
/// of any referenced resource invalidates the binding without pinning storage.
pub(crate) type WeakDep = Weak<dyn Any + Send + Sync>;

/// Process-global quarantine for leases whose GPU submission failed without a
/// completion fence (`CallError::Unfenced`). Unfenced GPU work may still read
/// or write these resources, so they are never freed prematurely.
static QUARANTINED_LEASES: Mutex<Vec<OwnedDep>> = Mutex::new(Vec::new());

/// Completion-owned resource lease acquired before matching, updating, or
/// issuing a replay and moved into the committed submission (or quarantined on
/// an unfenced partial issue).
#[derive(Default)]
pub(crate) struct BindingLease {
    owned: Vec<OwnedDep>,
}

impl BindingLease {
    pub(crate) fn new() -> Self {
        Self { owned: Vec::new() }
    }

    pub(crate) fn push(&mut self, dep: OwnedDep) {
        self.owned.push(dep);
    }

    /// Quarantine every leased resource after an unfenced partial issue so
    /// in-flight device work can never touch freed memory.
    pub(crate) fn quarantine(self) {
        if self.owned.is_empty() {
            return;
        }
        let mut q = QUARANTINED_LEASES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.extend(self.owned);
    }
}

/// A recorded graph: what it is made of.
pub(crate) trait RecordedGraph {
    /// What it is made of ([`GraphCensus`]), which its memory follows.
    fn census(&self) -> GraphCensus;
    /// Whether it may be updated now to another binding: on CUDA once every
    /// launch of it queued so far completed (an update of one in flight
    /// waits for it), by its completion event; on Vulkan always, an update
    /// running in queue order beside its launches in flight
    /// ([`Self::updates_in_flight`]). Its fault where the device faulted.
    fn idle(&self) -> Result<bool, CallError>;
    /// Whether an update runs in queue order behind the graph's launches in
    /// flight, so one graph serves every run of its shape in a submission.
    fn updates_in_flight() -> bool;
    /// Whether a graph recorded for a run binds that run's parameters as
    /// recorded (a Vulkan division, a Metal schedule), rather than nothing
    /// until its first replay binds them (a CUDA graph, instantiated over
    /// placeholder storage).
    fn recorded_bound() -> bool {
        true
    }
}

/// RAII checkout guard for graph instances chosen by [`Replays::record`] or
/// [`Replays::record_or_direct`]. While held, no checked-out instance can be
/// evicted by [`Replays::fit_to`] or concurrently mutated by another
/// submission.
pub(crate) struct TakenGraphs<'a, G> {
    replays: &'a Replays<G>,
    checked_out: Vec<(Arc<[u64]>, u64)>,
}

impl<G> std::fmt::Debug for TakenGraphs<'_, G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TakenGraphs")
            .field("count", &self.checked_out.len())
            .finish()
    }
}

impl<G> Drop for TakenGraphs<'_, G> {
    fn drop(&mut self) {
        if self.checked_out.is_empty() {
            return;
        }
        let mut entries = self.replays.entries();
        for (key, identity) in self.checked_out.drain(..) {
            if let Some(instance) = entries
                .graphs
                .get_mut(key.as_ref())
                .and_then(|replay| replay.graphs.find_mut(identity))
            {
                instance.checked_out = instance.checked_out.saturating_sub(1);
            }
        }
    }
}

pub(crate) struct Replays<G> {
    entries: Mutex<ReplayEntries<G>>,
    /// Graphs recorded so far: a submission that recorded one paid its
    /// recording on the host before its launches ran.
    recorded: std::sync::atomic::AtomicU64,
    /// Cumulative host wall time (nanoseconds) spent recording/instantiating
    /// graphs (`Replays::record`).
    record_nanos: std::sync::atomic::AtomicU64,
    /// Replays so far that bound other parameters than their graph's and
    /// updated it first.
    updated: std::sync::atomic::AtomicU64,
    /// The two counts by their graphs' keys' first word (a plan's, or on
    /// CUDA its layout's, `PlanShape::keyed`): what one load's plans cost,
    /// beside other loads on the device. Pruned when the last plan using a
    /// key drops ([`Self::unregister_plan`]).
    by_plan: Mutex<HashMap<u64, PlanCounts>>,
}

#[derive(Default)]
struct PlanCounts {
    live: usize,
    counts: GraphReplays,
}

impl<G> Default for Replays<G> {
    fn default() -> Self {
        Self {
            entries: Mutex::new(ReplayEntries {
                clock: 0,
                next: 0,
                graphs: HashMap::new(),
                total_census: GraphCensus::default(),
                pending_drop: Vec::new(),
            }),
            recorded: std::sync::atomic::AtomicU64::new(0),
            record_nanos: std::sync::atomic::AtomicU64::new(0),
            updated: std::sync::atomic::AtomicU64::new(0),
            by_plan: Mutex::new(HashMap::new()),
        }
    }
}

/// One graph a submission replays: its shape's key, the launch parameters it
/// binds there (every buffer identity/offset/extent/address its launches take,
/// plus plan, encoded mask and stamps on CUDA; none on a backend whose graphs
/// hold no parameter), any timeline-word bindings (`word_bound`, empty on
/// backends without in-graph word nodes) that can be updated cheaply without
/// rebinding launches, and non-owning weak dependencies (`deps`) for every
/// resource referenced by those bindings.
pub(crate) struct Shaped {
    pub(crate) key: Vec<u64>,
    pub(crate) launch_bound: Vec<u64>,
    pub(crate) word_bound: Vec<u64>,
    pub(crate) deps: Vec<WeakDep>,
}

/// Which part of a recorded graph's binding changed and must be updated before
/// replay ([`Replays::replay`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReplayUpdate {
    /// Launch parameters (and any timeline words) changed or were unbound.
    Launches,
    /// Only timeline-word bindings changed; launch parameters are unchanged.
    WordsOnly,
}

/// What a device's graphs cost serving so far: graphs recorded, and replays
/// that updated their graph's parameters first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphReplays {
    pub recorded: u64,
    pub updated: u64,
}

impl GraphReplays {
    /// The two counts together.
    pub fn plus(self, other: Self) -> Self {
        Self { recorded: self.recorded + other.recorded, updated: self.updated + other.updated }
    }

    /// What was counted since `earlier`, a reading of the same counts.
    pub fn since(self, earlier: Self) -> Self {
        Self {
            recorded: self.recorded.checked_sub(earlier.recorded).expect("graph counts only grow"),
            updated: self.updated.checked_sub(earlier.updated).expect("graph counts only grow"),
        }
    }
}

struct ReplayEntries<G> {
    clock: u64,
    /// The next graph's identity.
    next: u64,
    graphs: HashMap<Arc<[u64]>, Replay<G>>,
    /// Running census of every graph currently in `graphs`. Exact in `graphs`,
    /// `launches`, and `arguments`; `largest` is an upper bound (recomputed on
    /// the cold eviction path if an eviction ever makes it exceed `budget`).
    total_census: GraphCensus,
    /// Evicted graphs that were still in flight on a backend where
    /// `cuGraphExecDestroy` synchronizes while holding the driver context
    /// mutex (`!G::updates_in_flight()`). Reaped once `graph.idle() == Ok(true)`.
    pending_drop: Vec<Instance<G>>,
}

impl<G: RecordedGraph> ReplayEntries<G> {
    fn add_census(&mut self, census: GraphCensus) {
        self.total_census = self
            .total_census
            .plus(census)
            .expect("a device's recorded graphs' census fits u64");
    }

    fn sub_census(&mut self, census: GraphCensus) {
        self.total_census = self
            .total_census
            .minus(census)
            .expect("a kept graph is part of the census");
        if self.total_census.graphs == 0 {
            self.total_census = GraphCensus::default();
        }
    }

    fn replace_census(&mut self, before: GraphCensus, after: GraphCensus) {
        if before != after {
            self.sub_census(before);
            self.add_census(after);
        }
    }

    fn recompute_census(&mut self) -> GraphCensus {
        let exact = self
            .graphs
            .values()
            .flat_map(|replay| replay.graphs.iter())
            .try_fold(GraphCensus::default(), |census, instance| {
                census.plus(instance.graph.census())
            })
            .expect("a device's recorded graphs' census fits u64");
        self.total_census = exact;
        exact
    }
}

impl<G> ReplayEntries<G> {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn touch_first_mut(&mut self, key: &[u64]) -> Option<&mut G> {
        let replay = self.graphs.get_mut(key)?;
        self.clock += 1;
        let instance = replay.graphs.first_mut();
        instance.used = self.clock;
        Some(&mut instance.graph)
    }
}

/// Non-empty set of recorded graph instances for one shape.
struct ReplayGraphs<G> {
    first: Instance<G>,
    rest: Vec<Instance<G>>,
}

enum TakeOutcome<G> {
    /// Removed while leaving at least one graph in the shape.
    Taken(Instance<G>),
    /// The sole remaining graph in the shape matched; remove the shape entry.
    Last,
    /// No graph with that identity exists in this shape.
    Missing,
}

impl<G> ReplayGraphs<G> {
    fn singleton(first: Instance<G>) -> Self {
        Self { first, rest: Vec::new() }
    }

    fn len(&self) -> usize {
        1 + self.rest.len()
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn first_mut(&mut self) -> &mut Instance<G> {
        &mut self.first
    }

    fn push(&mut self, instance: Instance<G>) {
        self.rest.push(instance);
    }

    fn iter(&self) -> impl Iterator<Item = &Instance<G>> {
        std::iter::once(&self.first).chain(&self.rest)
    }

    fn iter_mut(&mut self) -> impl Iterator<Item = &mut Instance<G>> {
        std::iter::once(&mut self.first).chain(&mut self.rest)
    }

    fn find_mut(&mut self, identity: u64) -> Option<&mut Instance<G>> {
        self.iter_mut().find(|instance| instance.identity == identity)
    }

    fn take(&mut self, identity: u64) -> TakeOutcome<G> {
        if self.first.identity == identity {
            match self.rest.pop() {
                Some(replacement) => TakeOutcome::Taken(std::mem::replace(&mut self.first, replacement)),
                None => TakeOutcome::Last,
            }
        } else if let Some(at) = self.rest.iter().position(|instance| instance.identity == identity) {
            TakeOutcome::Taken(self.rest.swap_remove(at))
        } else {
            TakeOutcome::Missing
        }
    }
}

/// A shape's graphs.
struct Replay<G> {
    graphs: ReplayGraphs<G>,
    /// The plans the graphs' kernels belong to, kept loaded while they live;
    /// `None` for host-only schedules that hold no plan resources.
    _retained: Option<Arc<dyn Any + Send + Sync>>,
    /// The graphs of it kept for each launch in flight, one demand for each
    /// family that runs it, by its `flights` ([`Replays::ensure`]): a
    /// shape two families run is kept for both families' launches.
    pinned: Vec<Pinned>,
}

/// Graphs of a shape kept whatever the budget for one family: `per_flight`
/// for each of `flights`, its live slots, each a launch in flight. The
/// family's hold counts them (`LaunchGraphs::held`: its pinned graphs for
/// each launch beside one, and within the union for that one), so a
/// release never needs them.
struct Pinned {
    per_flight: usize,
    flights: Arc<std::sync::atomic::AtomicUsize>,
}

impl<G> Replay<G> {
    /// The graphs of it no release takes.
    fn pinned(&self) -> usize {
        self.pinned.iter().map(Pinned::kept).sum()
    }

    /// What every family but the one of `flights` keeps of it.
    fn pinned_beside(&self, flights: &Arc<std::sync::atomic::AtomicUsize>) -> usize {
        self.pinned.iter().filter(|pinned| !Arc::ptr_eq(&pinned.flights, flights)).map(Pinned::kept).sum()
    }
}

impl Pinned {
    fn kept(&self) -> usize {
        self.per_flight * self.flights.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// What parameters a recorded graph instance currently binds.
enum GraphBinding {
    /// Unknown or placeholder storage (not yet bound, or forgotten after a
    /// failed submission via [`Replays::unbind`]).
    Unbound,
    /// Bound to these launch and timeline-word parameters once the work
    /// queued so far ran, valid only while every weak dependency in `deps`
    /// remains live.
    Bound {
        launch: Vec<u64>,
        word: Vec<u64>,
        deps: Vec<WeakDep>,
    },
}

impl GraphBinding {
    /// Whether every weak resource dependency bound into this instance is
    /// still live (`Unbound` is not live-bound).
    fn is_live(&self) -> bool {
        match self {
            Self::Unbound => false,
            Self::Bound { deps, .. } => deps.iter().all(|dep| dep.strong_count() > 0),
        }
    }

    fn matches_exact(&self, launch_target: &[u64], word_target: &[u64]) -> bool {
        matches!(
            self,
            Self::Bound { launch, word, .. }
                if self.is_live()
                    && launch.as_slice() == launch_target
                    && word.as_slice() == word_target
        )
    }

    fn matches_launch(&self, launch_target: &[u64]) -> bool {
        matches!(
            self,
            Self::Bound { launch, .. } if self.is_live() && launch.as_slice() == launch_target
        )
    }
}

/// Upper bound on reuse protection credits earned by successful replays.
/// Caps how many unprotected evictions a retired graph can survive before
/// decaying back to pure LRU, while comfortably covering a multi-chunk
/// one-use prefill pass between decode turns.
const MAX_REUSE_PROTECTION: u8 = 16;

struct Instance<G> {
    /// Its identity, which a submission's replays name it by
    /// ([`Replays::record`]).
    identity: u64,
    graph: G,
    /// The parameters it binds once the work queued so far ran; unbound where
    /// that is unknown (`Replays::unbind`).
    bound: GraphBinding,
    /// Clock of its last replay.
    used: u64,
    /// Bounded reuse-protection credits earned by successful replays
    /// (`0..=MAX_REUSE_PROTECTION`). Eviction prefers unprotected graphs
    /// (`protection == 0`, e.g. one-use prefill chunks) before protected
    /// graphs (`protection > 0`), breaking ties by LRU (`used`), and decays
    /// older protected graphs by 1 whenever an unprotected victim is evicted
    /// ahead of them so a retired workload never stays pinned indefinitely.
    protection: u8,
    /// Number of active [`TakenGraphs`] checkouts currently holding this
    /// instance between lookup and issue. Checked-out instances are never
    /// evicted by [`Replays::fit_to`] or concurrently mutated on
    /// `!G::updates_in_flight()` backends.
    checked_out: usize,
}

/// Result of matching a submission's runs against kept graphs.
enum Chosen {
    /// Every run matched an existing graph.
    Complete(Vec<u64>),
    /// At least one run lacks a graph and must be recorded.
    Incomplete(Vec<Option<u64>>),
}

impl<G> Replays<G> {
    fn entries(&self) -> MutexGuard<'_, ReplayEntries<G>> {
        self.entries.lock().expect("native graph replays lock is never poisoned")
    }

    fn by_plan(&self) -> MutexGuard<'_, HashMap<u64, PlanCounts>> {
        self.by_plan.lock().expect("graph counts lock is never poisoned")
    }

    /// What the graphs cost serving so far.
    pub(crate) fn counts(&self) -> GraphReplays {
        GraphReplays {
            recorded: self.recorded.load(std::sync::atomic::Ordering::Relaxed),
            updated: self.updated.load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// Cumulative host wall time (seconds) spent recording/instantiating graphs.
    pub(crate) fn record_seconds(&self) -> f64 {
        self.record_nanos.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9
    }

    /// What the graphs of plan `plan`'s runs cost so far.
    pub(crate) fn plan_counts(&self, plan: u64) -> GraphReplays {
        self.by_plan()
            .get(&plan)
            .map_or(GraphReplays::default(), |entry| entry.counts)
    }

    /// Track a live plan key so its `by_plan` entry is pruned once every plan
    /// sharing that key has been dropped.
    pub(crate) fn register_plan(&self, plan: u64) {
        self.by_plan().entry(plan).or_default().live += 1;
    }

    /// Release a live plan key; removes its `by_plan` entry when no live plan
    /// remains for that key.
    pub(crate) fn unregister_plan(&self, plan: u64) {
        let mut by_plan = self.by_plan();
        if let Some(entry) = by_plan.get_mut(&plan) {
            entry.live = entry.live.saturating_sub(1);
            if entry.live == 0 {
                by_plan.remove(&plan);
            }
        }
    }

    /// Count a recording of a graph of `key` beside [`Self::record`]'s: one
    /// a backend makes again in replaying it (a Vulkan division formed
    /// again).
    /// Time a single graph recording closure and accumulate its wall-clock
    /// duration into `record_nanos` when it succeeds.
    fn timed_record<T, E>(&self, f: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
        let record_t0 = std::time::Instant::now();
        let out = f();
        if out.is_ok() {
            let record_ns = record_t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            self.record_nanos.fetch_add(record_ns, std::sync::atomic::Ordering::Relaxed);
        }
        out
    }

    pub(crate) fn count_recorded(&self, key: &[u64]) {
        self.recorded.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.of_plan(key, |counts| counts.recorded += 1);
    }

    fn count_updated(&self, key: &[u64]) {
        self.updated.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.of_plan(key, |counts| counts.updated += 1);
    }

    /// `count` on the counts of the plan `key` is a graph of.
    fn of_plan(&self, key: &[u64], count: impl FnOnce(&mut GraphReplays)) {
        let plan = *key.first().expect("a graph's key begins with its plan");
        count(&mut self.by_plan().entry(plan).or_default().counts);
    }
}

impl<G: RecordedGraph> Replays<G> {
    /// Choose, before a submission issues any work, the graph each of
    /// `graphs` replays, in order, and record those it lacks
    /// (`record(index)`, on Vulkan and Metal bound to that run's storage,
    /// on CUDA instantiated over placeholder storage, `cuda::record`), once
    /// `prepare` has run, outside the lock (CUDA's drain of the device's
    /// queued work), and the choice is made again. Returns each run's graph
    /// identity together with an RAII [`TakenGraphs`] checkout guard that
    /// prevents concurrent eviction or mutation until the submission finishes
    /// issuing.
    pub(crate) fn record(
        &self,
        graphs: &[Shaped],
        budget: GraphCensus,
        retained: &Arc<dyn Any + Send + Sync>,
        prepare: impl FnOnce() -> Result<(), CallError>,
        mut record: impl FnMut(usize) -> Result<G, CallError>,
    ) -> Result<(Vec<u64>, TakenGraphs<'_, G>), CallError> {
        let mut entries = self.entries();
        let taken = match Self::choose(&mut entries, graphs)? {
            Chosen::Complete(taken) => taken,
            Chosen::Incomplete(_) => {
                drop(entries);
                prepare()?;
                entries = self.entries();
                match Self::choose(&mut entries, graphs)? {
                    Chosen::Complete(taken) => taken,
                    Chosen::Incomplete(partial) => {
                        // The rest record a graph each, which every later run
                        // of that binding takes, and where updates run in
                        // queue order every later run of its shape.
                        let mut resolved = Vec::with_capacity(graphs.len());
                        let mut by_key: HashMap<&[u64], u64> = HashMap::new();
                        let mut by_key_bound: HashMap<(&[u64], &[u64], &[u64]), u64> = HashMap::new();
                        for index in 0..graphs.len() {
                            let identity = match partial[index] {
                                Some(identity) => identity,
                                None => {
                                    let Shaped { key, launch_bound, word_bound, deps } = &graphs[index];
                                    let existing = if G::updates_in_flight() {
                                        by_key.get(key.as_slice()).copied()
                                    } else {
                                        by_key_bound
                                            .get(&(key.as_slice(), launch_bound.as_slice(), word_bound.as_slice()))
                                            .copied()
                                    };
                                    match existing {
                                        Some(identity) => identity,
                                        None => {
                                            let graph = self.timed_record(|| record(index))?;
                                            let binding = if G::recorded_bound() {
                                                GraphBinding::Bound {
                                                    launch: launch_bound.clone(),
                                                    word: word_bound.clone(),
                                                    deps: deps.clone(),
                                                }
                                            } else {
                                                GraphBinding::Unbound
                                            };
                                            let identity = self.keep(&mut entries, key, graph, binding, retained);
                                            if G::updates_in_flight() {
                                                by_key.insert(key.as_slice(), identity);
                                            } else {
                                                by_key_bound.insert(
                                                    (key.as_slice(), launch_bound.as_slice(), word_bound.as_slice()),
                                                    identity,
                                                );
                                            }
                                            identity
                                        }
                                    }
                                }
                            };
                            resolved.push(identity);
                        }
                        resolved
                    }
                }
            }
        };
        Self::fit(&mut entries, &taken, budget);
        let guard = self.checkout(&mut entries, graphs.iter().zip(taken.iter().copied().map(Some)));
        drop(entries);
        Ok((taken, guard))
    }

    /// Like [`Self::record`], except when every unmatched run's shape already
    /// has at least one untaken recorded graph currently in flight, skip
    /// `prepare` and recording and return `None` for those busy runs so the
    /// caller can launch them directly without draining the device. Runs whose
    /// shape has no graph yet (or needs more graphs than exist for distinct
    /// runs within this submission) still call `prepare` and record normally.
    pub(crate) fn record_or_direct(
        &self,
        graphs: &[Shaped],
        budget: GraphCensus,
        cost: GraphCost,
        incoming_census: impl Fn(usize) -> GraphCensus,
        retained: &Arc<dyn Any + Send + Sync>,
        prepare: impl FnOnce() -> Result<(), CallError>,
        mut record: impl FnMut(usize) -> Result<G, CallError>,
    ) -> Result<(Vec<Option<u64>>, TakenGraphs<'_, G>), CallError> {
        let mut entries = self.entries();
        let taken: Vec<Option<u64>> = match Self::choose(&mut entries, graphs)? {
            Chosen::Complete(taken) => taken.into_iter().map(Some).collect(),
            Chosen::Incomplete(partial) => {
                if !Self::needs_recording(&entries, graphs, &partial) {
                    partial
                } else {
                    drop(entries);
                    prepare()?;
                    entries = self.entries();
                    match Self::choose(&mut entries, graphs)? {
                        Chosen::Complete(taken) => taken.into_iter().map(Some).collect(),
                        Chosen::Incomplete(partial) => {
                            let mut resolved: Vec<Option<u64>> = Vec::with_capacity(graphs.len());
                            let mut capacity_exhausted = false;
                            let mut by_key: HashMap<&[u64], u64> = HashMap::new();
                            let mut by_key_bound: HashMap<(&[u64], &[u64], &[u64]), u64> = HashMap::new();
                            for index in 0..graphs.len() {
                                let identity = match partial[index] {
                                    Some(identity) => Some(identity),
                                    None if capacity_exhausted => None,
                                    None => {
                                        let Shaped { key, launch_bound, word_bound, deps } = &graphs[index];
                                        let existing = if G::updates_in_flight() {
                                            by_key.get(key.as_slice()).copied()
                                        } else {
                                            by_key_bound
                                                .get(&(key.as_slice(), launch_bound.as_slice(), word_bound.as_slice()))
                                                .copied()
                                        };
                                        if let Some(identity) = existing {
                                            Some(identity)
                                        } else {
                                            let recorded = match self.timed_record(|| record(index)) {
                                                Ok(graph) => Some(graph),
                                                Err(ref error) if is_capacity_refusal(error) => {
                                                    let keep: Vec<u64> = resolved
                                                        .iter()
                                                        .chain(partial.iter().skip(index))
                                                        .flatten()
                                                        .copied()
                                                        .collect();
                                                    let incoming = incoming_census(index);
                                                    let target_weight =
                                                        graph_eviction_weight(cost, incoming).max(1);
                                                    let mut recovered = None;
                                                    loop {
                                                        let released = Self::release_for_weight(
                                                            &mut entries,
                                                            &keep,
                                                            cost,
                                                            target_weight,
                                                        );
                                                        if released.is_empty() {
                                                            break;
                                                        }
                                                        Self::defer_or_drop(&mut entries, released);
                                                        match self.timed_record(|| record(index)) {
                                                            Ok(graph) => {
                                                                recovered = Some(graph);
                                                                break;
                                                            }
                                                            Err(ref err) if is_capacity_refusal(err) => continue,
                                                            Err(err) => return Err(err),
                                                        }
                                                    }
                                                    if recovered.is_none() {
                                                        capacity_exhausted = true;
                                                    }
                                                    recovered
                                                }
                                                Err(error) => return Err(error),
                                            };
                                            match recorded {
                                                Some(graph) => {
                                                    let binding = if G::recorded_bound() {
                                                        GraphBinding::Bound {
                                                            launch: launch_bound.clone(),
                                                            word: word_bound.clone(),
                                                            deps: deps.clone(),
                                                        }
                                                    } else {
                                                        GraphBinding::Unbound
                                                    };
                                                    let identity = self.keep(&mut entries, key, graph, binding, retained);
                                                    if G::updates_in_flight() {
                                                        by_key.insert(key.as_slice(), identity);
                                                    } else {
                                                        by_key_bound.insert(
                                                            (key.as_slice(), launch_bound.as_slice(), word_bound.as_slice()),
                                                            identity,
                                                        );
                                                    }
                                                    Some(identity)
                                                }
                                                None => None,
                                            }
                                        }
                                    }
                                };
                                resolved.push(identity);
                            }
                            resolved
                        }
                    }
                }
            }
        };
        let ids: Vec<u64> = taken.iter().flatten().copied().collect();
        Self::fit(&mut entries, &ids, budget);
        let guard = self.checkout(&mut entries, graphs.iter().zip(taken.iter().copied()));
        drop(entries);
        Ok((taken, guard))
    }

    /// Increment `checked_out` on each chosen graph identity and return an
    /// RAII [`TakenGraphs`] guard that releases them on drop.
    fn checkout<'a, 's>(
        &'a self,
        entries: &mut ReplayEntries<G>,
        chosen: impl Iterator<Item = (&'s Shaped, Option<u64>)>,
    ) -> TakenGraphs<'a, G> {
        let mut checked_out = Vec::new();
        for (shaped, identity) in chosen {
            let Some(identity) = identity else {
                continue;
            };
            let key = entries
                .graphs
                .get_key_value(shaped.key.as_slice())
                .map(|(key, _)| key.clone());
            if let Some(key) = key {
                if let Some(instance) = entries
                    .graphs
                    .get_mut(key.as_ref())
                    .and_then(|replay| replay.graphs.find_mut(identity))
                {
                    instance.checked_out += 1;
                    checked_out.push((key, identity));
                }
            }
        }
        TakenGraphs { replays: self, checked_out }
    }

    /// Discard a single graph instance (e.g. after a mid-update error left it
    /// half-mutated), updating `total_census` and dropping or deferring it.
    fn discard_instance(entries: &mut ReplayEntries<G>, key: &[u64], identity: u64) {
        let Some((arc_key, _)) = entries.graphs.get_key_value(key) else {
            return;
        };
        let arc_key = arc_key.clone();
        let Entry::Occupied(mut entry) = entries.graphs.entry(arc_key) else {
            return;
        };
        let instance = match entry.get_mut().graphs.take(identity) {
            TakeOutcome::Taken(instance) => instance,
            TakeOutcome::Last => entry.remove().graphs.first,
            TakeOutcome::Missing => return,
        };
        entries.sub_census(instance.graph.census());
        Self::defer_or_drop(entries, vec![instance]);
    }

    /// Whether any unmatched run in `partial` genuinely requires recording a
    /// new graph (either its shape has no graph yet, or every existing graph
    /// of its shape is already taken by another run of this submission) rather
    /// than merely waiting on an untaken in-flight graph.
    fn needs_recording(entries: &ReplayEntries<G>, graphs: &[Shaped], partial: &[Option<u64>]) -> bool {
        let taken_ids: HashSet<u64> = partial.iter().flatten().copied().collect();
        for (index, slot) in partial.iter().enumerate() {
            if slot.is_some() {
                continue;
            }
            let Some(replay) = entries.graphs.get(graphs[index].key.as_slice()) else {
                return true;
            };
            let has_untaken_in_flight = replay
                .graphs
                .iter()
                .any(|instance| !taken_ids.contains(&instance.identity));
            if !has_untaken_in_flight {
                return true;
            }
        }
        false
    }

    /// Single-lock lookup and use for an unbound, host-only graph (a Metal
    /// schedule): zero allocations on cache hit, does not retain plan objects
    /// or pollute `by_plan`, and derives outside the lock on a miss.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn with_unbound(
        &self,
        key: &[u64],
        budget: GraphCensus,
        derive: impl FnOnce() -> G,
        use_graph: impl FnOnce(&mut G) -> Result<(), CallError>,
    ) -> Result<(), CallError> {
        let mut entries = self.entries();
        if let Some(graph) = entries.touch_first_mut(key) {
            let before = graph.census();
            let result = use_graph(graph);
            let after = graph.census();
            entries.replace_census(before, after);
            return result;
        }
        drop(entries);
        let graph = derive();
        let mut entries = self.entries();
        if let Some(graph) = entries.touch_first_mut(key) {
            let before = graph.census();
            let result = use_graph(graph);
            let after = graph.census();
            entries.replace_census(before, after);
            return result;
        }
        let incoming = graph.census();
        Self::fit_with(&mut entries, &[], incoming, budget);
        let identity = entries.next;
        entries.next += 1;
        entries.clock += 1;
        let used = entries.clock;
        entries.add_census(incoming);
        let replay = entries.graphs.entry(Arc::from(key)).or_insert(Replay {
            graphs: ReplayGraphs::singleton(Instance {
                identity,
                graph,
                bound: GraphBinding::Bound {
                    launch: Vec::new(),
                    word: Vec::new(),
                    deps: Vec::new(),
                },
                used,
                protection: 0,
                checked_out: 0,
            }),
            _retained: None,
            pinned: Vec::new(),
        });
        let graph = &mut replay.graphs.first_mut().graph;
        let before = graph.census();
        let result = use_graph(graph);
        let after = graph.census();
        entries.replace_census(before, after);
        result
    }

    /// Keep `per_flight` graphs of shape `key` for each of `flights`, those
    /// a launch of `per_flight` runs of it takes for each launch in flight,
    /// beside what every other family running it keeps, recorded ahead of
    /// them (`record`, after `prepare`, which runs only where one is to be
    /// recorded), each bound to nothing until its first replay; no release
    /// takes them while `flights` stands ([`Pinned`]), and this demand
    /// replaces only the one of the same `flights`, its family's.
    /// Graphs beyond `budget` that it does not keep are released, the least
    /// recently replayed first; its own past it break an invariant.
    pub(crate) fn ensure(
        &self,
        key: &[u64],
        per_flight: usize,
        flights: &Arc<std::sync::atomic::AtomicUsize>,
        budget: GraphCensus,
        retained: &Arc<dyn Any + Send + Sync>,
        prepare: impl FnOnce() -> Result<(), seismic_compiler::errors::ExecutionError>,
        mut record: impl FnMut() -> Result<G, seismic_compiler::errors::ExecutionError>,
    ) -> Result<(), seismic_compiler::errors::ExecutionError> {
        let kept = |entries: &ReplayEntries<G>| entries.graphs.get(key).map_or(0, |replay| replay.graphs.len());
        let beside = |entries: &ReplayEntries<G>| entries.graphs.get(key).map_or(0, |replay| replay.pinned_beside(flights));
        let mut entries = self.entries();
        let mut count = beside(&entries) + per_flight * flights.load(std::sync::atomic::Ordering::Acquire);
        if kept(&entries) < count {
            drop(entries);
            prepare()?;
            entries = self.entries();
            count = beside(&entries) + per_flight * flights.load(std::sync::atomic::Ordering::Acquire);
        }
        for _ in kept(&entries)..count {
            let graph = self.timed_record(&mut record)?;
            self.keep(&mut entries, key, graph, GraphBinding::Unbound, retained);
        }
        if let Some(replay) = entries.graphs.get_mut(key) {
            replay.pinned.retain(|pinned| !Arc::ptr_eq(&pinned.flights, flights));
            replay.pinned.push(Pinned { per_flight, flights: flights.clone() });
        }
        let own = entries
            .graphs
            .get(key)
            .map(|replay| replay.graphs.iter().map(|instance| instance.identity).collect::<Vec<_>>())
            .unwrap_or_default();
        Self::fit(&mut entries, &own, budget);
        Ok(())
    }

    /// Keep `graph`, just recorded, of shape `key`, binding `bound` (unbound
    /// until its first replay binds it): counted recorded, and the most
    /// recently used, so it is released after every graph kept before it.
    /// Returns its identity.
    fn keep(
        &self,
        entries: &mut ReplayEntries<G>,
        key: &[u64],
        graph: G,
        bound: GraphBinding,
        retained: &Arc<dyn Any + Send + Sync>,
    ) -> u64 {
        self.count_recorded(key);
        let identity = entries.next;
        entries.next += 1;
        entries.clock += 1;
        let used = entries.clock;
        entries.add_census(graph.census());
        let instance = Instance { identity, graph, bound, used, protection: 0, checked_out: 0 };
        if let Some(replay) = entries.graphs.get_mut(key) {
            replay.graphs.push(instance);
        } else {
            entries.graphs.insert(
                Arc::from(key),
                Replay {
                    graphs: ReplayGraphs::singleton(instance),
                    _retained: Some(retained.clone()),
                    pinned: Vec::new(),
                },
            );
        }
        identity
    }

    /// The graph each of `graphs` takes of those kept ([`Self::record`]),
    /// stamping each chosen graph as most recently used; returns
    /// [`Chosen::Incomplete`] where any run lacks a graph and must record one.
    ///
    /// Matches in three tiers, each O(R) over `graphs`:
    /// 1. Exact match on `(launch_bound, word_bound)` -> zero updates.
    /// 2. Match on `launch_bound` alone among idle, untaken graphs -> only
    ///    timeline-word nodes are updated (`ReplayUpdate::WordsOnly`), skipping
    ///    kernel parameter rebinding.
    /// 3. LRU fallback among remaining idle, untaken graphs.
    fn choose(entries: &mut ReplayEntries<G>, graphs: &[Shaped]) -> Result<Chosen, CallError> {
        entries.clock += 1;
        let clock = entries.clock;
        let mut taken: Vec<Option<u64>> = vec![None; graphs.len()];
        let mut taken_ids: HashSet<u64> = HashSet::new();
        let mut unmatched = graphs.len();
        // Tier 1: exact match on `(launch_bound, word_bound)`. Every run of
        // that exact binding shares the graph (requiring `idle()` on backends
        // where launching or updating an in-flight graph can block while
        // holding the driver context mutex).
        for (index, shaped) in graphs.iter().enumerate() {
            if let Some(replay) = entries.graphs.get_mut(shaped.key.as_slice()) {
                for instance in replay.graphs.iter_mut() {
                    if (G::updates_in_flight() || instance.checked_out == 0)
                        && instance.bound.matches_exact(&shaped.launch_bound, &shaped.word_bound)
                        && (G::updates_in_flight() || instance.graph.idle()?)
                    {
                        instance.used = clock;
                        taken[index] = Some(instance.identity);
                        taken_ids.insert(instance.identity);
                        unmatched -= 1;
                        break;
                    }
                }
            }
        }
        if unmatched == 0 {
            return Ok(Chosen::Complete(
                taken.into_iter().map(|id| id.expect("all runs matched")).collect(),
            ));
        }
        // Tiers 2 & 3: another takes a graph of its shape that may be updated
        // now — one no other run takes, unless updates run in queue order.
        // Unmatched runs sharing a key (or `(key, launch_bound, word_bound)`
        // when updates cannot overlap flight) share the same chosen graph in
        // O(R) per tier.
        if G::updates_in_flight() {
            let mut assigned_by_key: HashMap<&[u64], Option<u64>> = HashMap::new();
            for index in 0..graphs.len() {
                if taken[index].is_some() {
                    continue;
                }
                let key = graphs[index].key.as_slice();
                let chosen = match assigned_by_key.get(key) {
                    Some(&cached) => cached,
                    None => {
                        let picked = entries.graphs.get_mut(key).and_then(|replay| {
                            let best = replay.graphs.iter_mut().min_by_key(|instance| instance.used)?;
                            best.used = clock;
                            Some(best.identity)
                        });
                        assigned_by_key.insert(key, picked);
                        picked
                    }
                };
                if let Some(identity) = chosen {
                    taken[index] = Some(identity);
                    unmatched -= 1;
                }
            }
        } else {
            // Tier 2: match on `launch_bound` alone among idle, untaken graphs.
            // Checked before `idle()` so non-matching graphs incur zero driver
            // event queries, and run across all unmatched runs before Tier 3 so
            // LRU fallback never steals a graph that another run matches on
            // `launch_bound`.
            let mut tier2_assigned: HashMap<(&[u64], &[u64], &[u64]), Option<u64>> = HashMap::new();
            for index in 0..graphs.len() {
                if taken[index].is_some() {
                    continue;
                }
                let key = graphs[index].key.as_slice();
                let launch = graphs[index].launch_bound.as_slice();
                let word = graphs[index].word_bound.as_slice();
                let chosen = match tier2_assigned.get(&(key, launch, word)) {
                    Some(&cached) => cached,
                    None => {
                        let mut picked = None;
                        if let Some(replay) = entries.graphs.get_mut(key) {
                            let mut free: Option<&mut Instance<G>> = None;
                            for instance in replay.graphs.iter_mut() {
                                if !taken_ids.contains(&instance.identity)
                                    && instance.checked_out == 0
                                    && instance.bound.matches_launch(launch)
                                    && free.as_ref().is_none_or(|best| instance.used < best.used)
                                    && instance.graph.idle()?
                                {
                                    free = Some(instance);
                                }
                            }
                            if let Some(instance) = free {
                                instance.used = clock;
                                taken_ids.insert(instance.identity);
                                picked = Some(instance.identity);
                            }
                        }
                        tier2_assigned.insert((key, launch, word), picked);
                        picked
                    }
                };
                if let Some(identity) = chosen {
                    taken[index] = Some(identity);
                    unmatched -= 1;
                }
            }
            if unmatched == 0 {
                return Ok(Chosen::Complete(
                    taken.into_iter().map(|id| id.expect("all runs matched")).collect(),
                ));
            }
            // Tier 3: LRU fallback among remaining idle, untaken graphs.
            let mut tier3_assigned: HashMap<(&[u64], &[u64], &[u64]), Option<u64>> = HashMap::new();
            for index in 0..graphs.len() {
                if taken[index].is_some() {
                    continue;
                }
                let key = graphs[index].key.as_slice();
                let launch = graphs[index].launch_bound.as_slice();
                let word = graphs[index].word_bound.as_slice();
                let chosen = match tier3_assigned.get(&(key, launch, word)) {
                    Some(&cached) => cached,
                    None => {
                        let mut picked = None;
                        if let Some(replay) = entries.graphs.get_mut(key) {
                            let mut free: Option<&mut Instance<G>> = None;
                            for instance in replay.graphs.iter_mut() {
                                if !taken_ids.contains(&instance.identity)
                                    && instance.checked_out == 0
                                    && free.as_ref().is_none_or(|best| instance.used < best.used)
                                    && instance.graph.idle()?
                                {
                                    free = Some(instance);
                                }
                            }
                            if let Some(instance) = free {
                                instance.used = clock;
                                taken_ids.insert(instance.identity);
                                picked = Some(instance.identity);
                            }
                        }
                        tier3_assigned.insert((key, launch, word), picked);
                        picked
                    }
                };
                if let Some(identity) = chosen {
                    taken[index] = Some(identity);
                    unmatched -= 1;
                }
            }
        }
        if unmatched == 0 {
            Ok(Chosen::Complete(
                taken.into_iter().map(|id| id.expect("all runs matched")).collect(),
            ))
        } else {
            Ok(Chosen::Incomplete(taken))
        }
    }

    /// Release graphs while they exceed `budget`, the least recently
    /// replayed first: as a hold of it shrinks, so the graphs never hold
    /// more than their owners do. On backends where destroying an in-flight
    /// graph synchronizes on the driver context lock (`!G::updates_in_flight()`),
    /// any evicted graph still in flight is deferred in `pending_drop` until
    /// `idle()`.
    pub(crate) fn fit_to(&self, budget: GraphCensus) {
        let ready = {
            let mut entries = self.entries();
            let mut ready = Self::take_idle_drops(&mut entries);
            let released = Self::release_beyond(&mut entries, &[], GraphCensus::default(), budget).0;
            ready.extend(Self::partition_ready_drops(&mut entries, released));
            ready
        };
        // Dropped after the lock, as what they keep may drop holds.
        drop(ready);
    }

    /// Run `replay` with graph `identity` of `shaped`'s shape, which
    /// [`Self::record`] chose for this run, having first run `update` on it
    /// where it binds other parameters than `shaped`'s: `ReplayUpdate::Launches`
    /// when launch parameters changed or were unbound (counted in `updated`),
    /// `ReplayUpdate::WordsOnly` when only timeline-word bindings changed (not
    /// counted in `updated`, as launches are not rebound).
    pub(crate) fn replay(
        &self,
        shaped: &Shaped,
        identity: u64,
        update: impl FnOnce(&mut G, ReplayUpdate) -> Result<(), CallError>,
        replay: impl FnOnce(&mut G) -> Result<(), CallError>,
    ) -> Result<(), CallError> {
        self.replay_with_deps(shaped, identity, || shaped.deps.clone(), update, replay)
    }

    /// Like [`Self::replay`], collecting non-owning weak dependencies lazily
    /// via `collect_deps` only when `needs_update` is true so Tier-1 hits avoid
    /// all `Weak` refcount cloning and `HashSet` deduplication.
    pub(crate) fn replay_with_deps(
        &self,
        shaped: &Shaped,
        identity: u64,
        collect_deps: impl FnOnce() -> Vec<WeakDep>,
        update: impl FnOnce(&mut G, ReplayUpdate) -> Result<(), CallError>,
        replay: impl FnOnce(&mut G) -> Result<(), CallError>,
    ) -> Result<(), CallError> {
        let mut entries = self.entries();
        let entries = &mut *entries;
        entries.clock += 1;
        let clock = entries.clock;
        let instance = entries
            .graphs
            .get_mut(shaped.key.as_slice())
            .and_then(|replay| replay.graphs.find_mut(identity))
            .expect("a submission replays only graphs chosen for it");
        instance.used = clock;
        let before = instance.graph.census();
        let needs_update = !instance.bound.matches_exact(&shaped.launch_bound, &shaped.word_bound);
        if needs_update {
            let kind = if instance.bound.matches_launch(&shaped.launch_bound) {
                ReplayUpdate::WordsOnly
            } else {
                ReplayUpdate::Launches
            };
            // Mark unbound while mutating; on mid-update error, discard the
            // mutated instance completely so no future replay observes
            // half-updated state.
            instance.bound = GraphBinding::Unbound;
            if let Err(err) = update(&mut instance.graph, kind) {
                let after = instance.graph.census();
                entries.replace_census(before, after);
                Self::discard_instance(entries, &shaped.key, identity);
                return Err(err);
            }
            // Publish binding metadata only after every update succeeded.
            let deps = if shaped.deps.is_empty() {
                collect_deps()
            } else {
                shaped.deps.clone()
            };
            instance.bound = GraphBinding::Bound {
                launch: shaped.launch_bound.clone(),
                word: shaped.word_bound.clone(),
                deps,
            };
            if kind == ReplayUpdate::Launches {
                self.count_updated(&shaped.key);
            }
        }
        let outcome = replay(&mut instance.graph);
        if outcome.is_ok() {
            instance.protection = instance.protection.saturating_add(1).min(MAX_REUSE_PROTECTION);
        }
        let after = instance.graph.census();
        entries.replace_census(before, after);
        outcome
    }

    /// Drop every graph if `unheld` says, under this lock, that no hold of
    /// the device's graph budget is live (`GraphHold::drop`): none can then
    /// be replayed, and each keeps its plans, which hold the device. A hold
    /// taken after the check records only once this lock is released. The
    /// graphs drop after it is, as what they keep may drop holds.
    pub(crate) fn clear_unheld(&self, unheld: impl FnOnce() -> bool) {
        let graphs = {
            let mut entries = self.entries();
            if !unheld() {
                return;
            }
            entries.total_census = GraphCensus::default();
            std::mem::take(&mut entries.graphs)
        };
        drop(graphs);
    }

    /// Forget what the graphs of `graphs`' shapes bind, after their
    /// submission failed before every update it queued was committed: an
    /// update carried in queued work (Vulkan's) runs only with that work, so
    /// a graph's next replay updates it whole, `forget` dropping the graph's
    /// own record of its bindings.
    pub(crate) fn unbind(&self, graphs: &[Shaped], mut forget: impl FnMut(&mut G)) {
        let mut entries = self.entries();
        let mut changed = false;
        for shaped in graphs {
            if let Some(replay) = entries.graphs.get_mut(shaped.key.as_slice()) {
                for instance in replay.graphs.iter_mut() {
                    instance.bound = GraphBinding::Unbound;
                    let before = instance.graph.census();
                    forget(&mut instance.graph);
                    if instance.graph.census() != before {
                        changed = true;
                    }
                }
            }
        }
        if changed {
            entries.recompute_census();
        }
    }

    /// Fit the graphs to `budget` now that the submission taking `taken` has
    /// replayed: a graph's census can change as it is replayed (a Vulkan
    /// division recorded again, `vulkan::Divided`).
    pub(crate) fn fit_after_replay(&self, taken: &[u64], budget: GraphCensus) {
        let mut entries = self.entries();
        Self::fit(&mut entries, taken, budget);
    }

    /// Release graphs no run of the submission takes (`taken`), the least
    /// recently replayed first, while the graphs exceed `budget`. The budget
    /// holds every graph its owners' runs in flight can need, so the submission's
    /// own past it break an invariant.
    fn fit(entries: &mut ReplayEntries<G>, taken: &[u64], budget: GraphCensus) {
        Self::fit_with(entries, taken, GraphCensus::default(), budget);
    }

    fn take_idle_drops(entries: &mut ReplayEntries<G>) -> Vec<Instance<G>> {
        if entries.pending_drop.is_empty() {
            return Vec::new();
        }
        let mut ready = Vec::new();
        let mut idx = 0;
        while idx < entries.pending_drop.len() {
            if G::updates_in_flight()
                || entries.pending_drop[idx].graph.idle().unwrap_or(false)
            {
                ready.push(entries.pending_drop.swap_remove(idx));
            } else {
                idx += 1;
            }
        }
        ready
    }

    fn drain_idle_drops(entries: &mut ReplayEntries<G>) {
        drop(Self::take_idle_drops(entries));
    }

    fn partition_ready_drops(entries: &mut ReplayEntries<G>, released: Vec<Instance<G>>) -> Vec<Instance<G>> {
        if G::updates_in_flight() {
            return released;
        }
        let mut ready = Vec::new();
        for instance in released {
            if instance.graph.idle().unwrap_or(false) {
                ready.push(instance);
            } else {
                entries.pending_drop.push(instance);
            }
        }
        ready
    }

    fn defer_or_drop(entries: &mut ReplayEntries<G>, released: Vec<Instance<G>>) {
        drop(Self::partition_ready_drops(entries, released));
    }

    fn fit_with(entries: &mut ReplayEntries<G>, taken: &[u64], incoming: GraphCensus, budget: GraphCensus) {
        Self::drain_idle_drops(entries);
        let (released, held) = Self::release_beyond(entries, taken, incoming, budget);
        assert!(
            held.within(budget),
            "a submission's graphs, {held:?}, exceed every graph its owners hold, {budget:?}"
        );
        Self::defer_or_drop(entries, released);
    }

    /// Take out graphs no run of a submission takes (`taken`), the least
    /// recently replayed first, while the kept graphs plus `incoming` exceed
    /// `budget`; returns them, to be dropped, and the census of those kept
    /// (including `incoming`).
    fn release_beyond(
        entries: &mut ReplayEntries<G>,
        taken: &[u64],
        incoming: GraphCensus,
        budget: GraphCensus,
    ) -> (Vec<Instance<G>>, GraphCensus) {
        let fast_held = entries
            .total_census
            .plus(incoming)
            .expect("a device's recorded graphs' census fits u64");
        if fast_held.within(budget) {
            return (Vec::new(), fast_held);
        }
        // Recompute exact census on the cold path so a stale `largest` bound
        // from an earlier eviction cannot trigger unnecessary evictions.
        let mut held = entries
            .recompute_census()
            .plus(incoming)
            .expect("a device's recorded graphs' census fits u64");
        if held.within(budget) {
            return (Vec::new(), held);
        }
        let released = Self::evict_until(entries, taken, |census| {
            held = held.minus(census).expect("a kept graph is part of the census");
            held.within(budget)
        });
        (released, held)
    }

    /// Evict untaken, unpinned cached graphs in victim order until the
    /// cumulative released byte cost (or launch weight when `cost` is
    /// `GraphCost::None`) is at least `target_weight`, or until no more
    /// unpinned graphs remain.
    fn release_for_weight(
        entries: &mut ReplayEntries<G>,
        taken: &[u64],
        cost: GraphCost,
        target_weight: u64,
    ) -> Vec<Instance<G>> {
        let mut released_weight = 0u64;
        Self::evict_until(entries, taken, |census| {
            released_weight = released_weight.saturating_add(graph_eviction_weight(cost, census));
            released_weight >= target_weight
        })
    }

    /// Single shared victim-selection and bounded-protection eviction path for
    /// both `release_beyond` and `release_for_weight`.
    ///
    /// Evicts untaken, unpinned graphs ordered by `(protection > 0, used, identity)`
    /// so single-use graphs (`protection == 0`, e.g. wide prefill chunks) are
    /// evicted before recently replayed graphs (`protection > 0`). Whenever an
    /// unprotected victim is evicted ahead of older protected graphs, each
    /// older protected graph decays its `protection` by 1 so a retired working
    /// set can never remain pinned indefinitely across a workload phase switch.
    fn evict_until(
        entries: &mut ReplayEntries<G>,
        taken: &[u64],
        mut stop: impl FnMut(GraphCensus) -> bool,
    ) -> Vec<Instance<G>> {
        let taken_set: HashSet<u64> = taken.iter().copied().collect();
        let mut others = entries
            .graphs
            .iter()
            .flat_map(|(key, replay)| {
                replay.graphs.iter().filter(|instance| instance.checked_out == 0).map(move |instance| {
                    (instance.protection > 0, instance.used, instance.identity, key.clone())
                })
            })
            .filter(|(_, _, identity, _)| !taken_set.contains(identity))
            .collect::<Vec<_>>();
        others.sort_unstable();
        let mut released = Vec::new();
        let mut max_unprotected_evicted_used: Option<u64> = None;
        for (was_protected, used, identity, key) in others {
            let Entry::Occupied(mut entry) = entries.graphs.entry(key) else {
                unreachable!("an other graph's shape is recorded");
            };
            // A shape's graphs kept for its launches in flight stay.
            if entry.get().graphs.len() <= entry.get().pinned() {
                continue;
            }
            let instance = match entry.get_mut().graphs.take(identity) {
                TakeOutcome::Taken(instance) => instance,
                TakeOutcome::Last => entry.remove().graphs.first,
                TakeOutcome::Missing => unreachable!("an other graph is kept"),
            };
            let census = instance.graph.census();
            entries.sub_census(census);
            if !was_protected {
                max_unprotected_evicted_used =
                    Some(max_unprotected_evicted_used.map_or(used, |prev| prev.max(used)));
            }
            released.push(instance);
            if stop(census) {
                break;
            }
        }
        if let Some(cutoff) = max_unprotected_evicted_used {
            for replay in entries.graphs.values_mut() {
                for instance in replay.graphs.iter_mut() {
                    if !taken_set.contains(&instance.identity)
                        && instance.protection > 0
                        && instance.used < cutoff
                    {
                        instance.protection -= 1;
                    }
                }
            }
        }
        released
    }
}

/// Marginal eviction weight of one graph's `census` under `cost`:
/// - `GraphCost::Pooled`: exact marginal driver bytes (`graphs * graph + launches * launch`),
///   without rounding each victim up to a full pool granule.
/// - `GraphCost::Chunked`: exact device + upload bytes (`cost.bytes(census)`).
/// - `GraphCost::None`: launch count (at least 1 per graph) when graphs hold no
///   device memory.
fn graph_eviction_weight(cost: GraphCost, census: GraphCensus) -> u64 {
    match cost {
        GraphCost::Pooled { graph, launch, .. } => census
            .graphs
            .saturating_mul(graph)
            .saturating_add(census.launches.saturating_mul(launch)),
        GraphCost::Chunked { .. } => cost
            .bytes(census)
            .map_or(u64::MAX, |b| b.device.saturating_add(b.upload)),
        GraphCost::None => census.launches.max(census.graphs),
    }
}

/// Whether `error` is a memory-capacity refusal from the driver or ledger
/// during graph recording, which [`Replays::record_or_direct`] can recover
/// from by evicting untaken cached graphs and/or falling back to direct
/// stream-ordered launch.
fn is_capacity_refusal(error: &CallError) -> bool {
    matches!(
        error,
        CallError::Execution(
            seismic_compiler::errors::ExecutionError::DeviceRefused { .. }
                | seismic_compiler::errors::ExecutionError::AllocationCapacity { .. }
        )
    )
}
