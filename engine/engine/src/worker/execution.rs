//! The worker's thread-confined execution owner over the family-neutral
//! scheduler. Only the closed scheduler command vocabulary reaches it.

use crate::error::UnloadCause;
use crate::execution::{LoadPricing, load_measures};
use crate::census::AllocationCensus;
use perchcore_executor::{
    ConditioningOverlay, ExpertCover, FeatureReader, FeatureRef, FeatureRows, FeatureSpan,
    Operation, ProgramFamily, RequestId, ResourceDomainId, ResourceKind, Sampling, SelectSpec,
    ShardedMeshExecutor, TokenId,
};
use perchcore_generation::{
    FinishReason, FrontGrant, Generation, Method, MethodCheckpoint, MethodChoice, MethodEffects,
    OutputToken, PrefixReuse, RoundStart, StartedRound,
};
use perchcore_scheduler::{
    owner::{AdmissionError, Owner, Ran, Status},
    prefix_cache::{CachePoint, PrefixCache, PrefixCacheCapacity, PrefixPath, PrefixRetention},
    protocol::{
        AdmitRequest, RequestSnapshot, RoomAnswer, RoomGrant, RoomRefusal, WorkerCommand,
        WorkerReply,
    },
    publication::{
        CapacityResource, ModelUnloadCause, PublicationQueue, PublicationSender, PublishError,
        RequestError, RequestTimings, ServiceCapacityError,
    },
    serving::ServingCensus,
    worker::{Driven, Event, Reread, Wakes},
    ServiceLimits,
};
use perchcore_state::{MeshCheckpoint, MeshSequenceState};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::task::Waker;
use std::time::{Duration, Instant};

/// Upper bound on waiting for an in-flight step to retire during graceful
/// worker drain (`Event::Close` or memory-pressure unload). Strictly below
/// `controller::GRACEFUL_EXIT` (2 s) so a worker whose flight stalls on
/// shutdown still announces `Unloaded` cleanly instead of timing out as
/// `worker_unresponsive` and getting `SIGKILL`ed.
const DRAIN_TIMEOUT: Duration = Duration::from_millis(1500);

/// Flush every durable effect of the load before `WorkerMessage::Unloaded` is
/// announced: both thread-local executor durability (`perchcore_executor::settle`)
/// and compiled program cache writes (`seismic::ProgramStore::user().settle()`).
/// Once `Unloaded` hits IPC, only `_exit` remains.
fn settle_durable_effects() {
    perchcore_executor::settle::settle();
    seismic::ProgramStore::user().settle();
}

#[derive(Default)]
enum WatchState {
    #[default]
    Empty,
    Waiting(Waker),
    Ready(AllocationCensus),
}

/// The census the owner counted last and the session has not sent yet:
/// published by the owner as its count changes after a run, taken by the
/// session, which sends it to the host. Pushed on change, never sampled.
#[derive(Default)]
pub(crate) struct CensusWatch {
    state: Mutex<WatchState>,
}

impl CensusWatch {
    fn publish(&self, counted: AllocationCensus) {
        let prev = std::mem::replace(&mut *self.state.lock().unwrap(), WatchState::Ready(counted));
        if let WatchState::Waiting(waker) = prev {
            waker.wake();
        }
    }

    /// The census counted since the last take; otherwise `waker` is woken
    /// once one is.
    pub(crate) fn take(&self, waker: &Waker) -> Option<AllocationCensus> {
        let mut state = self.state.lock().unwrap();
        match std::mem::replace(&mut *state, WatchState::Empty) {
            WatchState::Ready(counted) => Some(counted),
            WatchState::Empty | WatchState::Waiting(_) => {
                *state = WatchState::Waiting(waker.clone());
                None
            }
        }
    }
}

/// The execution lifecycle. Every transition moves the owner by value.
enum Execution<F: ProgramFamily> {
    Serving(Owner<F>),
    /// Every request has been terminated with the cause; the in-flight group
    /// finishes, then `Stopped`.
    Draining(Owner<F>, UnloadCause, Instant),
    Stopped {
        cause: UnloadCause,
        /// The owner whose execution stopped, what it owed settled: it drops
        /// after the stop is announced, so a worker process's end, which needs
        /// none of its teardown, can answer first and cut that teardown short.
        ended: Option<Owner<F>>,
    },
}

/// The census last counted and the `Owner::census_key` it was counted at:
/// nothing it counts changes while the key stands, and readings never move it.
struct CountedCensus {
    key: (u64, Option<ExpertCover>),
    census: AllocationCensus,
}

pub(crate) struct ExecutionOwner<F: ProgramFamily> {
    execution: Execution<F>,
    method: Arc<dyn Method>,
    /// What prices the load, which prices it again, measuring nothing,
    /// once the service stores new measurement records.
    pricing: LoadPricing,
    /// Where the census goes as it changes, and what it was last.
    census: Arc<CensusWatch>,
    last_census: Option<CountedCensus>,
}

impl<F: ProgramFamily> ExecutionOwner<F> {
    pub fn new(owner: Owner<F>, method: Arc<dyn Method>, pricing: LoadPricing, census: Arc<CensusWatch>) -> Self {
        Self {
            execution: Execution::Serving(owner),
            method,
            pricing,
            census,
            last_census: None,
        }
    }

    /// Publish `owner`'s census where its count changed since the last,
    /// counted only once what the ledgers hold, or the expert bank's cover,
    /// moved since then (`Owner::census_key`).
    fn count(&mut self, owner: &Owner<F>) -> Result<(), String> {
        let key = owner.census_key();
        if self.last_census.as_ref().is_some_and(|last| last.key == key) {
            return Ok(());
        }
        let census = AllocationCensus { stores: owner.store_allocations(), serving: owner.serving_census()? };
        if self.last_census.as_ref().map(|last| &last.census) != Some(&census) {
            self.census.publish(census.clone());
        }
        self.last_census = Some(CountedCensus { key, census });
        Ok(())
    }

    /// Move the execution out for a transition. The placeholder is truthful:
    /// a transition that panics has stopped execution.
    fn take(&mut self) -> Execution<F> {
        std::mem::replace(
            &mut self.execution,
            Execution::Stopped {
                cause: UnloadCause::Internal {
                    reason: "execution transition interrupted".into(),
                },
                ended: None,
            },
        )
    }
}

/// The admission refusal of an execution that is draining or stopped.
fn unloaded(cause: &UnloadCause) -> AdmissionError {
    match cause {
        UnloadCause::MemoryPressure => AdmissionError::ModelUnloaded {
            cause: ModelUnloadCause::MemoryPressure,
        },
        UnloadCause::Shutdown | UnloadCause::DeviceLost { .. } | UnloadCause::Internal { .. } => {
            AdmissionError::Refused(RequestError::WorkerClosed)
        }
    }
}

impl<F: ProgramFamily> Driven for ExecutionOwner<F> {
    type Stopped = UnloadCause;

    fn command(&mut self, command: WorkerCommand, now: u64) -> Result<WorkerReply, String> {
        match command {
            WorkerCommand::Admit(AdmitRequest {
                seed,
                input,
                retention,
                output_capacity,
            }) => match &mut self.execution {
                Execution::Serving(owner) => {
                    let generation = seed.into_generation(self.method.clone())?;
                    Ok(
                        match owner.admit(generation, input, retention, output_capacity, now) {
                            Ok((request, receiver)) => WorkerReply::Admitted { request, receiver },
                            Err(error) => WorkerReply::AdmissionRefused(error),
                        },
                    )
                }
                Execution::Draining(_, cause, _) | Execution::Stopped { cause, .. } => {
                    Ok(WorkerReply::AdmissionRefused(unloaded(cause)))
                }
            },
            WorkerCommand::Stop { request } => {
                if let Execution::Serving(owner) | Execution::Draining(owner, _, _) =
                    &mut self.execution
                {
                    owner.stop(request);
                }
                Ok(WorkerReply::Acknowledged)
            }
            WorkerCommand::Status { request } => Ok(WorkerReply::Status(match &self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _, _) => {
                    owner.snapshot(request)
                }
                Execution::Stopped { .. } => None,
            })),
            WorkerCommand::Observe => match &self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _, _) => owner.observe(),
                Execution::Stopped { cause, .. } => Err(format!("execution stopped: {cause}")),
            },
            WorkerCommand::ClaimMeasurementRoom { bytes } => Ok(WorkerReply::MeasurementRoom(match &mut self.execution {
                Execution::Serving(owner) => owner.claim_measurement_room(bytes),
                // An ending model holds no claim; its end answers the host.
                Execution::Draining(..) | Execution::Stopped { .. } => RoomGrant::released(),
            })),
            WorkerCommand::AttachMeasurementProcess { process } => {
                if let Execution::Serving(owner) | Execution::Draining(owner, _, _) = &mut self.execution {
                    owner.attach_measurement_process(process);
                }
                Ok(WorkerReply::Acknowledged)
            }
            WorkerCommand::Reprice => {
                match &mut self.execution {
                    // The costs the load planned on, found pending again, end it.
                    Execution::Serving(owner) => owner.measure_load(load_measures(&self.pricing)?),
                    // An ending model has nothing left to price.
                    Execution::Draining(..) | Execution::Stopped { .. } => {}
                }
                Ok(WorkerReply::Acknowledged)
            }
        }
    }

    fn event(&mut self, event: Event, _: u64) {
        match event {
            // The owner reconciles its flight when it next runs.
            Event::Completion => {}
            Event::Publication(request, wake) => match &mut self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _, _) => {
                    owner.publication_wake(request, wake)
                }
                Execution::Stopped { .. } => {}
            },
            Event::ReleaseMeasurementRoom => {
                if let Execution::Serving(owner) | Execution::Draining(owner, _, _) = &mut self.execution {
                    owner.release_measurement_room();
                }
            }
            Event::Cancel(request) => match &mut self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _, _) => owner.cancel(request),
                Execution::Stopped { .. } => {}
            },
            // The owner reads memory when it next runs: the reader marks the
            // pressure event it was woken for.
            Event::MemoryPressure => {}
            // The worker's timed reading is due: the owner reads memory when
            // it next runs.
            Event::Reread => match &mut self.execution {
                Execution::Serving(owner) | Execution::Draining(owner, _, _) => owner.reread(),
                Execution::Stopped { .. } => {}
            },
            Event::Close => {
                self.execution = match self.take() {
                    Execution::Serving(mut owner) => {
                        owner.terminate_all(RequestError::WorkerClosed);
                        Execution::Draining(owner, UnloadCause::Shutdown, Instant::now())
                    }
                    draining @ Execution::Draining(..) => draining,
                    stopped @ Execution::Stopped { .. } => stopped,
                }
            }
        }
    }

    fn run(&mut self, now: u64) -> Result<Reread, UnloadCause> {
        loop {
            match self.take() {
                Execution::Serving(owner) => match owner.run(now) {
                    Ok((owner, Ran { unload: true, .. })) => {
                        self.execution = Execution::Draining(owner, UnloadCause::MemoryPressure, Instant::now())
                    }
                    Ok((owner, Ran { reread, .. })) => match self.count(&owner) {
                        Ok(()) => {
                            self.execution = Execution::Serving(owner);
                            return Ok(reread);
                        }
                        Err(reason) => {
                            self.execution = Execution::Stopped {
                                cause: UnloadCause::Internal { reason },
                                ended: Some(owner),
                            }
                        }
                    },
                    Err(error) => {
                        self.execution = Execution::Stopped {
                            cause: UnloadCause::from(&error),
                            ended: None,
                        }
                    }
                },
                Execution::Draining(owner, cause, started) => match owner.run(now) {
                    Ok((owner, Ran { in_flight: false, .. })) => {
                        self.execution = Execution::Stopped { cause, ended: Some(owner) }
                    }
                    // A draining owner waits for its flight up to
                    // `DRAIN_TIMEOUT` (< controller `GRACEFUL_EXIT`), keeping
                    // `ended: Some(owner)` on timeout so `Stopped` announces
                    // `Unloaded` immediately before dropping `owner`.
                    Ok((owner, Ran { .. })) => {
                        let elapsed = started.elapsed();
                        if elapsed >= DRAIN_TIMEOUT {
                            tracing::warn!(
                                elapsed_ms = elapsed.as_millis() as u64,
                                %cause,
                                "worker drain timed out with in-flight work; stopping cleanly"
                            );
                            self.execution = Execution::Stopped { cause, ended: Some(owner) };
                        } else {
                            let remaining = DRAIN_TIMEOUT.saturating_sub(elapsed);
                            self.execution = Execution::Draining(owner, cause, started);
                            return Ok(Reread::After(remaining.min(Duration::from_millis(50))));
                        }
                    }
                    Err(error) => {
                        self.execution = Execution::Stopped {
                            cause: UnloadCause::from(&error),
                            ended: None,
                        }
                    }
                },
                Execution::Stopped { cause, ended } => {
                    // Before the stop is announced, every durable effect of
                    // the load is made (`perchcore_executor::settle` and
                    // `seismic::ProgramStore::user().settle()`).
                    settle_durable_effects();
                    self.execution = Execution::Stopped { cause: cause.clone(), ended };
                    return Err(cause);
                }
            }
        }
    }
}

struct HostFeatureReader<'a> {
    rows: Option<&'a FeatureRows>,
    boundary: Option<FeatureRef>,
}

impl<'a> HostFeatureReader<'a> {
    fn empty() -> Self {
        Self {
            rows: None,
            boundary: None,
        }
    }

    fn new(rows: Option<&'a FeatureRows>, boundary: Option<FeatureRef>) -> Self {
        Self { rows, boundary }
    }
}

/// Construct the logical `FeatureRef` and its independently owned single-row
/// boundary `FeatureRef` (representing the chunk's final row) for host-staged
/// sharded features, as required by MTP priming (`mtp.rs`).
fn sharded_feature_ref(
    domain: ResourceDomainId,
    feats: &FeatureRows,
) -> Result<(FeatureRef, FeatureRef), perchcore_executor::ResourceError> {
    let boundary = FeatureRef::logical(domain.clone(), 1, feats.row_bytes())?;
    let features = FeatureRef::logical(domain, feats.rows(), feats.row_bytes())?
        .with_boundary(boundary.clone())?;
    Ok((features, boundary))
}

impl FeatureReader for HostFeatureReader<'_> {
    fn read(&mut self, span: &FeatureSpan) -> Result<FeatureRows, String> {
        let rows = self
            .rows
            .ok_or_else(|| "sharded step produced no draft features".to_owned())?;
        if self.boundary.as_ref().is_some_and(|b| b == &span.features) {
            if span.start != 0 || span.count != 1 {
                return Err(format!(
                    "boundary feature span out of bounds: start={} count={}",
                    span.start, span.count
                ));
            }
            return rows.slice(rows.rows() - 1, 1).map_err(|e| e.to_string());
        }
        rows.slice(span.start, span.count)
            .map_err(|e| e.to_string())
    }
}

const MAX_SHARDED_PRESSURE_RECLAIMS: usize = 8;

/// Attempt one step of VRAM/state pressure relief for a sharded worker
/// operation (`step_tokens`, `step_verify`, `step_drafter`, `encode_vision`):
///
/// 1. Evict one idle unheld `prefix_cache` entry and synchronously shrink
///    empty state pool blocks back to the device driver.
/// 2. Otherwise invoke `executor.reclaim_under_pressure()` (evicting idle
///    non-decode row classes, pipelined banks, empty state pools, and
///    streamed expert bank slots). Continues across consecutive calls while
///    `reclaim_under_pressure()` returns `> 0` bytes, and always permits the
///    first pressure-reclaim retry even when `reclaim_under_pressure()`
///    returns `0` (e.g. non-bank executors or transient driver blips).
///
/// Returns `true` iff the caller should retry the failed operation.
fn try_relieve_sharded_pressure<E: ShardedExecutorOps>(
    executor: &mut E,
    prefix_cache: &mut PrefixCache<MeshCheckpoint>,
    active: &VecDeque<Box<ShardedRequest>>,
    req_held_ids: &BTreeSet<u64>,
    rank0_only: bool,
    pressure_reclaims: &mut usize,
) -> bool {
    let mut held = ShardedExecutionOwner::<E>::held_entries_with(prefix_cache, active, None);
    held.extend(req_held_ids.iter().copied());
    if prefix_cache.evict_one(&held) {
        executor.reclaim_state_pools();
        return true;
    }
    if *pressure_reclaims < MAX_SHARDED_PRESSURE_RECLAIMS {
        let reclaimed = if rank0_only {
            executor.reclaim_rank0_under_pressure()
        } else {
            executor.reclaim_under_pressure()
        };
        let first_attempt = *pressure_reclaims == 0;
        *pressure_reclaims += 1;
        return reclaimed > 0 || first_attempt;
    }
    false
}

/// Execute a batch of `Operation::Head` drafter transactions on rank 0 against
/// `head_seq` and reconcile each outcome into `generation`, retrying with
/// prefix-cache eviction and progressive VRAM reclaim on recoverable
/// allocation refusals (e.g. `provision sharded drafter head state`).
#[allow(clippy::too_many_arguments)]
fn run_sharded_head_operations<E: ShardedExecutorOps>(
    executor: &mut E,
    prefix_cache: &mut PrefixCache<MeshCheckpoint>,
    active: &VecDeque<Box<ShardedRequest>>,
    req_held_ids: &BTreeSet<u64>,
    request_id: RequestId,
    head_seq_slot: &mut Option<perchcore_state::SequenceState>,
    generation: &mut Generation,
    operations: Vec<Operation>,
) -> Result<(), String> {
    for op in operations {
        let mut cur_head_seq = head_seq_slot
            .take()
            .ok_or_else(|| "sharded drafter operation requires active head sequence".to_owned())?;
        let mut pressure_reclaims = 0usize;
        let (next_head_seq, outcome) = loop {
            match executor.step_drafter(cur_head_seq, &op) {
                Ok(ok) => break ok,
                Err((Some(seq_back), err)) => {
                    if !executor.is_quarantined()
                        && is_sharded_state_pressure_error(&err)
                        && try_relieve_sharded_pressure(
                            executor,
                            prefix_cache,
                            active,
                            req_held_ids,
                            true,
                            &mut pressure_reclaims,
                        )
                    {
                        cur_head_seq = seq_back;
                        continue;
                    }
                    *head_seq_slot = Some(seq_back);
                    return Err(err);
                }
                Err((None, err)) => {
                    *head_seq_slot = None;
                    return Err(err);
                }
            }
        };
        if let perchcore_executor::Outcome::Head { proposals, .. } = &outcome {
            let drafted: Vec<TokenId> = proposals
                .iter()
                .filter_map(|sel| match sel {
                    perchcore_executor::Selected::Token(tok) => Some(*tok),
                    _ => None,
                })
                .collect();
            if !drafted.is_empty() {
                executor.notify_draft_tokens(request_id, &drafted);
            }
        }
        let transition = match generation.prepare_method_transition(&op, &outcome) {
            Ok(t) => t,
            Err(err) => {
                *head_seq_slot = Some(next_head_seq);
                return Err(err);
            }
        };
        generation.commit_method_transition(transition);
        *head_seq_slot = Some(next_head_seq);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlushOutcome {
    Drained,
    Full,
    Closed,
}

/// Per-request unpublished output buffer that guarantees zero dropped tokens
/// on `PublishError::Full` and forbids completing a request while any output
/// chunk remains unpublished.
#[derive(Default)]
struct ShardedOutputBuffer {
    pending: VecDeque<Vec<OutputToken>>,
    pending_finish: Option<(FinishReason, RequestTimings)>,
}

impl ShardedOutputBuffer {
    fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    fn has_pending_finish(&self) -> bool {
        self.pending_finish.is_some()
    }

    fn push_output(&mut self, tokens: Vec<OutputToken>) {
        if !tokens.is_empty() {
            self.pending.push_back(tokens);
        }
    }

    fn set_finish(&mut self, finish: FinishReason, timings: RequestTimings) {
        self.pending_finish = Some((finish, timings));
    }

    fn flush(&mut self, sender: &mut PublicationSender) -> FlushOutcome {
        while let Some(chunk) = self.pending.pop_front() {
            match sender.try_output(chunk) {
                Ok(()) => {}
                Err((PublishError::Full, chunk)) => {
                    self.pending.push_front(chunk);
                    return FlushOutcome::Full;
                }
                Err((PublishError::ExceedsCapacity, chunk)) => {
                    // Split oversized chunk into single-token publishes so even
                    // a capacity-1 queue delivers every token without dropping.
                    if chunk.len() > 1 {
                        for tok in chunk.into_iter().rev() {
                            self.pending.push_front(vec![tok]);
                        }
                        continue;
                    }
                    self.pending.push_front(chunk);
                    return FlushOutcome::Full;
                }
                Err((PublishError::ReceiverClosed, _)) => {
                    self.pending.clear();
                    return FlushOutcome::Closed;
                }
            }
        }
        FlushOutcome::Drained
    }

    /// Take the deferred completion ONLY when every pending token chunk has
    /// been published to `sender`.
    fn take_ready_finish(&mut self) -> Option<(FinishReason, RequestTimings)> {
        if self.pending.is_empty() {
            self.pending_finish.take()
        } else {
            None
        }
    }
}

struct ShardedRequest {
    id: RequestId,
    generation: Generation,
    input: perchcore_family_contracts::PreparedModelInput,
    encoded_vision: HashMap<String, Arc<Vec<u8>>>,
    seq: Option<MeshSequenceState>,
    /// Rank-0 drafter sequence state (dropped BEFORE `ShardedExecutionOwner::executor`).
    head_seq: Option<perchcore_state::SequenceState>,
    sender: PublicationSender,
    retirement: Option<perchcore_scheduler::publication::Retirement>,
    output: ShardedOutputBuffer,
    started_at: Instant,
    first_token_at: Option<Instant>,
    retain: bool,
    source: Option<u64>,
    branches: Vec<usize>,
    user_branch: Option<usize>,
    prompt_boundary_retained: bool,
}

struct ShardedPrefixPlan {
    seq: MeshSequenceState,
    retain: bool,
    source: Option<u64>,
    branches: Vec<usize>,
    user_branch: Option<usize>,
    prompt_boundary_retained: bool,
}

/// Returns `true` when an error from `ShardedMeshExecutor` indicates VRAM or
/// KV/bank state capacity pressure that can be relieved by evicting idle
/// entries from `prefix_cache` and/or invoking `reclaim_under_pressure()`.
fn is_sharded_state_pressure_error(err: &str) -> bool {
    perchcore_executor::mesh::sharded::streamed_reclaim_need_for_error(err).is_some()
        || err.contains("mesh KV provision:")
        || err.contains("mesh tail relocation provision:")
        || err.contains("recurrent banks have live claims")
        || err.contains("state capacity requires")
        || err.contains("slab")
        || err.contains("exhausted")
        || err.contains("allocate sharded")
}

/// Map an unrecovered sharded execution error to the typed scheduler
/// [`RequestError`] variant so VRAM / state capacity exhaustion surfaces as a
/// retryable 503 (`InsufficientMemory` / `Overloaded`) rather than a client
/// `400 invalid_request_error`.
fn classify_sharded_request_error(err: String) -> RequestError {
    if is_sharded_state_pressure_error(&err) {
        let required =
            perchcore_executor::mesh::sharded::extract_refused_allocation_bytes(&err).unwrap_or(0);
        RequestError::Capacity(ServiceCapacityError {
            resource: CapacityResource::Execution(ResourceKind::DeviceMemory),
            required,
            available: 0,
        })
    } else {
        RequestError::Input(err)
    }
}

/// Apply `retention` to `generation`, look up any reusable `MeshCheckpoint`
/// in `prefix_cache`, and either fork from the hit or create a fresh sequence.
///
/// On KV/bank state exhaustion during fresh sequence creation or cache-hit
/// `fork_at`, evicts idle `prefix_cache` entries (respecting `held`) and
/// retries before failing admission.
fn admit_sharded_prefix(
    prefix_cache: &mut PrefixCache<MeshCheckpoint>,
    generation: &mut Generation,
    retention: PrefixRetention,
    pass_tokens: usize,
    held: impl Fn(&PrefixCache<MeshCheckpoint>) -> BTreeSet<u64>,
    mut create_fresh: impl FnMut() -> Result<MeshSequenceState, String>,
) -> Result<ShardedPrefixPlan, String> {
    let (reuse, mut cache_points, user_branch) = match retention {
        PrefixRetention::Transient => (PrefixReuse::Transient, Vec::new(), None),
        PrefixRetention::Retain {
            cache_points,
            user_branch,
            partition,
        } => (
            PrefixReuse::Reusable {
                partition: partition.map(Arc::from),
            },
            cache_points,
            user_branch,
        ),
    };
    let retain = matches!(reuse, PrefixReuse::Reusable { .. });
    if let Some(point) = user_branch {
        if !cache_points.contains(&point) {
            cache_points.push(point);
        }
    }
    generation.set_prefix_reuse(reuse)?;
    let path = PrefixPath::of(generation);
    if cache_points
        .iter()
        .any(|&point| point >= generation.prompt().len() || !path.exact_boundary(point))
    {
        return Err("a cache point must be an exact boundary inside the prompt".into());
    }

    let mut create_fresh_with_eviction = |cache: &mut PrefixCache<MeshCheckpoint>| -> Result<MeshSequenceState, String> {
        loop {
            match create_fresh() {
                Ok(seq) => return Ok(seq),
                Err(err) => {
                    let held_set = held(cache);
                    if cache.evict_one(&held_set) {
                        continue;
                    }
                    return Err(err);
                }
            }
        }
    };

    let (seq, source, resumed_pos) = if retain {
        let first = prefix_cache.lookup(path, generation.resume_bound())?.map(|hit| {
            let hit_id = hit.id();
            let hit_pos = hit.position();
            let method_ckpt = hit.method().clone();
            let res = if hit_pos == hit.state().position() {
                Ok(hit.state().fork())
            } else {
                hit.state().fork_at(hit_pos)
            };
            (hit_id, hit_pos, method_ckpt, res)
        });
        match first {
            Some((hit_id, hit_pos, method_ckpt, Ok(seq))) => {
                if let Err(err) = generation.resume_at(Some((hit_pos, &method_ckpt))) {
                    drop(seq);
                    return Err(err);
                }
                (seq, Some(hit_id), hit_pos)
            }
            Some((mut active_id, _, _, Err(mut err))) => loop {
                if !is_sharded_state_pressure_error(&err) {
                    return Err(err);
                }
                let held_set = held(prefix_cache);
                if !prefix_cache.evict_one_excluding(&held_set, Some(active_id)) {
                    if prefix_cache.evict_one(&held_set) {
                        generation.resume_at(None)?;
                        break (create_fresh_with_eviction(prefix_cache)?, None, 0);
                    }
                    return Err(err);
                }
                let Some((id, pos, method_ckpt, res)) =
                    prefix_cache.peek(path, generation.resume_bound()).map(|(entry, pos)| {
                        let method_ckpt = entry.method().clone();
                        let res = if pos == entry.state().position() {
                            Ok(entry.state().fork())
                        } else {
                            entry.state().fork_at(pos)
                        };
                        (entry.id(), pos, method_ckpt, res)
                    })
                else {
                    generation.resume_at(None)?;
                    break (create_fresh_with_eviction(prefix_cache)?, None, 0);
                };
                match res {
                    Ok(seq) => {
                        if let Err(resume_err) = generation.resume_at(Some((pos, &method_ckpt))) {
                            drop(seq);
                            return Err(resume_err);
                        }
                        break (seq, Some(id), pos);
                    }
                    Err(next_err) => {
                        active_id = id;
                        err = next_err;
                    }
                }
            },
            None => {
                generation.resume_at(None)?;
                (create_fresh_with_eviction(prefix_cache)?, None, 0)
            }
        }
    } else {
        generation.resume_at(None)?;
        (create_fresh_with_eviction(prefix_cache)?, None, 0)
    };

    let prompt_boundary = generation.prompt().len().saturating_sub(1);
    if retain {
        let mut planned: BTreeSet<usize> = cache_points
            .into_iter()
            .filter(|&point| point > resumed_pos && point < prompt_boundary)
            .collect();
        let path = PrefixPath::of(generation);
        let endpoint_only =
            !seq.supports_unbounded_interior_fork() || path.method() != MethodChoice::Plain;
        if endpoint_only && prefix_cache.max_entries() > 0 {
            let stride = perchcore_scheduler::prefix_cache::periodic_checkpoint_stride(pass_tokens);
            perchcore_scheduler::prefix_cache::plan_periodic_checkpoints(
                &mut planned,
                path,
                resumed_pos,
                stride,
                |point| prefix_cache.holds(path, point),
            );
        }
        cache_points = planned.into_iter().collect();
    } else {
        cache_points.clear();
    }

    Ok(ShardedPrefixPlan {
        seq,
        retain,
        source,
        branches: cache_points,
        user_branch,
        prompt_boundary_retained: resumed_pos >= prompt_boundary,
    })
}

/// Compute the round token allowance for `generation`:
/// - During steady-state decode (`resident >= prompt_len`), grants
///   `max_decode_tokens.max(1)` (matching the single-device scheduler's
///   `Phase::Decode => limits().decode_tokens`) so speculative / fixed-budget
///   draft methods receive positive proposal limits after prefill.
/// - During prefill (`resident < prompt_len`), clamps prefill chunks to
///   `max_prefill_tokens.max(1)` and to the next planned branch point or
///   `prompt.len() - 1` (`CachePoint::PromptBoundary`) when `retain` is enabled.
fn clamped_sharded_round_allowance(
    generation: &Generation,
    retain: bool,
    branches: &[usize],
    prompt_boundary_retained: bool,
    min_prefix_hit: usize,
    max_prefill_tokens: usize,
    max_decode_tokens: usize,
) -> usize {
    let resident = generation.resident_position();
    let prompt_len = generation.prompt().len();
    if resident >= prompt_len {
        return max_decode_tokens.max(1);
    }
    let mut allowance = max_prefill_tokens.max(1);
    if retain {
        let next_branch = branches.iter().copied().find(|&b| b > resident);
        let prompt_boundary = prompt_len.checked_sub(1).filter(|&b| {
            !prompt_boundary_retained
                && b > resident
                && b >= min_prefix_hit
                && generation.layout().boundary(b)
        });
        if let Some(stop) = [next_branch, prompt_boundary].into_iter().flatten().min() {
            allowance = allowance.min(stop - resident);
        }
    }
    allowance.max(1)
}

/// Retain `seq.checkpoint()` in `prefix_cache` at `point` if eligible, and
/// release unspared entries beyond the workload state budget on insertion.
fn retain_sharded_checkpoint(
    prefix_cache: &mut PrefixCache<MeshCheckpoint>,
    generation: &Generation,
    seq: &MeshSequenceState,
    point: CachePoint,
    held: impl FnOnce(&PrefixCache<MeshCheckpoint>) -> BTreeSet<u64>,
    occupied_bytes: impl Fn() -> u64,
) -> Result<usize, String> {
    let position = seq.position();
    if position != generation.resident_position() {
        return Err("cached mesh prefix state differs from its generation position".into());
    }
    let path = PrefixPath::of(generation);
    if position < prefix_cache.thresholds().min_prefix_hit || !path.exact_boundary(position) {
        return Ok(0);
    }
    let outcome = prefix_cache.retain(
        path,
        position,
        point,
        seq.checkpoint(),
        MethodCheckpoint::Plain,
    )?;
    let evicted = if outcome.inserted() {
        let held_set = held(prefix_cache);
        prefix_cache.release_beyond_workload(&held_set, occupied_bytes)
    } else {
        0
    };
    Ok(evicted)
}

/// Release physical sequence state and signal request retirement to the
/// worker session (idempotent if already retired).
fn retire_request(
    seq: &mut Option<MeshSequenceState>,
    head_seq: &mut Option<perchcore_state::SequenceState>,
    retirement: &mut Option<perchcore_scheduler::publication::Retirement>,
) {
    drop(head_seq.take());
    drop(seq.take());
    if let Some(retirement) = retirement.take() {
        retirement.retire();
    }
}

/// Compute the exact `[i32; 3]` coordinates for `count` rows starting at
/// `start_pos` via `PreparedModelInput::coordinates_at`.
fn coordinates_for(
    input: &perchcore_family_contracts::PreparedModelInput,
    start_pos: usize,
    count: usize,
) -> Result<Vec<[i32; 3]>, String> {
    input
        .coordinates_at(start_pos, count)
        .map_err(|e| format!("prepared input coordinates: {e}"))
}

/// Order-preserving `u32` key for finite `f32` matching `shape_rows` bit for bit
/// (`-0.0` and `+0.0` share one key).
#[inline]
fn finite_ordered_key(value: f32) -> u32 {
    let bits = (value + 0.0_f32).to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

#[inline]
fn mass_from_weight(weight: f32) -> u64 {
    if weight >= 1.0 {
        1 << 32
    } else {
        (weight * 4_294_967_296.0) as u64
    }
}

#[inline]
fn mass_from_diff(diff: f32) -> u64 {
    if diff < -25.0 {
        return 0;
    }
    mass_from_weight(diff.exp())
}

#[inline]
fn top_p_target(top_p: f32, total: u64) -> u64 {
    if !(top_p > 0.0) || total == 0 {
        return 0;
    }
    let bits = top_p.to_bits();
    let biased = bits >> 23;
    let (m, shift) = if biased == 0 {
        (u128::from(bits & 0x7f_ffff), 149i32)
    } else {
        (u128::from((bits & 0x7f_ffff) | 0x80_0000), 150 - biased as i32)
    };
    let product = m * u128::from(total);
    if shift <= 0 {
        return (product << -shift) as u64;
    }
    if shift >= 128 {
        return 1;
    }
    let quotient = product >> shift;
    let remainder = product & ((1u128 << shift) - 1) != 0;
    (quotient + u128::from(remainder)) as u64
}

/// Philox4x32-10 Gumbel perturbation matching `sample_rows` bit for bit.
#[inline]
fn gumbel_score(value: f32, token: u32, draw: &[u32; 6]) -> f32 {
    let mut counter = [token, draw[3], draw[4], draw[5]];
    let mut key = [draw[1], draw[2]];
    for _ in 0..10 {
        let p0 = u64::from(3_528_531_795u32) * u64::from(counter[0]);
        let p1 = u64::from(3_449_720_151u32) * u64::from(counter[2]);
        counter = [
            (p1 >> 32) as u32 ^ counter[1] ^ key[0],
            p1 as u32,
            (p0 >> 32) as u32 ^ counter[3] ^ key[1],
            p0 as u32,
        ];
        key[0] = key[0].wrapping_add(2_654_435_769);
        key[1] = key[1].wrapping_add(3_144_134_277);
    }
    let uniform = ((counter[0] >> 9) as f32 + 0.5) * 0.000_000_119_209_289_550_781_25;
    value - (-uniform.ln()).ln()
}

/// Strict upper bound on `gumbel_score(v, token, draw) - v`:
/// max `uniform` is `(8_388_607.5) * 2^-23 = 1 - 2^-24`, for which
/// `-(-uniform.ln()).ln() = 16.635532 < 16.65`. Any token with
/// `v + MAX_GUMBEL_NOISE < best_score` is guaranteed to lose without
/// evaluating Philox4x32-10 or `ln`.
const MAX_GUMBEL_NOISE: f32 = 16.65;

/// Select one token from full `logits` using the exact same shaping
/// (`shape_rows`) and Philox4x32-10 Gumbel-max categorical/greedy selection
/// (`sample_rows`) as ordinary single-device `ExecutionOwner`.
pub(crate) fn select_token_from_spec(
    logits: &[f32],
    spec: &SelectSpec,
) -> Result<TokenId, String> {
    select_token_from_spec_owned(logits.to_vec(), spec)
}

/// Owned-buffer counterpart of [`select_token_from_spec`] avoiding an extra
/// full-vocab `Vec<f32>` clone on the sharded decode hot path.
pub(crate) fn select_token_from_spec_owned(
    mut values: Vec<f32>,
    spec: &SelectSpec,
) -> Result<TokenId, String> {
    if values.is_empty() {
        return Err("selection received empty logits".into());
    }
    let shaping = spec.shaping.validate().map_err(str::to_owned)?;
    let vocab = values.len();

    // 1. Apply history penalties to raw logits before temperature/cuts.
    if shaping.uses_history() {
        if let Some(history) = spec.history.as_deref() {
            let mut recent: Vec<usize> = history
                .iter()
                .filter_map(|&t| (t >= 0 && (t as usize) < vocab).then_some(t as usize))
                .collect();
            recent.sort_unstable();
            let mut i = 0;
            while i < recent.len() {
                let token = recent[i];
                let count = recent[i..].iter().take_while(|&&other| other == token).count();
                let v = &mut values[token];
                *v = if *v < 0.0 {
                    *v * shaping.repetition_penalty
                } else {
                    *v / shaping.repetition_penalty
                };
                *v = *v - shaping.presence_penalty - shaping.frequency_penalty * count as f32;
                i += count;
            }
        }
    }

    // 2. Apply temperature and optional mask, tracking maximum & non-finite status.
    let mask = spec.mask.as_deref();
    let tempered = shaping.temperature != 0.0;
    let inv_temp = if tempered { 1.0 / shaping.temperature } else { 1.0 };
    let mut maximum = f32::NEG_INFINITY;
    let mut max_token = u32::MAX;
    let mut nonfinite = false;
    for (token, slot) in values.iter_mut().enumerate() {
        let mut v = *slot;
        if tempered {
            // Preserve exact IEEE division semantics (`v / temperature`, not
            // multiply by reciprocal) for bit-exact parity with `shape_rows`.
            v = if inv_temp == 1.0 {
                v
            } else {
                v / shaping.temperature
            };
        }
        if !(v < f32::INFINITY) {
            nonfinite = true;
        } else if let Some(m) = mask {
            let word = token / 32;
            let bit = token % 32;
            if word >= m.len() || ((m[word] >> bit) & 1) == 0 {
                v = f32::NEG_INFINITY;
            }
        }
        *slot = v;
        if v > maximum || (max_token == u32::MAX && v.is_finite()) {
            maximum = v;
            max_token = token as u32;
        }
    }
    if nonfinite {
        return Err("selection logits contain NaN or +inf".into());
    }
    if maximum == f32::NEG_INFINITY {
        return Err("selection has no competing finite token".into());
    }

    let draw = [
        match spec.sampling {
            Sampling::Greedy => 0u32,
            Sampling::Categorical => 1u32,
        },
        spec.seed as u32,
        (spec.seed >> 32) as u32,
        spec.position as u32,
        ((spec.position as u64) >> 32) as u32,
        spec.domain,
    ];
    let noisy = matches!(spec.sampling, Sampling::Categorical);

    // 3. Apply top-k, min-p, and fixed-point top-p cuts matching `shape_rows`,
    //    and sample directly over surviving candidates (100% bit-exact).
    let has_top_k = shaping.top_k > 0;
    let has_min_p = shaping.min_p > 0.0;
    let has_top_p = shaping.top_p < 1.0;

    if tempered && (has_top_k || has_min_p || has_top_p) {
        let need = shaping.top_k as usize;
        let threshold = if has_top_k && need <= vocab {
            if need <= 1024 && need < vocab {
                let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<u32>> =
                    std::collections::BinaryHeap::with_capacity(need + 1);
                for &v in &values {
                    let key = finite_ordered_key(v);
                    if heap.len() < need {
                        heap.push(std::cmp::Reverse(key));
                    } else if key > heap.peek().expect("non-empty heap").0 {
                        heap.pop();
                        heap.push(std::cmp::Reverse(key));
                    }
                }
                heap.peek().expect("non-empty heap").0
            } else {
                let mut keys: Vec<u32> = values.iter().map(|&v| finite_ordered_key(v)).collect();
                let (_, kth, _) = keys.select_nth_unstable_by(need - 1, |a, b| b.cmp(a));
                *kth
            }
        } else {
            0
        };
        // Fast lower bound for `diff.exp() < shaping.min_p`: skip `exp()`
        // whenever `diff` is safely below `ln(min_p)`; check exact `exp()`
        // near the boundary for bit-exact parity.
        let min_p_ln_lo = if has_min_p {
            shaping.min_p.ln() - 1e-3
        } else {
            f32::NEG_INFINITY
        };

        if has_top_p {
            // Because `maximum` is finite and passes `top_k >= 1` and
            // `min_p <= 1.0`, `total >= (1 << 32)` and `1 <= target <= total`.
            // Every token with `mass_from_diff(diff) == 0` (including all
            // `diff < -25.0` and `-inf`) sits strictly after every positive-mass
            // token in descending key order where `before == total >= target`,
            // so it can never survive `top_p < 1.0`. Skipping zero-mass tokens
            // shrinks `order` from `V` (e.g. 248K) to typically ~50-500 entries.
            let mut order: Vec<u64> = Vec::with_capacity(256);
            let mut total = 0u64;
            for (token, &v) in values.iter().enumerate() {
                if !v.is_finite() {
                    continue;
                }
                let diff = v - maximum;
                if diff < -25.0 {
                    continue;
                }
                let key = finite_ordered_key(v);
                if key < threshold {
                    continue;
                }
                if has_min_p && (diff < min_p_ln_lo || diff.exp() < shaping.min_p) {
                    continue;
                }
                let mass = mass_from_diff(diff);
                if mass == 0 {
                    continue;
                }
                order.push((u64::from(!key) << 32) | token as u64);
                total += mass;
            }
            let target = top_p_target(shaping.top_p, total);
            order.sort_unstable();
            let mut before = 0u64;
            let mut best_score = f32::NEG_INFINITY;
            let mut best_token = u32::MAX;
            for entry in order {
                if before >= target {
                    break;
                }
                let tok = (entry & 0xffff_ffff) as u32;
                let v = values[tok as usize];
                before += mass_from_diff(v - maximum);
                let score = if noisy { gumbel_score(v, tok, &draw) } else { v };
                if best_token == u32::MAX
                    || score > best_score
                    || (score == best_score && tok < best_token)
                {
                    best_score = score;
                    best_token = tok;
                }
            }
            if best_token == u32::MAX {
                return Err("selection produced no finite token".into());
            }
            return Ok(TokenId(best_token));
        }

        // `!has_top_p && (has_top_k || has_min_p)`: `max_token` always survives
        // `top_k >= 1` and `min_p <= 1.0`. Seed with `max_token` to prune
        // `gumbel_score` via `MAX_GUMBEL_NOISE`.
        if !noisy {
            return Ok(TokenId(max_token));
        }
        let mut best_token = max_token;
        let mut best_score = gumbel_score(maximum, max_token, &draw);
        for (token, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let tok = token as u32;
            if tok == max_token || v + MAX_GUMBEL_NOISE < best_score {
                continue;
            }
            if has_top_k && finite_ordered_key(v) < threshold {
                continue;
            }
            if has_min_p {
                let diff = v - maximum;
                if diff < min_p_ln_lo || diff.exp() < shaping.min_p {
                    continue;
                }
            }
            let score = gumbel_score(v, tok, &draw);
            if score > best_score || (score == best_score && tok < best_token) {
                best_score = score;
                best_token = tok;
            }
        }
        return Ok(TokenId(best_token));
    }

    // 4. Unfiltered Greedy or Categorical selection.
    if !noisy {
        return Ok(TokenId(max_token));
    }
    let mut best_token = max_token;
    let mut best_score = gumbel_score(maximum, max_token, &draw);
    for (token, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let tok = token as u32;
        if tok == max_token || v + MAX_GUMBEL_NOISE < best_score {
            continue;
        }
        let score = gumbel_score(v, tok, &draw);
        if score > best_score || (score == best_score && tok < best_token) {
            best_score = score;
            best_token = tok;
        }
    }
    Ok(TokenId(best_token))
}

/// Execution surface driven by [`ShardedExecutionOwner`]. Implemented on
/// [`ShardedMeshExecutor`] and thin test wrappers simulating executor faults.
pub(crate) trait ShardedExecutorOps {
    fn is_quarantined(&self) -> bool;
    fn hidden(&self) -> u64;
    fn supports_vision(&self) -> bool;
    fn encode_vision(
        &mut self,
        prepared: &perchcore_family_contracts::PreparedVisionInput,
    ) -> Result<Vec<u8>, String>;
    fn supports_drafter(&self) -> bool;
    fn drafter_domain_id(&self) -> Option<ResourceDomainId>;
    fn mesh_state_occupied_bytes(&self) -> u64;
    fn reclaim_state_pools(&mut self) -> u64;
    fn reclaim_under_pressure(&mut self) -> u64;
    fn reclaim_rank0_under_pressure(&mut self) -> u64 {
        self.reclaim_under_pressure()
    }
    fn store_allocations(&self) -> Vec<perchcore_executor::StoreAllocation>;
    fn observe_memory(&self) -> Vec<perchcore_executor::platform::DomainReading>;
    fn group_places(&self) -> std::num::NonZeroUsize {
        std::num::NonZeroUsize::MIN
    }
    fn group_places_for(&self, _decode_waiting: bool) -> std::num::NonZeroUsize {
        self.group_places()
    }
    fn group_capacity(&self) -> std::num::NonZeroUsize {
        self.group_places()
    }
    fn poll_streamed_banks(
        &mut self,
        _make_wake: &dyn Fn() -> perchcore_executor::CompletionWake,
    ) -> perchcore_executor::MemoryStanding {
        perchcore_executor::MemoryStanding::Settled
    }
    fn apply_rank_measures(
        &self,
        _rank: usize,
        _measures: &perchcore_executor::LoadMeasures,
    ) -> Result<(), String> {
        Ok(())
    }
    fn notify_draft_window(&self, _estimated_seconds: f64) {}
    fn notify_draft_tokens(
        &self,
        _request: perchcore_executor::RequestId,
        _tokens: &[perchcore_executor::TokenId],
    ) {
    }
    fn create_sequence(&mut self) -> Result<MeshSequenceState, String>;
    fn create_head_sequence(&self) -> Result<perchcore_state::SequenceState, String>;
    fn step_drafter(
        &mut self,
        head_seq: perchcore_state::SequenceState,
        operation: &Operation,
    ) -> Result<
        (perchcore_state::SequenceState, perchcore_executor::Outcome),
        (Option<perchcore_state::SequenceState>, String),
    >;
    fn reconcile_head_sequence(
        &self,
        head_seq: perchcore_state::SequenceState,
        target_position: usize,
    ) -> Result<perchcore_state::SequenceState, String>;
    #[allow(clippy::too_many_arguments)]
    fn step_verify_with_conditioning(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        committed: usize,
        acceptable: usize,
        out_rows: usize,
        collect_full_logits: bool,
        capture_features: bool,
        launch_work: perchcore_executor::LaunchWork,
    ) -> Result<
        (
            perchcore_executor::mesh::sharded::MeshVerifyAdvance,
            perchcore_executor::MeshVerifyOutput,
        ),
        (MeshSequenceState, String),
    >;
    fn commit_verify(
        &mut self,
        advance: perchcore_executor::mesh::sharded::MeshVerifyAdvance,
        accepted: usize,
    ) -> Result<MeshSequenceState, String>;
    fn abort_verify(
        &mut self,
        advance: perchcore_executor::mesh::sharded::MeshVerifyAdvance,
    ) -> MeshSequenceState;
    fn step_tokens_with_work_recoverable(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        collect_full_logits: bool,
        launch_work: perchcore_executor::LaunchWork,
    ) -> Result<
        (MeshSequenceState, perchcore_executor::MeshStepOutput),
        (MeshSequenceState, String),
    >;
}

impl ShardedExecutorOps for ShardedMeshExecutor {
    fn is_quarantined(&self) -> bool {
        ShardedMeshExecutor::is_quarantined(self)
    }

    fn hidden(&self) -> u64 {
        ShardedMeshExecutor::hidden(self)
    }

    fn supports_vision(&self) -> bool {
        ShardedMeshExecutor::supports_vision(self)
    }

    fn encode_vision(
        &mut self,
        prepared: &perchcore_family_contracts::PreparedVisionInput,
    ) -> Result<Vec<u8>, String> {
        ShardedMeshExecutor::encode_vision(self, prepared)
    }

    fn supports_drafter(&self) -> bool {
        ShardedMeshExecutor::supports_drafter(self)
    }

    fn drafter_domain_id(&self) -> Option<ResourceDomainId> {
        ShardedMeshExecutor::drafter_domain_id(self)
    }

    fn mesh_state_occupied_bytes(&self) -> u64 {
        ShardedMeshExecutor::mesh_state_occupied_bytes(self)
    }
    fn reclaim_state_pools(&mut self) -> u64 {
        ShardedMeshExecutor::reclaim_state_pools(self)
    }
    fn reclaim_under_pressure(&mut self) -> u64 {
        ShardedMeshExecutor::reclaim_under_pressure(self)
    }
    fn reclaim_rank0_under_pressure(&mut self) -> u64 {
        ShardedMeshExecutor::reclaim_rank0_under_pressure(self)
    }

    fn store_allocations(&self) -> Vec<perchcore_executor::StoreAllocation> {
        ShardedMeshExecutor::store_allocations(self)
    }

    fn observe_memory(&self) -> Vec<perchcore_executor::platform::DomainReading> {
        ShardedMeshExecutor::observe_memory(self)
    }

    fn group_places(&self) -> std::num::NonZeroUsize {
        ShardedMeshExecutor::group_places(self)
    }

    fn group_places_for(&self, decode_waiting: bool) -> std::num::NonZeroUsize {
        ShardedMeshExecutor::group_places_for(self, decode_waiting)
    }

    fn group_capacity(&self) -> std::num::NonZeroUsize {
        ShardedMeshExecutor::group_capacity(self)
    }

    fn poll_streamed_banks(
        &mut self,
        make_wake: &dyn Fn() -> perchcore_executor::CompletionWake,
    ) -> perchcore_executor::MemoryStanding {
        ShardedMeshExecutor::poll_streamed_banks(self, make_wake)
    }

    fn apply_rank_measures(
        &self,
        rank: usize,
        measures: &perchcore_executor::LoadMeasures,
    ) -> Result<(), String> {
        ShardedMeshExecutor::apply_rank_measures(self, rank, measures)
    }

    fn notify_draft_window(&self, estimated_seconds: f64) {
        ShardedMeshExecutor::notify_draft_window(self, estimated_seconds)
    }

    fn notify_draft_tokens(
        &self,
        request: perchcore_executor::RequestId,
        tokens: &[perchcore_executor::TokenId],
    ) {
        ShardedMeshExecutor::notify_draft_tokens(self, request, tokens)
    }

    fn create_sequence(&mut self) -> Result<MeshSequenceState, String> {
        ShardedMeshExecutor::create_sequence(self)
    }

    fn create_head_sequence(&self) -> Result<perchcore_state::SequenceState, String> {
        ShardedMeshExecutor::create_head_sequence(self)
    }

    fn step_drafter(
        &mut self,
        head_seq: perchcore_state::SequenceState,
        operation: &Operation,
    ) -> Result<
        (perchcore_state::SequenceState, perchcore_executor::Outcome),
        (Option<perchcore_state::SequenceState>, String),
    > {
        ShardedMeshExecutor::step_drafter(self, head_seq, operation)
    }

    fn reconcile_head_sequence(
        &self,
        head_seq: perchcore_state::SequenceState,
        target_position: usize,
    ) -> Result<perchcore_state::SequenceState, String> {
        ShardedMeshExecutor::reconcile_head_sequence(self, head_seq, target_position)
    }

    fn step_verify_with_conditioning(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        committed: usize,
        acceptable: usize,
        out_rows: usize,
        collect_full_logits: bool,
        capture_features: bool,
        launch_work: perchcore_executor::LaunchWork,
    ) -> Result<
        (
            perchcore_executor::mesh::sharded::MeshVerifyAdvance,
            perchcore_executor::MeshVerifyOutput,
        ),
        (MeshSequenceState, String),
    > {
        ShardedMeshExecutor::step_verify_with_conditioning(
            self,
            seq,
            tokens,
            coords,
            conditioning,
            committed,
            acceptable,
            out_rows,
            collect_full_logits,
            capture_features,
            launch_work,
        )
    }

    fn commit_verify(
        &mut self,
        advance: perchcore_executor::mesh::sharded::MeshVerifyAdvance,
        accepted: usize,
    ) -> Result<MeshSequenceState, String> {
        ShardedMeshExecutor::commit_verify(self, advance, accepted)
    }

    fn abort_verify(
        &mut self,
        advance: perchcore_executor::mesh::sharded::MeshVerifyAdvance,
    ) -> MeshSequenceState {
        ShardedMeshExecutor::abort_verify(self, advance)
    }

    fn step_tokens_with_work_recoverable(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        collect_full_logits: bool,
        launch_work: perchcore_executor::LaunchWork,
    ) -> Result<
        (MeshSequenceState, perchcore_executor::MeshStepOutput),
        (MeshSequenceState, String),
    > {
        ShardedMeshExecutor::step_tokens_with_work_recoverable(
            self,
            seq,
            tokens,
            coords,
            conditioning,
            collect_full_logits,
            launch_work,
        )
    }
}

/// Thread-confined multi-GPU serving owner implementing [`Driven`] over a
/// [`ShardedMeshExecutor`] (`P >= 2`), supporting interleaved multi-sequence
/// prefill and decode through the ordinary worker protocol.
pub(crate) struct ShardedExecutionOwner<E: ShardedExecutorOps = ShardedMeshExecutor> {
    /// Active requests holding live `MeshSequenceState`s. Declared BEFORE
    /// `executor` so live states drop before `ManuallyDrop<MeshStateStore>`.
    active: VecDeque<Box<ShardedRequest>>,
    /// Retained `MeshCheckpoint` prefix cache. MUST be declared BEFORE
    /// `executor` so Rust drops all checkpoints before `ShardedMeshExecutor`
    /// drops its `ManuallyDrop<MeshStateStore>`.
    prefix_cache: PrefixCache<MeshCheckpoint>,
    executor: Option<Box<E>>,
    method: Arc<dyn Method>,
    service: ServiceLimits,
    wakes: Arc<dyn Wakes>,
    next_request_id: u64,
    measurement_room_claim: Option<u64>,
    stopped: Option<UnloadCause>,
    /// Wall-clock time of the last per-rank streamed bank memory poll.
    last_bank_poll: Option<Instant>,
    /// Whether a per-rank streamed bank poll is owed on the next `run()`
    /// (startup, timed `Event::Reread`, OS pressure, or waking from idle).
    bank_poll_owed: bool,
    /// Standing returned by the latest per-rank streamed bank poll.
    bank_standing: perchcore_executor::MemoryStanding,
    /// Per-rank pricing handles for `WorkerCommand::Reprice` on streamed ranks.
    pricings: Vec<Option<crate::execution::LoadPricing>>,
    /// EMA of rank-0 head/drafter round duration (seconds) so streamed banks
    /// across all ranks open idle `DraftWindow` carryover during drafting.
    mean_head_round_s: Option<f64>,
}

fn sharded_request_timings(req: &ShardedRequest) -> RequestTimings {
    let now = Instant::now();
    let prompt_ns = req
        .first_token_at
        .unwrap_or(now)
        .saturating_duration_since(req.started_at)
        .as_nanos() as u64;
    let predicted_ns = req
        .first_token_at
        .map(|t| now.saturating_duration_since(t).as_nanos() as u64)
        .unwrap_or(0);
    RequestTimings {
        prompt_ns,
        predicted_ns,
    }
}

impl<E: ShardedExecutorOps> ShardedExecutionOwner<E> {
    pub fn new(
        executor: Box<E>,
        method: Arc<dyn Method>,
        service: ServiceLimits,
        wakes: Arc<dyn Wakes>,
        target_kv_budget_bytes: u64,
        retention_entries: usize,
    ) -> Self {
        Self {
            active: VecDeque::new(),
            prefix_cache: PrefixCache::new(PrefixCacheCapacity {
                max_entries: retention_entries,
                workload_state_bytes: target_kv_budget_bytes,
            }),
            executor: Some(executor),
            method,
            service,
            wakes,
            next_request_id: 1,
            measurement_room_claim: None,
            stopped: None,
            last_bank_poll: None,
            bank_poll_owed: true,
            bank_standing: perchcore_executor::MemoryStanding::Settled,
            pricings: Vec::new(),
            mean_head_round_s: None,
        }
    }

    /// Attach per-rank [`crate::execution::LoadPricing`] handles so
    /// `WorkerCommand::Reprice` refreshes streamed expert banks when new
    /// hardware measurements are stored.
    pub(crate) fn with_pricings(
        mut self,
        pricings: Vec<Option<crate::execution::LoadPricing>>,
    ) -> Self {
        self.pricings = pricings;
        self
    }

    /// Convert the latest per-rank streamed-bank [`MemoryStanding`] into the
    /// worker's timed [`Reread`] schedule (matching single-GPU `Owner::observe_memory`).
    fn bank_reread(&self) -> Reread {
        const ACTIVE_COST: std::time::Duration = std::time::Duration::from_millis(50);
        const ACTIVE_CEILING: std::time::Duration = std::time::Duration::from_millis(250);
        const OPPORTUNITY_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);
        match self.bank_standing {
            perchcore_executor::MemoryStanding::Active => Reread::Stands {
                cost: ACTIVE_COST,
                changed: true,
                ceiling: Some(ACTIVE_CEILING),
            },
            perchcore_executor::MemoryStanding::Opportunity => Reread::Stands {
                cost: OPPORTUNITY_INTERVAL,
                changed: false,
                ceiling: Some(OPPORTUNITY_INTERVAL),
            },
            perchcore_executor::MemoryStanding::Settled => Reread::Settled,
        }
    }

    /// Poll live per-rank device & shared `HostRam` memory and follow each
    /// rank's derived shrink/growth target when owed or on the standing-matched
    /// polling interval (`Active`: 250 ms, `Opportunity`: 2 s, `Settled`: only
    /// on startup or explicit `Event::Reread` / `Event::MemoryPressure`).
    fn maybe_poll_streamed_banks(&mut self) {
        const ACTIVE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);
        const OPPORTUNITY_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);
        let due = self.bank_poll_owed
            || match self.bank_standing {
                perchcore_executor::MemoryStanding::Active => self
                    .last_bank_poll
                    .is_none_or(|at| at.elapsed() >= ACTIVE_INTERVAL),
                perchcore_executor::MemoryStanding::Opportunity => self
                    .last_bank_poll
                    .is_none_or(|at| at.elapsed() >= OPPORTUNITY_INTERVAL),
                perchcore_executor::MemoryStanding::Settled => self.last_bank_poll.is_none(),
            };
        if !due {
            return;
        }
        let wakes = Arc::clone(&self.wakes);
        if let Some(executor) = self.executor.as_mut() {
            self.bank_standing = executor.poll_streamed_banks(&|| wakes.completion());
        }
        self.last_bank_poll = Some(Instant::now());
        self.bank_poll_owed = false;
    }

    fn held_entries_with(
        prefix_cache: &PrefixCache<MeshCheckpoint>,
        active: &VecDeque<Box<ShardedRequest>>,
        current: Option<&ShardedRequest>,
    ) -> BTreeSet<u64> {
        active
            .iter()
            .map(Box::as_ref)
            .chain(current)
            .filter(|req| req.retain && req.seq.is_some())
            .flat_map(|req| {
                prefix_cache.held(
                    req.source,
                    PrefixPath::of(&req.generation),
                    req.generation.resident_position(),
                )
            })
            .collect()
    }

    fn retain_request_checkpoint(&mut self, req: &ShardedRequest, point: CachePoint) {
        if !req.retain {
            return;
        }
        let Some(seq) = req.seq.as_ref() else {
            return;
        };
        let Some(executor) = self.executor.as_mut() else {
            return;
        };
        // Drafter-enabled executors require matching `head_seq` checkpoints;
        // never retain `MethodCheckpoint::Plain` into `prefix_cache`.
        if executor.supports_drafter() {
            return;
        }
        let active = &self.active;
        let evicted = {
            let occupied = || executor.mesh_state_occupied_bytes();
            retain_sharded_checkpoint(
                &mut self.prefix_cache,
                &req.generation,
                seq,
                point,
                |cache| Self::held_entries_with(cache, active, Some(req)),
                occupied,
            )
            .unwrap_or(0)
        };
        if evicted > 0 {
            executor.reclaim_state_pools();
        }
    }

    fn flush_all_pending(&mut self) {
        let count = self.active.len();
        for _ in 0..count {
            let Some(mut req) = self.active.pop_front() else {
                break;
            };
            if !req.output.is_empty() {
                match req.output.flush(&mut req.sender) {
                    FlushOutcome::Closed => {
                        self.retain_request_checkpoint(&req, CachePoint::Terminal);
                        retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                        continue;
                    }
                    FlushOutcome::Full | FlushOutcome::Drained => {}
                }
            }
            if let Some((finish, timings)) = req.output.take_ready_finish() {
                req.sender.complete(
                    finish,
                    req.generation.detailed_usage(),
                    req.generation.method_identity().to_owned(),
                    timings,
                );
                retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                continue;
            }
            self.active.push_back(req);
        }
    }

    fn has_runnable_request(&self) -> bool {
        self.active
            .iter()
            .any(|r| r.output.is_empty() && !r.output.has_pending_finish())
    }

    fn is_executor_quarantined(&self) -> bool {
        self.executor.as_deref().is_some_and(E::is_quarantined)
    }

    /// Permanently stop the sharded owner after executor quarantine, settling
    /// the failed request and every other active request with `DeviceError::Lost`.
    fn quarantine_unload(
        &mut self,
        failed_req: Option<Box<ShardedRequest>>,
        reason: String,
    ) -> UnloadCause {
        let cause = UnloadCause::DeviceLost {
            reason: reason.clone(),
        };
        let req_err = RequestError::Device(perchcore_executor::DeviceError::Lost(reason));
        self.measurement_room_claim = None;
        if let Some(mut req) = failed_req {
            req.sender.fail(req_err.clone());
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
        }
        while let Some(mut req) = self.active.pop_front() {
            req.sender.fail(req_err.clone());
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
        }
        self.prefix_cache.evict_all();
        // Drop the sharded executor handle AFTER every active sequence state
        // and prefix cache checkpoint is gone so `ManuallyDrop<MeshStateStore>`
        // releases cleanly without live state references.
        drop(self.executor.take());
        self.stopped = Some(cause.clone());
        self.wakes.completion().complete();
        settle_durable_effects();
        cause
    }

    /// Fail `req` unless the executor is quarantined, in which case escalate to
    /// terminal worker unload so every outstanding request is settled and new
    /// admission stays closed.
    fn fail_active_request(
        &mut self,
        mut req: Box<ShardedRequest>,
        err: String,
    ) -> Result<Reread, UnloadCause> {
        if self.is_executor_quarantined() {
            return Err(self.quarantine_unload(Some(req), err));
        }
        req.sender.fail(classify_sharded_request_error(err));
        retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
        if self.active.is_empty() && self.prefix_cache.len() == 0 {
            if let Some(executor) = self.executor.as_mut() {
                executor.reclaim_state_pools();
            }
        }
        if self.has_runnable_request() {
            self.wakes.completion().complete();
            return Ok(Reread::Settled);
        }
        self.maybe_poll_streamed_banks();
        Ok(self.bank_reread())
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn execute_sharded_verify_step(
        executor: &mut E,
        prefix_cache: &mut PrefixCache<MeshCheckpoint>,
        active: &VecDeque<Box<ShardedRequest>>,
        req_id: RequestId,
        started: StartedRound,
        seq: MeshSequenceState,
        tokens_i32: &[i32],
        row_coords: &[[i32; 3]],
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        committed_rows: usize,
        acceptable_rows: usize,
        out_rows: usize,
        needs_selection: bool,
        needs_logits: bool,
        capture_features: bool,
        selects: &[SelectSpec],
        launch_work: perchcore_executor::LaunchWork,
        req_held_ids: &BTreeSet<u64>,
    ) -> Result<(MeshSequenceState, Generation, MethodEffects), (Generation, String)> {
        let verify_res = {
            let mut cur_seq = seq;
            let mut pressure_reclaims = 0usize;
            loop {
                match executor.step_verify_with_conditioning(
                    cur_seq,
                    tokens_i32,
                    Some(row_coords),
                    conditioning,
                    committed_rows,
                    acceptable_rows,
                    out_rows,
                    needs_logits,
                    capture_features,
                    launch_work,
                ) {
                    Ok(ok) => break Ok(ok),
                    Err((seq_back, err)) => {
                        if !executor.is_quarantined()
                            && is_sharded_state_pressure_error(&err)
                            && try_relieve_sharded_pressure(
                                executor,
                                prefix_cache,
                                active,
                                req_held_ids,
                                false,
                                &mut pressure_reclaims,
                            )
                        {
                            cur_seq = seq_back;
                            continue;
                        }
                        break Err((seq_back, err));
                    }
                }
            }
        };
        let (advance, verify_out) = match verify_res {
            Ok(ok) => ok,
            Err((seq_back, err)) => {
                drop(seq_back);
                return Err((started.abandon(), err));
            }
        };

        let samples_res: Result<Vec<TokenId>, String> = if needs_selection {
            selects
                .iter()
                .enumerate()
                .map(|(i, spec)| {
                    let row_idx = if out_rows == 1 { 0 } else { i };
                    if let Some(logits_rows) = verify_out.full_logits.as_deref() {
                        select_token_from_spec(&logits_rows[row_idx], spec)
                    } else {
                        Ok(TokenId(verify_out.argmax_tokens[row_idx]))
                    }
                })
                .collect()
        } else {
            Ok(Vec::new())
        };
        let samples = match samples_res {
            Ok(s) => s,
            Err(err) => {
                let seq_back = executor.abort_verify(advance);
                drop(seq_back);
                return Err((started.abandon(), err));
            }
        };

        let (feature_ref, boundary_ref) = match verify_out.features.as_ref() {
            Some(feats) => {
                let domain = executor.drafter_domain_id().unwrap_or_else(|| {
                    ResourceDomainId::new("sharded-rank-0").expect("valid domain id")
                });
                match sharded_feature_ref(domain, feats) {
                    Ok((r, boundary)) => (Some(r), Some(boundary)),
                    Err(err) => {
                        let seq_back = executor.abort_verify(advance);
                        drop(seq_back);
                        return Err((started.abandon(), err.to_string()));
                    }
                }
            }
            None => (None, None),
        };
        let mut reader = HostFeatureReader::new(verify_out.features.as_ref(), boundary_ref);
        let transition = match started.prepare_round_transition(
            req_id,
            &samples,
            Vec::new(),
            feature_ref,
            &mut reader,
        ) {
            Ok(t) => t,
            Err(err) => {
                let seq_back = executor.abort_verify(advance);
                drop(seq_back);
                return Err((started.abandon(), err));
            }
        };
        let accepted_rows = transition.decision().accepted_rows;
        let seq_after = match executor.commit_verify(advance, accepted_rows) {
            Ok(s) => s,
            Err(err) => return Err((started.abandon(), err)),
        };
        let (generation, effects) = started.commit(transition);
        Ok((seq_after, generation, effects))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn execute_sharded_plain_step(
        executor: &mut E,
        prefix_cache: &mut PrefixCache<MeshCheckpoint>,
        active: &VecDeque<Box<ShardedRequest>>,
        req_id: RequestId,
        started: StartedRound,
        seq: MeshSequenceState,
        tokens_i32: &[i32],
        row_coords: &[[i32; 3]],
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        needs_selection: bool,
        needs_logits: bool,
        select_spec: Option<&SelectSpec>,
        launch_work: perchcore_executor::LaunchWork,
        req_held_ids: &BTreeSet<u64>,
    ) -> Result<(MeshSequenceState, Generation, MethodEffects), (Generation, String)> {
        let step_res = {
            let mut cur_seq = seq;
            let mut pressure_reclaims = 0usize;
            loop {
                match executor.step_tokens_with_work_recoverable(
                    cur_seq,
                    tokens_i32,
                    Some(row_coords),
                    conditioning,
                    needs_logits,
                    launch_work,
                ) {
                    Ok(ok) => break Ok(ok),
                    Err((seq_back, err)) => {
                        if !executor.is_quarantined()
                            && is_sharded_state_pressure_error(&err)
                            && try_relieve_sharded_pressure(
                                executor,
                                prefix_cache,
                                active,
                                req_held_ids,
                                false,
                                &mut pressure_reclaims,
                            )
                        {
                            cur_seq = seq_back;
                            continue;
                        }
                        break Err((seq_back, err));
                    }
                }
            }
        };
        let (seq_after, step_out) = match step_res {
            Ok(ok) => ok,
            Err((seq_back, err)) => {
                drop(seq_back);
                return Err((started.abandon(), err));
            }
        };

        let samples = if needs_selection {
            let chosen = if let (Some(logits), Some(spec)) =
                (step_out.full_logits, select_spec)
            {
                match select_token_from_spec_owned(logits, spec) {
                    Ok(tok) => tok,
                    Err(err) => return Err((started.abandon(), err)),
                }
            } else {
                TokenId(step_out.argmax_token)
            };
            vec![chosen]
        } else {
            Vec::new()
        };

        let mut reader = HostFeatureReader::empty();
        let transition = match started.prepare_round_transition(
            req_id,
            &samples,
            Vec::new(),
            None,
            &mut reader,
        ) {
            Ok(t) => t,
            Err(err) => return Err((started.abandon(), err)),
        };
        let (generation, effects) = started.commit(transition);
        Ok((seq_after, generation, effects))
    }

    #[inline(never)]
    fn finish_sharded_round(
        &mut self,
        mut req: Box<ShardedRequest>,
        effects: MethodEffects,
    ) -> Result<Reread, UnloadCause> {
        let Some(executor) = self.executor.as_mut() else {
            req.sender.fail(RequestError::WorkerClosed);
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
            return Err(UnloadCause::Shutdown);
        };
        if !effects.operations.is_empty() {
            let req_held_ids: BTreeSet<u64> = if req.retain {
                self.prefix_cache
                    .held(
                        req.source,
                        PrefixPath::of(&req.generation),
                        req.generation.resident_position(),
                    )
                    .collect()
            } else {
                BTreeSet::new()
            };
            if let Some(est_s) = self.mean_head_round_s.filter(|&s| s > 0.0) {
                executor.notify_draft_window(est_s);
            }
            let head_started = Instant::now();
            let head_res = run_sharded_head_operations(
                &mut **executor,
                &mut self.prefix_cache,
                &self.active,
                &req_held_ids,
                req.id,
                &mut req.head_seq,
                &mut req.generation,
                effects.operations,
            );
            let elapsed_s = head_started.elapsed().as_secs_f64();
            if elapsed_s > 0.0 {
                self.mean_head_round_s = Some(match self.mean_head_round_s {
                    Some(prev) => 0.75 * prev + 0.25 * elapsed_s,
                    None => elapsed_s,
                });
            }
            if let Err(err) = head_res {
                return self.fail_active_request(req, err);
            }
        }
        if let Some(hs) = req.head_seq.take() {
            match executor.reconcile_head_sequence(hs, req.generation.resident_position()) {
                Ok(reconciled) => req.head_seq = Some(reconciled),
                Err(err) => {
                    return self.fail_active_request(req, err);
                }
            }
        }

        if req.retain && req.generation.finish_reason().is_none() {
            let resident = req.generation.resident_position();
            let hit_branch = req.branches.contains(&resident);
            req.branches.retain(|&b| b > resident);
            if hit_branch {
                let point = if req.user_branch == Some(resident) {
                    CachePoint::UserBranch
                } else {
                    CachePoint::Branch
                };
                self.retain_request_checkpoint(&req, point);
            }
            if !req.prompt_boundary_retained
                && req.generation.prompt().len().checked_sub(1) == Some(resident)
            {
                self.retain_request_checkpoint(&req, CachePoint::PromptBoundary);
                req.prompt_boundary_retained = true;
            }
        }

        if req.generation.output_len() > 0 {
            if req.first_token_at.is_none() {
                req.first_token_at = Some(Instant::now());
            }
            if let Ok(out_tokens) = req.generation.take(req.generation.output_len()) {
                req.output.push_output(out_tokens);
            }
        }

        let flush_status = req.output.flush(&mut req.sender);
        if flush_status == FlushOutcome::Closed {
            self.retain_request_checkpoint(&req, CachePoint::Terminal);
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
            if self.has_runnable_request() {
                self.wakes.completion().complete();
                return Ok(Reread::Settled);
            }
            self.maybe_poll_streamed_banks();
            return Ok(self.bank_reread());
        }

        if let Some(finish) = req.generation.finish_reason() {
            let timings = sharded_request_timings(&req);
            // Retain terminal prefix checkpoint BEFORE dropping `req.seq`.
            self.retain_request_checkpoint(&req, CachePoint::Terminal);
            drop(req.head_seq.take());
            drop(req.seq.take());
            req.output.set_finish(finish, timings);
            if let Some((ready_finish, ready_timings)) = req.output.take_ready_finish() {
                req.sender.complete(
                    ready_finish,
                    req.generation.detailed_usage(),
                    req.generation.method_identity().to_owned(),
                    ready_timings,
                );
                retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                if self.active.is_empty() && self.prefix_cache.len() == 0 {
                    if let Some(executor) = self.executor.as_mut() {
                        executor.reclaim_state_pools();
                    }
                }
            } else {
                // Output queue is still full: keep request active until every
                // buffered token is delivered, NEVER dropping tokens or
                // completing early.
                self.active.push_back(req);
            }
        } else {
            self.active.push_back(req);
        }

        if self.has_runnable_request() {
            self.wakes.completion().complete();
            return Ok(Reread::Settled);
        }
        self.maybe_poll_streamed_banks();
        Ok(self.bank_reread())
    }
}

impl<E: ShardedExecutorOps> Driven for ShardedExecutionOwner<E> {
    type Stopped = UnloadCause;

    fn command(&mut self, command: WorkerCommand, _now: u64) -> Result<WorkerReply, String> {
        match command {
            WorkerCommand::Admit(AdmitRequest {
                seed,
                input,
                retention,
                output_capacity,
            }) => {
                if let Some(cause) = &self.stopped {
                    return Ok(WorkerReply::AdmissionRefused(unloaded(cause)));
                }
                if self.is_executor_quarantined() {
                    let cause = self.quarantine_unload(
                        None,
                        "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                            .into(),
                    );
                    return Ok(WorkerReply::AdmissionRefused(unloaded(&cause)));
                }
                if (!input.tokens().is_empty()
                    && (input.tokens() != seed.prompt()
                        || input.layout() != seed.layout()
                        || input.prompt_coordinates() != *seed.coordinates()))
                    || (input.tokens().is_empty() && !seed.layout().spans().is_empty())
                {
                    return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                        RequestError::Input(
                            "prepared input does not match generation prompt, layout, or coordinates"
                                .into(),
                        ),
                    )));
                }
                let (supports_vision, supports_drafter) = {
                    let Some(executor) = self.executor.as_ref() else {
                        return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                            RequestError::WorkerClosed,
                        )));
                    };
                    (executor.supports_vision(), executor.supports_drafter())
                };
                let has_vision =
                    !input.vision().is_empty() || !input.layout().spans().is_empty();
                if has_vision && !supports_vision {
                    return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                        RequestError::Input(
                            "sharded multi-GPU worker has no vision encoder loaded for multimodal input"
                                .into(),
                        ),
                    )));
                }
                let mut generation = seed.into_generation(self.method.clone())?;
                // Skip prefix cache lookup/retention when a drafter is active:
                // `prefix_cache` currently stores `MethodCheckpoint::Plain` without
                // `head_seq` checkpoints, so resuming a drafter request from it would
                // fail method restoration or desync `head_seq` at position 0.
                let effective_retention = if supports_drafter {
                    PrefixRetention::Transient
                } else {
                    retention
                };
                let plan_res = {
                    let Some(executor) = self.executor.as_mut() else {
                        return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                            RequestError::WorkerClosed,
                        )));
                    };
                    let active = &self.active;
                    let pass_tokens = self
                        .service
                        .prefill_tokens()
                        .max(1)
                        .saturating_mul(executor.group_places().get());
                    admit_sharded_prefix(
                        &mut self.prefix_cache,
                        &mut generation,
                        effective_retention,
                        pass_tokens,
                        |cache| Self::held_entries_with(cache, active, None),
                        || executor.create_sequence(),
                    )
                };
                let plan = match plan_res {
                    Ok(plan) => plan,
                    Err(err) => {
                        if self.is_executor_quarantined() {
                            let cause = self.quarantine_unload(None, err);
                            return Ok(WorkerReply::AdmissionRefused(unloaded(&cause)));
                        }
                        return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                            RequestError::Input(err),
                        )));
                    }
                };
                let head_seq = if supports_drafter {
                    let head_res = self
                        .executor
                        .as_ref()
                        .expect("executor checked present")
                        .create_head_sequence();
                    match head_res {
                        Ok(hs) => Some(hs),
                        Err(err) => {
                            drop(plan.seq);
                            if self.is_executor_quarantined() {
                                let cause = self.quarantine_unload(None, err);
                                return Ok(WorkerReply::AdmissionRefused(unloaded(&cause)));
                            }
                            return Ok(WorkerReply::AdmissionRefused(AdmissionError::Refused(
                                RequestError::Input(err),
                            )));
                        }
                    }
                } else {
                    None
                };
                let request = RequestId(self.next_request_id);
                self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
                let wake_sink = Arc::clone(&self.wakes);
                let (sender, receiver) = PublicationQueue::bounded(
                    output_capacity.max(1),
                    move |wake| wake_sink.publication(request, wake),
                )
                .map_err(|e| e.to_string())?;
                let retirement = receiver.retirement();
                sender.began();
                if self.active.is_empty()
                    && self
                        .last_bank_poll
                        .is_none_or(|at| at.elapsed() >= std::time::Duration::from_millis(250))
                {
                    self.bank_poll_owed = true;
                }
                self.active.push_back(Box::new(ShardedRequest {
                    id: request,
                    generation,
                    input,
                    encoded_vision: HashMap::new(),
                    seq: Some(plan.seq),
                    head_seq,
                    sender,
                    retirement: Some(retirement),
                    output: ShardedOutputBuffer::default(),
                    started_at: Instant::now(),
                    first_token_at: None,
                    retain: plan.retain,
                    source: plan.source,
                    branches: plan.branches,
                    user_branch: plan.user_branch,
                    prompt_boundary_retained: plan.prompt_boundary_retained,
                }));
                self.wakes.completion().complete();
                Ok(WorkerReply::Admitted { request, receiver })
            }
            WorkerCommand::Stop { request } => {
                if let Some(pos) = self.active.iter().position(|r| r.id == request) {
                    if let Some(mut req) = self.active.remove(pos) {
                        let timings = sharded_request_timings(&req);
                        // Retain terminal checkpoint BEFORE dropping `seq`.
                        self.retain_request_checkpoint(&req, CachePoint::Terminal);
                        drop(req.head_seq.take());
                        drop(req.seq.take());
                        match req.output.flush(&mut req.sender) {
                            FlushOutcome::Closed => {
                                retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                            }
                            FlushOutcome::Full => {
                                let finish = req
                                    .generation
                                    .finish_reason()
                                    .unwrap_or(FinishReason::Cancelled);
                                req.output.set_finish(finish, timings);
                                self.active.push_back(req);
                            }
                            FlushOutcome::Drained => {
                                let (finish, ready_timings) = req
                                    .output
                                    .take_ready_finish()
                                    .unwrap_or_else(|| {
                                        (
                                            req.generation
                                                .finish_reason()
                                                .unwrap_or(FinishReason::Cancelled),
                                            timings,
                                        )
                                    });
                                req.sender.complete(
                                    finish,
                                    req.generation.detailed_usage(),
                                    req.generation.method_identity().to_owned(),
                                    ready_timings,
                                );
                                retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                            }
                        }
                    }
                }
                Ok(WorkerReply::Acknowledged)
            }
            WorkerCommand::Status { request } => {
                let snap = self.active.iter().find(|r| r.id == request).map(|r| {
                    let status = if !r.output.is_empty() || r.output.has_pending_finish() {
                        Status::OutputBlocked
                    } else if let Some(finish) = r.generation.finish_reason() {
                        Status::Terminal(finish)
                    } else {
                        Status::Runnable
                    };
                    RequestSnapshot {
                        status,
                        prompt_tokens: r.generation.prompt().len(),
                        cached_tokens: r.generation.detailed_usage().cached_tokens,
                        resident_position: r.generation.resident_position(),
                        output_tokens: r.generation.output_len(),
                    }
                });
                Ok(WorkerReply::Status(snap))
            }
            WorkerCommand::Observe => {
                if let Some(cause) = &self.stopped {
                    return Err(format!("execution stopped: {cause}"));
                }
                if self.is_executor_quarantined() {
                    let cause = self.quarantine_unload(
                        None,
                        "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                            .into(),
                    );
                    return Err(format!("execution stopped: {cause}"));
                }
                let Some(executor) = self.executor.as_ref() else {
                    return Err("execution stopped".into());
                };
                Ok(WorkerReply::Observed {
                    stores: executor.store_allocations(),
                    readings: executor.observe_memory(),
                    serving: ServingCensus {
                        group_places: executor.group_places(),
                        group_capacity: executor.group_capacity().max(self.service.conversations),
                        experts: None,
                    },
                })
            }
            WorkerCommand::ClaimMeasurementRoom { bytes } => {
                if self.is_executor_quarantined() && self.stopped.is_none() {
                    let _ = self.quarantine_unload(
                        None,
                        "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                            .into(),
                    );
                }
                if self.stopped.is_some() {
                    self.measurement_room_claim = None;
                    return Ok(WorkerReply::MeasurementRoom(RoomGrant::released()));
                }
                // Sharded multi-GPU serving holds committed VRAM across P ranks
                // with no elastic expert bank to shrink. Only a zero-byte claim
                // succeeds (tracked and released on ReleaseMeasurementRoom/Close);
                // any positive claim is explicitly refused rather than silently
                // granting or leaking room.
                if bytes == 0 {
                    self.measurement_room_claim = Some(0);
                    Ok(WorkerReply::MeasurementRoom(RoomGrant::answered(
                        RoomAnswer::Made,
                    )))
                } else {
                    self.measurement_room_claim = None;
                    Ok(WorkerReply::MeasurementRoom(RoomGrant::answered(
                        RoomAnswer::Refused(RoomRefusal::Short { bytes }),
                    )))
                }
            }
            WorkerCommand::AttachMeasurementProcess { .. } => Ok(WorkerReply::Acknowledged),
            WorkerCommand::Reprice => {
                if let Some(executor) = self.executor.as_ref() {
                    for (rank, pricing) in self.pricings.iter().enumerate() {
                        let Some(pricing) = pricing.as_ref() else {
                            continue;
                        };
                        match crate::execution::load_measures(pricing) {
                            Ok(measures) => {
                                if let Err(err) = executor.apply_rank_measures(rank, &measures) {
                                    tracing::warn!(
                                        rank,
                                        error = %err,
                                        "sharded rank bank reprice application failed"
                                    );
                                }
                            }
                            Err(err) => {
                                tracing::warn!(
                                    rank,
                                    error = %err,
                                    "sharded rank bank reprice load_measures failed"
                                );
                            }
                        }
                    }
                }
                Ok(WorkerReply::Acknowledged)
            }
        }
    }

    fn event(&mut self, event: Event, _now: u64) {
        match event {
            Event::Completion => {}
            Event::Reread => {
                self.bank_poll_owed = true;
            }
            Event::MemoryPressure => {
                self.bank_poll_owed = true;
                let held = Self::held_entries_with(&self.prefix_cache, &self.active, None);
                if held.is_empty() {
                    self.prefix_cache.evict_all();
                } else {
                    while self.prefix_cache.release_unspared(&held) {}
                    while self.prefix_cache.len() > held.len()
                        && self.prefix_cache.evict_one(&held)
                    {}
                }
                if let Some(executor) = self.executor.as_mut() {
                    executor.reclaim_under_pressure();
                }
            }
            Event::ReleaseMeasurementRoom => {
                self.measurement_room_claim = None;
            }
            Event::Publication(request, wake) => {
                let mut wake_needed = false;
                if let Some(pos) = self.active.iter().position(|r| r.id == request) {
                    match wake.kind() {
                        perchcore_scheduler::publication::PublicationWakeKind::Cancelled => {
                            if self.active[pos].sender.process_cancelled(wake) {
                                if let Some(mut removed) = self.active.remove(pos) {
                                    self.retain_request_checkpoint(&removed, CachePoint::Terminal);
                                    retire_request(&mut removed.seq, &mut removed.head_seq, &mut removed.retirement);
                                }
                            }
                        }
                        perchcore_scheduler::publication::PublicationWakeKind::OutputCredit => {
                            if self.active[pos].sender.process_output_credit(wake) {
                                // Consumer drained capacity and cleared the credit
                                // gate so future full->non-full drains will send fresh
                                // wakes: retry flushing buffered tokens and resume.
                                wake_needed = true;
                            }
                        }
                    }
                }
                if wake_needed {
                    self.wakes.completion().complete();
                }
            }
            Event::Cancel(request) => {
                if let Some(pos) = self.active.iter().position(|r| r.id == request) {
                    if let Some(mut req) = self.active.remove(pos) {
                        self.retain_request_checkpoint(&req, CachePoint::Terminal);
                        retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                    }
                }
            }
            Event::Close => {
                self.measurement_room_claim = None;
                while let Some(mut req) = self.active.pop_front() {
                    req.sender.fail(RequestError::WorkerClosed);
                    retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
                }
                self.prefix_cache.evict_all();
                if self.stopped.is_none() {
                    self.stopped = Some(UnloadCause::Shutdown);
                }
            }
        }
    }

    fn run(&mut self, _now: u64) -> Result<Reread, UnloadCause> {
        if let Some(cause) = &self.stopped {
            settle_durable_effects();
            return Err(cause.clone());
        }
        if self.is_executor_quarantined() {
            return Err(self.quarantine_unload(
                None,
                "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                    .into(),
            ));
        }
        // First retry publishing any buffered tokens and complete any finished
        // requests whose output buffer is now completely drained.
        self.flush_all_pending();
        // Poll per-rank streamed expert banks on startup, timed `Event::Reread`,
        // OS pressure, waking from idle, or every 250 ms between serving rounds.
        self.maybe_poll_streamed_banks();

        // Pick the next active request whose output queue has room (not blocked
        // on unpublished tokens or pending completion).
        let Some(runnable_pos) = self
            .active
            .iter()
            .position(|r| r.output.is_empty() && !r.output.has_pending_finish())
        else {
            return Ok(self.bank_reread());
        };
        let mut req = self.active.remove(runnable_pos).expect("runnable request");
        if !req.sender.receiver_open() {
            self.retain_request_checkpoint(&req, CachePoint::Terminal);
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
            if self.has_runnable_request() {
                self.wakes.completion().complete();
                return Ok(Reread::Settled);
            }
            self.maybe_poll_streamed_banks();
            return Ok(self.bank_reread());
        }
        let decode_waiting = self.active.iter().any(|r| {
            r.output.is_empty()
                && !r.output.has_pending_finish()
                && r.generation.resident_position() >= r.generation.prompt().len()
        });
        let prefill_places = self
            .executor
            .as_ref()
            .map(|ex| ex.group_places_for(decode_waiting).get())
            .unwrap_or(1);
        let allowance = clamped_sharded_round_allowance(
            &req.generation,
            req.retain,
            &req.branches,
            req.prompt_boundary_retained,
            self.prefix_cache.thresholds().min_prefix_hit,
            self.service.prefill_tokens().saturating_mul(prefill_places),
            self.service.decode_tokens,
        );
        let req_held_ids: BTreeSet<u64> = if req.retain {
            self.prefix_cache
                .held(
                    req.source,
                    PrefixPath::of(&req.generation),
                    req.generation.resident_position(),
                )
                .collect()
        } else {
            BTreeSet::new()
        };
        let Some(executor) = self.executor.as_mut() else {
            req.sender.fail(RequestError::WorkerClosed);
            retire_request(&mut req.seq, &mut req.head_seq, &mut req.retirement);
            return Err(UnloadCause::Shutdown);
        };
        let started = match req
            .generation
            .start_round(req.id, allowance, FrontGrant::Plain)
        {
            Ok(RoundStart::Target(started)) => started,
            Ok(RoundStart::Method(mut generation, operations)) => {
                if let Some(est_s) = self.mean_head_round_s.filter(|&s| s > 0.0) {
                    executor.notify_draft_window(est_s);
                }
                let head_started = Instant::now();
                let head_res = run_sharded_head_operations(
                    &mut **executor,
                    &mut self.prefix_cache,
                    &self.active,
                    &req_held_ids,
                    req.id,
                    &mut req.head_seq,
                    &mut generation,
                    operations,
                );
                let elapsed_s = head_started.elapsed().as_secs_f64();
                if elapsed_s > 0.0 {
                    self.mean_head_round_s = Some(match self.mean_head_round_s {
                        Some(prev) => 0.75 * prev + 0.25 * elapsed_s,
                        None => elapsed_s,
                    });
                }
                req.generation = generation;
                if let Err(err) = head_res {
                    return self.fail_active_request(req, err);
                }
                self.active.push_back(req);
                if self.has_runnable_request() {
                    self.wakes.completion().complete();
                    return Ok(Reread::Settled);
                }
                return Ok(self.bank_reread());
            }
            Err((generation, err)) => {
                req.generation = generation;
                return self.fail_active_request(req, err);
            }
        };

        let forward = started.round_forward();
        if forward.prime.is_some() {
            req.generation = started.abandon();
            return self.fail_active_request(
                req,
                "sharded execution requires deferred prefill priming; inline device priming is unsupported"
                    .into(),
            );
        }
        let tokens_i32: Vec<i32> = forward.tokens.iter().map(|t| t.0 as i32).collect();
        let committed_rows = forward.committed;
        let acceptable_rows = tokens_i32.len().saturating_sub(committed_rows);
        let capture_features = forward.demand.computes_features();
        let selects = forward.selects.clone();
        let needs_selection = !selects.is_empty();
        let needs_logits = selects.iter().any(|s| !s.is_raw_greedy());
        let out_rows = if selects.len() > 1 {
            tokens_i32.len()
        } else {
            1
        };
        let use_verify_path = acceptable_rows > 0 || capture_features || out_rows > 1;

        let seq = req.seq.take().expect("active request holds MeshSequenceState");
        let seq_pos = seq.position();
        let chunk_end = seq_pos + tokens_i32.len();
        let row_coords = match coordinates_for(&req.input, seq_pos, tokens_i32.len()) {
            Ok(coords) => coords,
            Err(err) => {
                drop(seq);
                req.generation = started.abandon();
                return self.fail_active_request(req, err);
            }
        };
        // Encode any vision image whose span overlaps `[seq_pos .. chunk_end)`
        // once on rank 0 and build host-staged `ConditioningOverlay` slices for
        // broadcast to all P ranks.
        let mut vision_err: Option<String> = None;
        for span in req.input.layout().spans() {
            if span.start < chunk_end
                && span.end > seq_pos
                && !req.encoded_vision.contains_key(&span.identity)
            {
                let Some(prepared) = req.input.vision().get(&span.identity) else {
                    vision_err = Some(format!(
                        "missing prepared vision input for span identity '{}'",
                        span.identity
                    ));
                    break;
                };
                let mut pressure_reclaims = 0usize;
                let encode_res = loop {
                    match executor.encode_vision(prepared) {
                        Ok(bytes) => break Ok(bytes),
                        Err(err) => {
                            if !executor.is_quarantined()
                                && is_sharded_state_pressure_error(&err)
                                && try_relieve_sharded_pressure(
                                    &mut **executor,
                                    &mut self.prefix_cache,
                                    &self.active,
                                    &req_held_ids,
                                    true,
                                    &mut pressure_reclaims,
                                )
                            {
                                continue;
                            }
                            break Err(err);
                        }
                    }
                };
                match encode_res {
                    Ok(bytes) => {
                        req.encoded_vision
                            .insert(span.identity.clone(), Arc::new(bytes));
                    }
                    Err(err) => {
                        vision_err = Some(err);
                        break;
                    }
                }
            }
        }
        let mut overlays: Vec<ConditioningOverlay<'_>> = Vec::new();
        if vision_err.is_none() {
            let row_bytes = (executor.hidden() as usize) * 4;
            for span in req.input.layout().spans() {
                if span.start < chunk_end && span.end > seq_pos {
                    let ov_start = span.start.max(seq_pos);
                    let ov_end = span.end.min(chunk_end);
                    let span_offset = ov_start - span.start;
                    let span_rows = ov_end - ov_start;
                    let full_bytes = req
                        .encoded_vision
                        .get(&span.identity)
                        .expect("overlapping vision span encoded above");
                    let byte_start = span_offset * row_bytes;
                    let byte_end = (span_offset + span_rows) * row_bytes;
                    if byte_end > full_bytes.len() {
                        vision_err = Some(format!(
                            "encoded vision features for '{}' ({} bytes) shorter than span slice [{byte_start}..{byte_end})",
                            span.identity,
                            full_bytes.len()
                        ));
                        break;
                    }
                    overlays.push(ConditioningOverlay {
                        row_start: ov_start - seq_pos,
                        row_end: ov_end - seq_pos,
                        f32_bytes: &full_bytes[byte_start..byte_end],
                    });
                }
            }
        }
        if let Some(err) = vision_err {
            drop(seq);
            req.generation = started.abandon();
            return self.fail_active_request(req, err);
        }
        let conditioning = (!overlays.is_empty()).then_some(overlays.as_slice());
        let launch_work = perchcore_executor::LaunchWork::of([forward.kind]);
        let req_id = req.id;
        let step_result = if use_verify_path {
            Self::execute_sharded_verify_step(
                &mut **executor,
                &mut self.prefix_cache,
                &self.active,
                req_id,
                started,
                seq,
                &tokens_i32,
                &row_coords,
                conditioning,
                committed_rows,
                acceptable_rows,
                out_rows,
                needs_selection,
                needs_logits,
                capture_features,
                &selects,
                launch_work,
                &req_held_ids,
            )
        } else {
            Self::execute_sharded_plain_step(
                &mut **executor,
                &mut self.prefix_cache,
                &self.active,
                req_id,
                started,
                seq,
                &tokens_i32,
                &row_coords,
                conditioning,
                needs_selection,
                needs_logits,
                selects.first(),
                launch_work,
                &req_held_ids,
            )
        };
        drop(overlays);
        let (seq_after, generation, effects) = match step_result {
            Ok(ok) => ok,
            Err((generation, err)) => {
                req.generation = generation;
                return self.fail_active_request(req, err);
            }
        };
        if seq_after.position() >= req.input.tokens().len() {
            req.encoded_vision.clear();
        }
        req.seq = Some(seq_after);
        req.generation = generation;
        self.finish_sharded_round(req, effects)
    }
}
