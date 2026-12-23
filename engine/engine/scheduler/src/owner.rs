//! Serialized ownership of logical generation and one executor resource domain.
//!
//! The owner is the one schedule. Admission is logical: it records a request
//! and replies. Residency, rounds, reclamation and eviction all happen in
//! [`Owner::run`], between flights, where the owner holds the
//! [`StateBindings`] that every binding change requires. The pipeline waits
//! only on its own flight; a request that cannot proceed waits alone, in
//! exactly one [`State`].
use super::{
    domain::{
        DomainFlight, ExecutorDomain, FlightOutcomes, OperationGroup, ResumeState, finish, group,
        requirements, submit_group,
    },
    policy::{
        AvailabilityEpoch, Operation as ScheduledOperation, Phase, Scheduler, Selection,
        ServiceLimits,
    },
    prefix_cache::{
        CachePoint, MIN_BRANCH_GAIN, MIN_PREFIX_HIT, PrefixCache, PrefixCacheCapacity, PrefixPath,
        PrefixRetention,
    },
    protocol::{RequestSnapshot, RoomGrant, RoomRefusal, WorkerReply},
    publication::{
        CapacityResource, ModelUnloadCause, PublicationPermit, PublicationQueue,
        PublicationReceiver, PublicationSender, PublicationWake, PublicationWakeKind, PublishError,
        RequestError, RequestTimings, Retirement, ServiceCapacityError,
    },
    round_driver::{RoundError, lower_round, reconcile_forward},
    serving::ServingCensus,
    worker::{Reread, Wakes},
};
use perchcore_executor::{
    BankResize, BankResized, BankStep, BankTier, DomainError, Followed, HeadPhase, LoadMeasures,
    InvariantError, MemoryReading, StateBytes, StoreAllocation, NativeFamily, SizingTerm,
    SizingTerms, Operation, Outcome, PendingOperationOutcome, PhysicalDecision,
    ProgramFamily, RequestId, ResourceKind, ResourcePlan, StateBindings, SubmitError,
    BuiltForm, FrontGrant, FrontPass, GuessKind, SubmitFailure, WorkKind, Yielded,
};
use perchcore_executor::memory::ledger::{CacheKind, Relief};
use perchcore_family_contracts::PreparedModelInput;
use perchcore_generation::{
    FinishReason, Generation, InputLayout, MethodCheckpoint, MethodChoice, OutputToken,
    PrefixReuse, RoundStart, StartedRound, TimedLaunch,
};

/// Idle cache kinds protected from relief while opening a request in
/// `Service::make_resident`.
fn make_resident_excluded(uses_drafter: bool, needs_vision: bool) -> &'static [CacheKind] {
    match (uses_drafter, needs_vision) {
        (true, true) => &[CacheKind::Drafter, CacheKind::Vision],
        (true, false) => &[CacheKind::Drafter],
        (false, true) => &[CacheKind::Vision],
        (false, false) => &[],
    }
}

/// Cache kinds that must not be evicted while relieving a prompt group's own
/// `provision()` / `submit_group()` capacity shortfall:
/// - a mandatory 1-place `IdleClass` (`CacheKind::GraphSlots`) would only be
///   reallocated identically on retry and livelock;
/// - when binding/restoring an unbound optional drafter head fails ledger
///   admission, `Ledger::admit_or_reclaim` already accounted for all
///   `Reclaim::Backed` `CacheKind::Bank` bytes, so excluding `CacheKind::Bank`
///   avoids thrashing hot expert slots when `free + Bank < drafter_bytes`
///   while still letting `Prefix` / `Spare` / `Vision` relief run and retry
///   `admit_or_reclaim` (which synchronously reclaims `Bank` once total room
///   suffices).
fn group_provision_excluded<F: ProgramFamily>(
    domain: &ExecutorDomain<F>,
    operations: &[Operation],
) -> &'static [CacheKind] {
    let protect_graph = domain.idle_class_required_by(operations);
    let skip_bank = !domain.head_is_bound() && perchcore_executor::operations_require_head(operations);
    match (protect_graph, skip_bank) {
        (true, true) => &[CacheKind::GraphSlots, CacheKind::Bank],
        (true, false) => &[CacheKind::GraphSlots],
        (false, true) => &[CacheKind::Bank],
        (false, false) => &[],
    }
}
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    num::NonZeroU64,
    sync::Arc,
    time::{Duration, Instant},
};

/// Where a newly admitted request stops its prefill to retain branch
/// points, and the shared prefix it waits for a live peer to retain.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct BranchPlan {
    branches: BTreeSet<usize>,
    awaited: Option<(RequestId, usize)>,
}

/// Whether retaining a state at `point` is worth a split prefill chunk and a
/// retained state: a hit, inside the prompt, and at least
/// [`MIN_BRANCH_GAIN`] rows beyond `from`, where the request resumes.
fn worthwhile(point: usize, from: usize, prompt: usize) -> bool {
    point >= MIN_PREFIX_HIT && point >= from + MIN_BRANCH_GAIN && point < prompt
}

/// Plan a branch point at `point` when it is worthwhile over both `from`
/// and the deepest branch point already planned below it.
fn plan_branch(branches: &mut BTreeSet<usize>, point: usize, from: usize, prompt: usize) {
    let below = branches.range(..point).next_back().copied().unwrap_or(0);
    if !branches.contains(&point) && worthwhile(point, from.max(below), prompt) {
        branches.insert(point);
    }
}

/// Plan a declared cache point at `point` when it is a hit inside the prompt
/// beyond `from`, where the request resumes. Unlike a discovered divergence,
/// a declared point is not held to [`MIN_BRANCH_GAIN`]: the host declares it
/// where later requests are expected to diverge, and each turn of a
/// conversation resumes at the point its previous turn declared. A turn
/// shorter than the gain would otherwise retain nothing beyond where it
/// resumed, so every following turn would resume there too and recompute
/// all the turns since.
fn plan_declared(branches: &mut BTreeSet<usize>, point: usize, from: usize, prompt: usize) {
    if point >= MIN_PREFIX_HIT && point > from && point < prompt {
        branches.insert(point);
    }
}

/// Where a peer's prefill stops within the prefix it shares with a new
/// request, up to `shared` rows: its deepest planned point there. That is
/// `shared` itself, or a point fewer than [`MIN_BRANCH_GAIN`] rows below it
/// (such as a declared cache point) that kept `shared` from being planned.
fn peer_stop(branches: &BTreeSet<usize>, shared: usize) -> Option<usize> {
    branches.range(..=shared).next_back().copied()
}

/// The prefix a new request waits for: `in_flight`, the deepest stop a peer
/// is still prefilling toward, when it is worth resuming from over the
/// deepest cached entry (`resumed`) and within [`MIN_BRANCH_GAIN`] rows of
/// the deepest prefix the request shares with a cached path or a peer
/// (`deepest`); otherwise the request plans its own branch. Only an entry is
/// a resume point: a cached path sharing the prefix without an entry ending
/// in it saves the request nothing, so it never stands in for the peer.
fn awaited_prefix(in_flight: usize, deepest: usize, resumed: usize, prompt: usize) -> Option<usize> {
    (worthwhile(in_flight, resumed, prompt) && in_flight + MIN_BRANCH_GAIN > deepest)
        .then_some(in_flight)
}

/// Whether a request outside a round may take the device before a member's
/// queued successor chunk, which would then be discarded: it is unfinished
/// (or still owes its reconciliation) and is not waiting on a prefix that a
/// member computes.
fn competes(request: &Request, status: Status) -> bool {
    !matches!(status, Status::Terminal(_))
        && !matches!(request.state, State::Between(_, Stage::AwaitingPrefix { .. }))
}

/// Where a request's prompt is retained: one row before the prompt end, the
/// deepest point a request with the same prompt can resume from (it must
/// compute the row it samples from). None when that is not an exact input
/// boundary, too short to be a hit, or already retained.
fn prompt_boundary(record: &Record, generation: &Generation) -> Option<usize> {
    let prefix = record.prefix.as_ref()?;
    let boundary = generation.prompt().len().checked_sub(1)?;
    (!prefix.prefill_retained
        && boundary >= MIN_PREFIX_HIT
        && generation.layout().boundary(boundary))
    .then_some(boundary)
}

/// Whether a stopped request's work is retained at `position`, the rows its
/// state reached. A stop lands anywhere in a round, so it is retained only
/// where a request can resume from it: deep enough to be a hit, at an exact
/// input boundary of `layout` (never inside an indivisible media span), and
/// beside a method checkpoint that accounts for the same rows.
fn resumes_from_stop(layout: &InputLayout, position: usize, method: &MethodCheckpoint) -> bool {
    position >= MIN_PREFIX_HIT && layout.boundary(position) && method.accounts_for(position)
}

/// The first position after `position` where the request's prefill stops
/// for the prefix cache: a planned branch point or its prompt boundary.
fn next_stop(record: &Record, generation: &Generation, position: usize) -> Option<usize> {
    let prefix = record.prefix.as_ref()?;
    let branch = prefix.branches.range(position + 1..).next().copied();
    [branch, prompt_boundary(record, generation)]
        .into_iter()
        .flatten()
        .filter(|&stop| stop > position)
        .min()
}

/// The prompt chunks, at most `chunks` of at most `chunk_rows` rows, a lone
/// prefill group's request submits next, when they are known now, so the
/// domain queues them behind this group (a chain, or a pipelined successor;
/// `ExecutorDomain::plan_prompt`). Planning stops at a planned branch or
/// retention point: the chunk ending there is followed by that retention,
/// not planned past.
fn planned_prefill(
    round: &Round,
    operations: &[Operation],
    chunk_rows: usize,
    chunks: usize,
) -> Result<Vec<Operation>, RequestError> {
    let [Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens,
        position,
        ..
    }] = operations
    else {
        return Ok(Vec::new());
    };
    let Some(Member {
        record,
        state: Membership::Started(started),
    }) = round.members.get(request)
    else {
        return Ok(Vec::new());
    };
    let end = position + tokens.len();
    let stop = next_stop(record, started.generation(), *position);
    if stop.is_some_and(|stop| stop <= end) {
        return Ok(Vec::new());
    }
    started
        .planned_prefill(*request, chunk_rows, stop, chunks)
        .map_err(invariant("planned prefill"))
}

/// Whether `operations` are one primed prompt chunk that closes its request's
/// prompt, so its target result publishes before its drafter entry finishes.
/// The prompt's end says so, never the entry's shape: a drafter that enters
/// each row with its successor enters every row of a chunk but a prompt's
/// first.
fn closes_prompt(round: &Round, operations: &[Operation]) -> bool {
    let [Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens,
        position,
        prime: Some(_),
        ..
    }] = operations
    else {
        return false;
    };
    let member = round
        .members
        .get(request)
        .unwrap_or_else(|| panic!("a primed prefill of request {request:?} is not a member of its round"));
    position + tokens.len() == member.state.generation().prompt().len()
}

/// The selection bound `operations` spend: every selected target row, and one
/// per drafting request.
fn selection_charge(operations: &[Operation]) -> usize {
    operations
        .iter()
        .map(|operation| match operation {
            Operation::Forward { .. } => operation.selected_rows(),
            Operation::Head { proposals, .. } => usize::from(!proposals.is_empty()),
            Operation::Encode { .. } => 0,
        })
        .sum()
}

/// Whether `candidate`'s next round is a pass in the form its launch grants
/// (`Generation::chains`): a front pass, entering the MTP head behind it,
/// or a verify pass, entering nothing. A launch's forwards chain all or
/// none (`ExecutorDomain::shares_launch`), and its passes are of the one
/// form its regime prices ([`FrontRows`]), within a chained launch's rows
/// (`ExecutorDomain::chained_rows`), so a decode launch takes the selected
/// requests alike in this with the first.
fn chained(state: &State) -> bool {
    matches!(state, State::Between(generation, Stage::Ready) if generation.chains())
}

/// A decode launch's guessed rows (front-row decode): front rows, or a
/// verify pass's acceptable rows on the chain. A launch may have them only
/// where every request it selected decodes in front passes ([`chained`]),
/// so no request's rows, a drafting request's verify rows among them, are
/// ever held for a guessed row. Such a launch reserves every request
/// before it is priced ([`ReservedRound::reserve`]), so a request turned
/// back, its publication full or closed, is neither counted nor granted:
/// the launch is priced for the requests it builds, by
/// `ExecutorDomain::front_pass`, which owns each pass's form and depth.
/// Every request's round is held to its exact row and its guessed rows, so
/// the launch never holds more rows than its grant counted.
enum FrontRows {
    /// A pass the host builds, every request's in the one `form` its regime
    /// prices: of the requests whose round would run guessed rows
    /// (`Generation::front_guess`; one that would fall back to one row runs
    /// none, and is not counted), which run them and up to how deep, held
    /// to the launch's decode row budget past a row a request
    /// ([`Self::of`]); every other request runs its exact row alone in that
    /// form, so a verify launch's forwards chain none, whether or not any
    /// request is granted a guessed row.
    /// Only a request holding a guess, or drafting its chain first, runs
    /// guessed rows: first those whose first guess is chained, whose chain
    /// of standing guesses a grant continues, then those of the head's
    /// guess alone, each in request order, so a request keeps its guessed
    /// rows from launch to launch while the cap allows, whatever order the
    /// requests are selected in.
    Built {
        form: BuiltForm,
        granted: BTreeMap<RequestId, usize>,
    },
    /// The claim of the pass queued behind the last, whose requests the
    /// launch holds, each at its queued depth: its rows are that pass's,
    /// held to its request's context and a chained launch's rows as it was
    /// queued (`ExecutorDomain::chained_rows`, this launch's budget), its
    /// chain's guesses then idle rows past them, so nothing here reshapes
    /// it.
    Claim(BTreeMap<RequestId, usize>),
}

impl FrontRows {
    /// The guessed rows of a decode launch of the requests it reserved,
    /// each with the kind of the first guess its round would run at the
    /// deepest grant (`passes`), within `rows`, its decode row budget,
    /// `fronts` granting each request's pass given the launch's requests
    /// and those that could front, in the order they take them
    /// (`ExecutorDomain::front_pass`): the claim of the queued pass, or a
    /// pass the host builds, of one form. Of the latter, guessed rows take
    /// rows of the budget beyond their request's one, so a grant is no
    /// deeper than the budget holds past a row a request, and grants stop,
    /// in that order, at the first the rows left do not hold. A launch
    /// reserves no more requests than its rows (`Service::select`), a row
    /// each.
    fn of<E>(
        passes: impl ExactSizeIterator<Item = (RequestId, Option<GuessKind>)>,
        rows: usize,
        fronts: impl FnOnce(&[RequestId], &[RequestId]) -> Result<FrontPass, E>,
    ) -> Result<Self, E> {
        let passes = passes.collect::<Vec<_>>();
        let requests = passes.iter().map(|&(id, _)| id).collect::<Vec<_>>();
        let mut fronted = passes
            .iter()
            .filter_map(|&(id, kind)| Some((kind? != GuessKind::Chained, id)))
            .collect::<Vec<_>>();
        // Chains of standing guesses continued first, then in request
        // order.
        fronted.sort_unstable();
        let fronted = fronted.into_iter().map(|(_, id)| id).collect::<Vec<_>>();
        let (form, depths) = match fronts(&requests, &fronted)? {
            FrontPass::Claim(claim) => return Ok(Self::Claim(claim)),
            FrontPass::Built { form, depths } => (form, depths),
        };
        // The budget past a row a request holds the grants.
        let mut left = rows
            .checked_sub(requests.len())
            .unwrap_or_else(|| panic!("invariant violated: a launch of {rows} rows reserved {} requests", requests.len()));
        let room = left;
        let mut granted = BTreeMap::new();
        for id in fronted {
            let Some(depth) = depths.get(&id).map(|&depth| depth.min(room)).filter(|&depth| depth > 0) else {
                continue;
            };
            if depth > left {
                break;
            }
            left -= depth;
            granted.insert(id, depth);
        }
        Ok(Self::Built { form, granted })
    }

    /// Request `id`'s grant of guessed rows, and the rows its round takes:
    /// its exact row and the guessed rows granted, of a pass the host
    /// builds in the launch's form (up to none, of none), or exactly its
    /// queued depth of the claim. Together they take no more than the rows
    /// the grants were held to ([`Self::of`]), so the depth priced is the
    /// depth built.
    fn grant(&self, id: RequestId) -> (FrontGrant, usize) {
        match self {
            Self::Built { form, granted } => {
                let depth = granted.get(&id).copied().unwrap_or(0);
                (form.grant(depth), 1 + depth)
            }
            Self::Claim(claim) => {
                let depth = *claim
                    .get(&id)
                    .unwrap_or_else(|| panic!("invariant violated: {id:?} builds a claim of the queued pass it is not in"));
                let grant = if claim.values().all(|&d| d == 0) {
                    FrontGrant::Plain
                } else {
                    FrontGrant::Exactly(depth)
                };
                (grant, 1 + depth)
            }
        }
    }
}

/// Whether `generation` is resident, unfinished, and not yet past `position`.
fn prefilling_toward(generation: &Generation, position: usize) -> bool {
    generation.is_resident()
        && generation.finish_reason().is_none()
        && generation.resident_position() < position
}

/// Whether a request outside the pipeline will compute its prompt up to
/// `position`: it prefills toward it now, or it is admitted and unfinished
/// but not yet resident, and its first round prefills from where the cache
/// resumes it (`resumes`), below `position`. A request admitted while an
/// earlier one has not yet started otherwise prefills the shared prefix
/// beside it; one the cache resumes beyond `position` never computes it. A
/// request awaiting a prefix computes nothing until a peer caches it, so
/// waiters never wait on each other.
fn computes_toward(state: &State, position: usize, resumes: impl FnOnce(&Generation) -> usize) -> bool {
    match state {
        State::Between(generation, Stage::NonResident(_)) => {
            generation.finish_reason().is_none() && resumes(generation) < position
        }
        State::Between(_, Stage::AwaitingPrefix { .. }) => false,
        _ => prefilling_toward(state.generation(), position),
    }
}

/// Whether a finished request still owes the prefix cache its reconciliation
/// round: numerical state trails its accepted path.
fn owes_reconciliation(record: &Record, generation: &Generation) -> bool {
    record
        .prefix
        .as_ref()
        .is_some_and(|prefix| prefix.terminal_retention == TerminalRetention::Pending)
        && matches!(
            generation.finish_reason(),
            Some(FinishReason::Stop | FinishReason::Length | FinishReason::Context)
        )
        && generation.pending_reconciliation().is_some()
}

fn ended(generation: &Generation) -> bool {
    matches!(
        generation.finish_reason(),
        Some(FinishReason::Cancelled | FinishReason::Failed)
    )
}

/// Whether a finished request's terminal prefix retention is still owed,
/// completed, or abandoned after a non-fatal failure during post-finish
/// reconciliation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminalRetention {
    Pending,
    Retained,
    Abandoned,
}

/// Prefix-cache participation for a request admitted with
/// [`PrefixRetention::Retain`]. Absent when the request is transient, so
/// dead prefix-cache state cannot exist without participation.
struct PrefixParticipation {
    /// The cached prefix the request's residency forked, protected while
    /// work derived from it is submitted.
    source: Option<u64>,
    /// The most recent cached prefix entry retained (or refreshed) by this
    /// request, tracked in O(1) so `held_entries` never rescans prefix tokens.
    last_retained: Option<u64>,
    /// Every prefix cache entry retained (or refreshed) by this request, so
    /// failing (for example on non-finite sampling) evicts every entry this
    /// request may have tainted instead of poisoning repeat prompts.
    retained: Vec<u64>,
    prefill_retained: bool,
    terminal_retention: TerminalRetention,
    /// Planned branch points, in prompt order: where this request diverges
    /// from a path the engine holds, and the cache points its admission
    /// declared. Prefill stops at each so the cache can retain a state every
    /// later request diverging there resumes from.
    branches: BTreeSet<usize>,
    /// The opening boundary of the latest user turn, when declared, so
    /// retaining it tags the entry as [`CachePoint::UserBranch`].
    user_branch: Option<usize>,
}

impl PrefixParticipation {
    fn new(branches: BTreeSet<usize>, user_branch: Option<usize>) -> Self {
        Self {
            source: None,
            last_retained: None,
            retained: Vec::new(),
            prefill_retained: false,
            terminal_retention: TerminalRetention::Pending,
            branches,
            user_branch,
        }
    }
}

/// The host's live output stream and its in-flight publication state.
/// Taking or dropping it atomically drops pending tokens and permits.
struct ActivePublication {
    sender: PublicationSender,
    batch_limit: usize,
    pending: Option<Vec<OutputToken>>,
    permits: VecDeque<PublicationPermit>,
}

impl ActivePublication {
    fn new(sender: PublicationSender, batch_limit: usize) -> Self {
        Self {
            sender,
            batch_limit,
            pending: None,
            permits: VecDeque::new(),
        }
    }

    fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    fn extend_permits(&mut self, permits: impl IntoIterator<Item = PublicationPermit>) {
        self.permits.extend(permits);
    }

    fn clear_pending(&mut self) {
        self.pending = None;
        self.permits.clear();
    }

    /// Drain accepted output into reserved permits. Returns whether the
    /// receiver has closed.
    fn drain(&mut self, generation: &mut Generation) -> bool {
        if !self.sender.receiver_open() {
            return true;
        }
        loop {
            let tokens = match self.pending.take() {
                Some(tokens) => tokens,
                None if generation.output_len() > 0 => match generation.take(self.batch_limit) {
                    Ok(tokens) => tokens,
                    Err(_) => break,
                },
                None => break,
            };
            let Some(permit) = self.permits.pop_front() else {
                // Output beyond the reserved bound waits for the next round's
                // reservation.
                self.pending = Some(tokens);
                break;
            };
            match self.sender.output_with_permit(tokens, permit) {
                Ok(()) => {}
                Err((PublishError::Full | PublishError::ExceedsCapacity, _)) => {
                    unreachable!("a publication permit owns an exact output slot")
                }
                Err((PublishError::ReceiverClosed, _)) => return true,
            }
        }
        if self.pending.is_none() && generation.output_len() == 0 {
            self.permits.clear();
        }
        false
    }
}

/// What stays with a request wherever its state is.
struct Record {
    waiting_since: u64,
    /// Monotonic nanosecond timestamp (`Service::now`) when this request began
    /// waiting on `WaitsOn::Memory` with no other progressing request holding
    /// state, cleared whenever it becomes resident or waits behind an active
    /// peer (#698).
    solo_memory_wait_since: Option<u64>,
    service_ns: u64,
    clock: RequestClock,
    error: Option<RequestError>,
    preemption_debt: u32,
    /// Prefix-cache participation; `None` when the request is transient.
    prefix: Option<PrefixParticipation>,
    /// The host's stream and its publication state; `None` once the host
    /// released the request or its terminal outcome was delivered.
    publication: Option<ActivePublication>,
    retirement: Retirement,
}

/// A request's wall-clock timing, kept as llama.cpp's server keeps a slot's:
/// its prompt from the first service it receives to its first accepted output
/// token, its generation from there to its latest accepted token. Everything in
/// between counts, whatever the engine spent it on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RequestClock {
    /// Admitted, never served.
    Waiting,
    /// Served since `started`, no output accepted yet.
    Prompt { started: Instant },
    /// Output accepted: the first token at `first`, the latest at `latest`.
    Generating { started: Instant, first: Instant, latest: Instant },
}

impl RequestClock {
    /// The request receives service at `now`: its prompt starts at its first.
    fn serve(&mut self, now: Instant) {
        if let Self::Waiting = self {
            *self = Self::Prompt { started: now };
        }
    }

    /// The request's generation accepted output at `now`.
    fn accepted(&mut self, now: Instant) {
        *self = match *self {
            Self::Waiting => panic!("output accepted for a request never served"),
            Self::Prompt { started } => Self::Generating { started, first: now, latest: now },
            Self::Generating { started, first, .. } => Self::Generating { started, first, latest: now },
        };
    }

    /// The timings of a request that completes at `now`.
    fn timings(self, now: Instant) -> RequestTimings {
        let nanos = |duration: Duration| u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        match self {
            Self::Waiting => RequestTimings::default(),
            Self::Prompt { started } => RequestTimings {
                prompt_ns: nanos(now - started),
                predicted_ns: 0,
            },
            Self::Generating { started, first, latest } => RequestTimings {
                prompt_ns: nanos(first - started),
                predicted_ns: nanos(latest - first),
            },
        }
    }
}

impl Record {
    /// Drop everything the host would still receive.
    fn release_publication(&mut self) {
        self.publication = None;
    }
}

/// Lowered operations a request submits before anything new. Never empty.
struct Work(Vec<Operation>);

impl Work {
    fn new(operations: Vec<Operation>) -> Option<Self> {
        (!operations.is_empty()).then_some(Self(operations))
    }
}

/// A residency or provisioning that waits on memory once the cache the
/// ledger took was freed: a request standing beside it holds what it
/// lacks, or the cache it took frees off this thread, or a real shortage
/// holds new work back (`MemoryResponse::admission_waits`). It retries at
/// the next change of ours past `at` (an eviction, a release, a request
/// ending, a reading that ends the shortage); one no change of ours can
/// let in fails at once with the typed capacity error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Wait {
    at: AvailabilityEpoch,
    on: WaitsOn,
}

/// What a wait is for: memory, or the end of another request's prompt
/// chain, whose queued chunks an open would orphan (a flight boundary,
/// which advances the epoch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitsOn {
    Memory,
    Chain,
}

enum Stage {
    /// Not resident; a live peer (`producer`) is computing the prefix through
    /// `through`, and this request will resume from it.
    AwaitingPrefix { producer: RequestId, through: usize },
    /// Not resident. Selection makes it resident.
    NonResident(Option<Wait>),
    /// Resident; selection starts a round. A finished request waits here for
    /// its output to drain, or for its reconciliation round.
    Ready,
    /// Resident; its host must drain output before the next round's
    /// publication permits fit.
    AwaitingCredit,
    /// Resident with work outside a target round to submit first: image
    /// encodes after residency, or method (drafter) operations.
    Pending(Work, Option<Wait>),
}

/// A request outside the pipeline.
enum State {
    /// No round started.
    Between(Generation, Stage),
    /// A started target round whose next operation couldn't be provisioned.
    /// It is submitted unchanged when selected.
    Parked(StartedRound, Work, Option<Wait>),
}

impl State {
    /// All composed work has completed. Only this state may be retained or
    /// retired successfully; a logical terminal decision can precede priming.
    fn settled(&self) -> Option<&Generation> {
        match self {
            Self::Between(
                generation,
                Stage::Ready
                | Stage::NonResident(_)
                | Stage::AwaitingCredit
                | Stage::AwaitingPrefix { .. },
            ) => Some(generation),
            _ => None,
        }
    }

    fn generation(&self) -> &Generation {
        match self {
            Self::Between(generation, _) => generation,
            Self::Parked(round, ..) => round.generation(),
        }
    }

    fn add_prefix_stop(&mut self, stop: usize) {
        match self {
            Self::Between(generation, _) => generation.add_prefix_stop(stop),
            Self::Parked(round, ..) => round.add_prefix_stop(stop),
        }
    }

    fn wait(&self) -> Option<Wait> {
        match self {
            Self::Between(_, Stage::NonResident(wait) | Stage::Pending(_, wait))
            | Self::Parked(_, _, wait) => *wait,
            Self::Between(_, _) => None,
        }
    }

    /// Terminate the request's generation, discarding any started round.
    fn terminate(self, cancel: bool) -> Generation {
        match self {
            Self::Between(generation, _) => terminated(generation, cancel),
            Self::Parked(round, ..) if cancel => round.cancel(),
            Self::Parked(round, ..) => round.fail(),
        }
    }
}

struct Request {
    record: Record,
    state: State,
}

/// A request whose work is in the current round.
enum Membership {
    /// Encodes or drafter work: no target round started.
    Generation(Generation),
    Started(StartedRound),
}

impl Membership {
    fn generation(&self) -> &Generation {
        match self {
            Self::Generation(generation) => generation,
            Self::Started(round) => round.generation(),
        }
    }

    fn add_prefix_stop(&mut self, stop: usize) {
        match self {
            Self::Generation(generation) => generation.add_prefix_stop(stop),
            Self::Started(round) => round.add_prefix_stop(stop),
        }
    }

    fn terminate(self, cancel: bool) -> Generation {
        match self {
            Self::Generation(generation) => terminated(generation, cancel),
            Self::Started(round) if cancel => round.cancel(),
            Self::Started(round) => round.fail(),
        }
    }
}

/// A terminated request's finish: cancelled when withdrawn by its client, failed otherwise, so a
/// failure always publishes its classified error rather than an empty completion.
fn terminated(mut generation: Generation, cancel: bool) -> Generation {
    if cancel {
        generation.cancel();
    } else {
        generation.fail();
    }
    generation
}

struct Member {
    record: Record,
    state: Membership,
}

/// A request selection can take, moved out of the map while a round forms.
enum Candidate {
    NonResident(Generation),
    Ready(Generation),
    Pending(Generation, Work),
    Parked(StartedRound, Work),
}

impl Candidate {
    fn from_state(state: State) -> Self {
        match state {
            State::Between(generation, Stage::Ready) => Self::Ready(generation),
            State::Between(generation, Stage::NonResident(_)) => Self::NonResident(generation),
            State::Between(generation, Stage::Pending(work, _)) => Self::Pending(generation, work),
            State::Parked(round, work, _) => Self::Parked(round, work),
            State::Between(_, Stage::AwaitingPrefix { .. } | Stage::AwaitingCredit) => {
                unreachable!("unselectable state reached reservation")
            }
        }
    }

    /// The operations already composed for this candidate, which join a
    /// round as they are.
    fn composed(&self) -> Option<&[Operation]> {
        match self {
            Self::Pending(_, work) | Self::Parked(_, work) => Some(&work.0),
            Self::NonResident(_) | Self::Ready(_) => None,
        }
    }

    fn into_state(self) -> State {
        match self {
            Self::NonResident(generation) => State::Between(generation, Stage::NonResident(None)),
            Self::Ready(generation) => State::Between(generation, Stage::Ready),
            Self::Pending(generation, work) => State::Between(generation, Stage::Pending(work, None)),
            Self::Parked(round, work) => State::Parked(round, work, None),
        }
    }
}

/// How starting a selected request ended.
enum Start {
    /// Its work joins the round.
    Joined(Member, Vec<Operation>),
    /// It waits, or ended, outside the round.
    Returned(Request),
}

fn fail_generation(record: &mut Record, generation: &mut Generation, error: RequestError) {
    // A request that already reached a normal completion only ran a
    // post-finish reconciliation round for prefix retention. Failing that
    // round abandons terminal retention without turning the accepted
    // completion into a request failure.
    if matches!(
        generation.finish_reason(),
        Some(FinishReason::Stop | FinishReason::Length | FinishReason::Context)
    ) {
        if let Some(prefix) = &mut record.prefix {
            prefix.terminal_retention = TerminalRetention::Abandoned;
        }
        return;
    }
    // Accepted output still precedes the terminal failure on this
    // request's stream. Its reserved permits must survive until that
    // output has drained.
    if generation.finish_reason().is_none() {
        generation.fail();
    }
    record.error = Some(error);
}

/// `generation` failed to start its round on an engine invariant: it ends,
/// outside the round.
fn failed(mut record: Record, mut generation: Generation, detail: String) -> Request {
    fail_generation(&mut record, &mut generation, invariant("generation round start")(detail));
    Request {
        record,
        state: State::Between(generation, Stage::Ready),
    }
}

/// How reserving a selected request's start ended (`Service::reserve`).
enum Reservation {
    /// Work composed before the round: it joins as it is.
    Composed(Member, Vec<Operation>),
    /// A round, everything that could turn it back passed: it joins.
    Round(ReservedRound),
    /// It waits, or ended, outside the round.
    Returned(Request),
}

/// A request's next round reserved for its launch: room held for all a
/// round of its allowance publishes, so building it within no more rows
/// ([`Self::build`]) turns nothing back. A launch
/// prices only the rounds it reserved ([`FrontRows`]), which are the rounds
/// it builds.
struct ReservedRound {
    record: Record,
    generation: Generation,
    /// The most rows its round takes.
    allowance: usize,
}

impl ReservedRound {
    /// Reserve `generation`'s next round of at most `allowance` rows, with
    /// `selections` of the round's selection bound left, or turn it back:
    /// no row left it, its publication full (it awaits credit) or its
    /// receiver closed (it is cancelled). A round of fewer rows publishes no
    /// more, so the room held covers any round its launch builds.
    fn reserve(
        mut record: Record,
        generation: Generation,
        allowance: usize,
        selections: usize,
        epoch: &mut AvailabilityEpoch,
    ) -> Reservation {
        if owes_reconciliation(&record, &generation) {
            return Reservation::Round(Self { record, generation, allowance });
        }
        // A prefill chunk ends exactly at each planned branch point, and at
        // the prompt's retained boundary one row before its end.
        let resident = generation.resident_position();
        let allowance = next_stop(&record, &generation, resident)
            .map_or(allowance, |stop| allowance.min(stop - resident));
        // With the round's selection bound spent, a chunk that would reach
        // the end of the prompt (and select there) stops one row short and
        // finishes in a later round; with no row left before the end, the
        // request waits. Decode never gets here with the bound spent.
        let allowance = if selections == 0 {
            allowance.min(
                generation
                    .resume_bound()
                    .saturating_sub(1)
                    .saturating_sub(resident),
            )
        } else {
            allowance
        };
        if allowance == 0 {
            return Reservation::Returned(Request {
                record,
                state: State::Between(generation, Stage::Ready),
            });
        }
        let mut allowance = allowance;
        let mut bound = match generation.publication_bound(allowance) {
            Ok(bound) => bound,
            Err(detail) => return Reservation::Returned(failed(record, generation, detail)),
        };
        if bound != 0 {
            if let Some(publication) = &mut record.publication {
                let capacity = publication.sender.capacity();
                let max_bound = capacity.saturating_mul(publication.batch_limit);
                if bound > max_bound && max_bound > 0 {
                    allowance = allowance.min(max_bound);
                    bound = match generation.publication_bound(allowance) {
                        Ok(bound) => bound,
                        Err(detail) => {
                            return Reservation::Returned(failed(record, generation, detail));
                        }
                    };
                }
                if bound != 0 {
                    let slots = bound.div_ceil(publication.batch_limit);
                    match publication.sender.reserve_outputs(slots) {
                        Ok(permits) => publication.extend_permits(permits),
                        Err(PublishError::Full) => {
                            return Reservation::Returned(Request {
                                record,
                                state: State::Between(generation, Stage::AwaitingCredit),
                            });
                        }
                        Err(PublishError::ExceedsCapacity) => {
                            return Reservation::Returned(failed(
                                record,
                                generation,
                                format!(
                                    "round requires {slots} publication slots, exceeding queue capacity {capacity}"
                                ),
                            ));
                        }
                        Err(PublishError::ReceiverClosed) => {
                            let mut generation = generation;
                            generation.cancel();
                            generation.discard_output();
                            record.release_publication();
                            epoch.advance();
                            return Reservation::Returned(Request {
                                record,
                                state: State::Between(generation, Stage::Ready),
                            });
                        }
                    }
                }
            }
        }
        Reservation::Round(Self { record, generation, allowance })
    }

    /// The kind of the first guess its round runs if granted every guessed
    /// row it holds (`Generation::front_guess`), as the context allows.
    fn front_guess(&self) -> Option<GuessKind> {
        self.generation.front_guess()
    }

    fn into_request(self) -> Request {
        Request {
            record: self.record,
            state: State::Between(self.generation, Stage::Ready),
        }
    }

    /// Build request `id`'s round within `rows` of its rows, with the
    /// guessed rows its `grant` gives, in the form it gives;
    /// `publish_behind` takes whether the decode queued behind a target
    /// round publishes its feature. Nothing turns it back: only its
    /// generation failing an invariant leaves it out of the launch.
    fn build(self, id: RequestId, rows: usize, grant: FrontGrant, publish_behind: impl FnOnce(bool)) -> Start {
        let Self { record, generation, allowance } = self;
        let allowance = allowance.min(rows);
        if owes_reconciliation(&record, &generation) {
            return match generation.start_reconciliation(allowance) {
                Ok(round) => match lower_round(&round, id, round.generation().resident_position(), None) {
                    Ok(operation) => Start::Joined(
                        Member {
                            record,
                            state: Membership::Started(round),
                        },
                        vec![operation],
                    ),
                    Err(detail) => Start::Returned(failed(record, round.fail(), detail)),
                },
                Err((generation, detail)) => Start::Returned(failed(record, generation, detail)),
            };
        }
        match generation.start_round(id, allowance, grant) {
            Ok(RoundStart::Target(round)) => {
                // Where the next round prepares to draft, the decode queued
                // behind this one publishes its feature as that round.
                publish_behind(round.publishes_behind());
                match lower_round(&round, id, round.generation().resident_position(), None) {
                    Ok(operation) => Start::Joined(
                        Member {
                            record,
                            state: Membership::Started(round),
                        },
                        vec![operation],
                    ),
                    Err(detail) => Start::Returned(failed(record, round.fail(), detail)),
                }
            }
            Ok(RoundStart::Method(generation, operations)) => {
                if operations.iter().any(|operation| operation.request() != id) {
                    Start::Returned(failed(
                        record,
                        generation,
                        "method returned an operation for another request".into(),
                    ))
                } else {
                    Start::Joined(
                        Member {
                            record,
                            state: Membership::Generation(generation),
                        },
                        operations,
                    )
                }
            }
            Err((generation, detail)) => Start::Returned(failed(record, generation, detail)),
        }
    }
}

/// A round's launch as its requests join it: their members and work, the
/// rows that work takes, and the selection bound it leaves.
struct Launch {
    members: BTreeMap<RequestId, Member>,
    operations: Vec<Operation>,
    rows: usize,
    selections: usize,
}

/// Physical rows that composed `work` charges against the round's row budget
/// (matching [`Launch::join`]).
fn composed_rows(work: &[Operation]) -> usize {
    work.iter()
        .filter(|operation| matches!(operation, Operation::Forward { .. } | Operation::Head { .. }))
        .map(Operation::row_count)
        .sum()
}

impl Launch {
    fn new(selections: usize) -> Self {
        Self {
            members: BTreeMap::new(),
            operations: Vec::new(),
            rows: 0,
            selections,
        }
    }

    /// Request `id` started (`start`): its work joins the launch, or it goes
    /// back to `requests`. A member whose work passes the selection bound
    /// left joins all the same, so the owner terminates it with that error.
    fn join(
        &mut self,
        id: RequestId,
        start: Start,
        requests: &mut BTreeMap<RequestId, Request>,
    ) -> Result<(), RequestError> {
        let (member, mut work) = match start {
            Start::Joined(member, work) => (member, work),
            Start::Returned(request) => {
                requests.insert(id, request);
                return Ok(());
            }
        };
        self.rows += composed_rows(&work);
        let charge = selection_charge(&work);
        self.members.insert(id, member);
        self.operations.append(&mut work);
        self.selections = self.selections.checked_sub(charge).ok_or_else(|| {
            invariant("scheduler")("a started member exceeds the round's selection bound".into())
        })?;
        Ok(())
    }

    /// Build the rounds a launch that may pair reserved (`reserved`, in
    /// selection order), `fronts` its front rows: each at its exact row and
    /// the guessed rows granted it, or of a claim of the queued pass, at
    /// that pass's rows ([`FrontRows::grant`]). Every round joins, past a
    /// selection-bound violation too, the first of which it returns.
    fn build(
        &mut self,
        reserved: Vec<(RequestId, ReservedRound)>,
        fronts: &FrontRows,
        requests: &mut BTreeMap<RequestId, Request>,
        mut publish_behind: impl FnMut(RequestId, bool),
    ) -> Result<(), RequestError> {
        let mut joined = Ok(());
        for (id, round) in reserved {
            let (grant, rows) = fronts.grant(id);
            let start = round.build(id, rows, grant, |publishes| publish_behind(id, publishes));
            joined = joined.and(self.join(id, start, requests));
        }
        joined
    }
}

fn classify_domain_error(error: DomainError) -> RequestError {
    match error {
        DomainError::Capacity(error) | DomainError::Submit(SubmitError::Capacity(error)) => {
            RequestError::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(error.resource),
                required: error.required,
                available: error.available,
            })
        }
        DomainError::Input(error) => RequestError::Input(error),
        DomainError::State(error) => RequestError::State(error),
        DomainError::Device(error) | DomainError::Submit(SubmitError::Device(error)) => {
            RequestError::Device(error)
        }
        DomainError::Invariant(error) | DomainError::Submit(SubmitError::Invariant(error)) => {
            RequestError::Invariant(error)
        }
        DomainError::WeightRead(error) => RequestError::WeightRead(error),
        error @ DomainError::StateCeiling { .. } => RequestError::Invariant(InvariantError {
            context: "state ceiling",
            detail: error.to_string(),
        }),
    }
}

/// Retryable capacity refusal (HTTP 503 `insufficient_memory`) returned when
/// a request parked on `WaitsOn::Memory` with no progressing peer exceeds
/// [`SOLO_MEMORY_WAIT_TIMEOUT`] (#698).
fn memory_pressure_timeout_error() -> RequestError {
    RequestError::Capacity(ServiceCapacityError {
        resource: CapacityResource::Execution(ResourceKind::RequestState),
        required: 0,
        available: 0,
    })
}

/// A request's refusal where nothing of ours is left to free for it: if its
/// state exceeded the store's structural capacity (`min(capacity, user_cap)`)
/// even alone with all reclaimable cache freed, it fails with permanent
/// [`RequestError::ContextExceedsMemory`] (HTTP 400); if it fits structurally
/// and was only pinched by transient live OS memory pressure, it falls through
/// to [`classify_domain_error`] -> retryable `InsufficientMemory` (HTTP 503)
/// (#620).
fn refused_alone(error: DomainError) -> RequestError {
    match error {
        DomainError::Capacity(ref cap)
            if cap.resource == ResourceKind::RequestState && cap.is_structural() =>
        {
            RequestError::ContextExceedsMemory {
                required: cap.required,
                available: cap.available,
            }
        }
        error => classify_domain_error(error),
    }
}

/// Whether a domain error stops execution rather than one request.
fn is_fatal(error: &DomainError) -> bool {
    matches!(
        error,
        DomainError::Device(_)
            | DomainError::Invariant(_)
            | DomainError::State(_)
            | DomainError::Submit(SubmitError::Device(_) | SubmitError::Invariant(_))
    )
}

fn invariant(context: &'static str) -> impl FnOnce(String) -> RequestError {
    move |detail| RequestError::Invariant(InvariantError { context, detail })
}

/// An eviction that failed an engine invariant, as the domain's own
/// releases fail.
fn release_invariant(context: &'static str) -> impl FnOnce(String) -> DomainError {
    move |detail| DomainError::Invariant(InvariantError { context, detail })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    Runnable,
    AwaitingCompletion,
    OutputBlocked,
    Preempted,
    /// It never ran, and waits on memory: a reading that is not blind, a
    /// standing request's end, or the cache the ledger took to be freed.
    MemoryBlocked,
    Terminal(FinishReason),
}

/// A request refused before it acquires accepted numerical state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    ModelUnloaded {
        cause: ModelUnloadCause,
    },
    /// The request cannot be admitted: the typed failure it would otherwise
    /// have reported (invalid input or a failed engine invariant).
    Refused(RequestError),
}

impl AdmissionError {
    /// An engine invariant failed while admitting.
    fn invariant(context: &'static str) -> impl FnOnce(String) -> Self {
        move |detail| Self::Refused(RequestError::Invariant(InvariantError { context, detail }))
    }
}

impl std::fmt::Display for AdmissionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ModelUnloaded {
                cause: ModelUnloadCause::MemoryPressure,
            } => formatter.write_str("model unloaded due to memory pressure"),
            Self::Refused(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for AdmissionError {}

impl From<DomainError> for AdmissionError {
    fn from(error: DomainError) -> Self {
        Self::Refused(classify_domain_error(error))
    }
}

/// What one [`Owner::run`] left behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ran {
    /// Whether a group is on the device.
    pub in_flight: bool,
    /// Memory escalation decided to unload the model. Every request has been
    /// terminated with memory pressure; the caller drains the flight.
    pub unload: bool,
    /// The owner's next reading of memory that no arrival brings.
    pub reread: Reread,
}

/// How a running expert bank resize relates to the tier's previous resize:
/// a store's first resize follows the load's own reading (term `"load"`,
/// nothing moved before it, and no prior reading generation); each later
/// resize records the previous resize's reading generation, the terms that
/// moved between the two, and the one whose change set the target
/// (`SizingTerms::term`).
#[derive(Clone, Debug)]
enum ResizeOrigin {
    Load,
    Delta {
        before: Option<u64>,
        moved: Vec<SizingTerm>,
        term: Option<&'static str>,
    },
}

impl ResizeOrigin {
    fn from_previous(previous: Option<SizingTerms>, reading: &SizingTerms) -> Self {
        match previous {
            Some(before) => Self::Delta {
                before: before.reading,
                moved: reading.moved(&before),
                term: reading.term(&before),
            },
            None => Self::Load,
        }
    }

    fn before_generation(&self) -> Option<u64> {
        match self {
            Self::Load => None,
            Self::Delta { before, .. } => *before,
        }
    }

    fn moved(&self) -> &[SizingTerm] {
        match self {
            Self::Load => &[],
            Self::Delta { moved, .. } => moved,
        }
    }

    fn term(&self) -> Option<&'static str> {
        match self {
            Self::Load => Some("load"),
            Self::Delta { term, .. } => *term,
        }
    }
}

/// A running expert bank resize: what the process held in the tier's
/// store when it began (`ExecutorDomain::held_bytes_of`), and why it began:
/// the reading its store's target was derived from, and how it relates to the
/// store's previous resize ([`ResizeOrigin`]), which traces the resize to the
/// event that moved its sizing terms.
#[derive(Clone, Debug)]
struct BankBegun {
    held: u64,
    cause: BankBegunFor,
    reading: SizingTerms,
    origin: ResizeOrigin,
}

/// Why an expert bank resize began: a shrink to the bank's derived target,
/// or a growth into free memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BankBegunFor {
    Shrink,
    Growth,
}

impl BankBegunFor {
    /// The resize from `from` to `to` that finished, at `at_unix_ms`, as the
    /// census states it: the shrink or growth it began as, by at least one.
    fn finished(self, from: u64, to: u64, at_unix_ms: u64) -> Result<BankResize, String> {
        let by = |less: u64, more: u64| more.checked_sub(less).and_then(NonZeroU64::new);
        match self {
            Self::Shrink => by(to, from).map(|by| BankResize::Shrank { to, by, at_unix_ms }),
            Self::Growth => by(from, to).map(|by| BankResize::Grew { from, by, at_unix_ms }),
        }
        .ok_or_else(|| format!("a resize begun for {self:?} went from {from} to {to}"))
    }
}

struct ActiveGroup<F: ProgramFamily> {
    flight: DomainFlight<F>,
    operations: Vec<Operation>,
    prefix_uses: Vec<u64>,
}

struct Round {
    selection: Selection,
    started: u64,
    /// The requests whose work is in this round, moved out of the map.
    members: BTreeMap<RequestId, Member>,
    /// Groups not yet submitted, in order; reconciliation appends follow-ups.
    groups: VecDeque<OperationGroup>,
}

enum Pipeline<F: ProgramFamily> {
    /// Between flights: the right to change store bindings is here.
    Idle(StateBindings),
    /// One group on the device. Its flight holds the bindings until
    /// completion returns them.
    InFlight(Round, ActiveGroup<F>),
}

/// How provisioning a group ended.
enum Provisioned {
    /// The group fits: submit it.
    Fits(OperationGroup),
    /// Capacity fits the leading operations: submit them first.
    Split(OperationGroup, OperationGroup),
    /// It waits on memory: its requests wait.
    Short(OperationGroup, Wait),
    /// Optional drafter work (or binding/restoring the drafter head) hit a
    /// capacity shortfall after cache relief: degrade its drafting requests
    /// to target-only (`Plain`) decoding rather than failing them.
    DegradeDrafter(OperationGroup, perchcore_executor::CapacityError),
    /// A single-operation prefill batch's mandatory 1-place elastic
    /// `prefill_arena` exceeded remaining device room after cache and peer
    /// relief: rebuild the round at a smaller sealed prefill row bucket (down
    /// to the zero-arena `VERIFY_ROWS` decode floor) instead of failing.
    ShrinkPrefill(OperationGroup, usize),
    /// Over budget once every release was tried and it holds one operation:
    /// its requests fail at once with the typed capacity error.
    Refused(OperationGroup, RequestError),
}

/// Sub-phase breakdown of `pre_submit_ms` (from target `finish()` return to
/// head `submit_group()` entry) emitted under `PERCHCORE_TRACE_FLIGHTS`.
struct PreSubmitTrace {
    finish_done: Instant,
    reconcile_target: Duration,
    step_boundary: Duration,
    publish_members: Duration,
    finish_round: Duration,
    step_idle: Duration,
    publish_ready: Duration,
    select: Duration,
    plan_prompt: Duration,
    provision: Duration,
    drive_exits: usize,
}

impl PreSubmitTrace {
    fn new(finish_done: Instant) -> Self {
        Self {
            finish_done,
            reconcile_target: Duration::ZERO,
            step_boundary: Duration::ZERO,
            publish_members: Duration::ZERO,
            finish_round: Duration::ZERO,
            step_idle: Duration::ZERO,
            publish_ready: Duration::ZERO,
            select: Duration::ZERO,
            plan_prompt: Duration::ZERO,
            provision: Duration::ZERO,
            drive_exits: 0,
        }
    }
}

fn trace_flights_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("PERCHCORE_TRACE_FLIGHTS").is_some())
}

/// Prefix cache pinning state shared with the domain's synchronous
/// `PrefixReclaimer` without borrowing `Service`.
#[derive(Default)]
struct PinnedPrefixes {
    /// Prefix entry IDs held by live resident requests (soft preference:
    /// evicted last under genuine capacity deficits).
    held: BTreeSet<u64>,
    /// Prefix entry ID whose `Rc<ResumeState>` is actively pinned on the stack
    /// during `open_state_at` (hard exclusion: evicting it while the stack `Rc`
    /// lives frees zero bytes and would orphan or prematurely destroy the hit).
    opening: Option<u64>,
}

/// RAII guard clearing [`PinnedPrefixes::opening`] when `open_state_at` exits.
struct OpeningPrefixGuard {
    pinned: std::rc::Rc<std::cell::RefCell<PinnedPrefixes>>,
}

impl Drop for OpeningPrefixGuard {
    fn drop(&mut self) {
        self.pinned.borrow_mut().opening = None;
    }
}

/// Prefix metadata captured atomically from a [`PrefixHit`] before calling
/// `open_state_at`, eliminating any post-open re-lookup into `prefix_cache`.
struct OpenedPrefix {
    id: u64,
    position: usize,
    method: perchcore_generation::MethodCheckpoint,
}

/// Everything the owner holds except its pipeline.
struct Service<F: ProgramFamily> {
    scheduler: Scheduler,
    /// Requests outside the pipeline.
    requests: BTreeMap<RequestId, Request>,
    epoch: AvailabilityEpoch,
    now: u64,
    prefix_cache: std::rc::Rc<std::cell::RefCell<PrefixCache<std::rc::Rc<ResumeState>>>>,
    /// Snapshot of prefix entry IDs currently held by live resident requests
    /// (plus any prefix actively being opened in `open_state_at`), read by the
    /// domain's synchronous `PrefixReclaimer` without borrowing `Service`.
    pinned_prefixes: std::rc::Rc<std::cell::RefCell<PinnedPrefixes>>,
    /// What the owner holds of memory between flights ([`between_flights`]).
    memory: BetweenFlights,
    /// The model unloaded for memory since the run last asked
    /// ([`MemoryHost::unload`]).
    unloaded: bool,
    /// The timed reading the run's last step that read memory left
    /// ([`Self::ran`]).
    reread: Reread,
    wakes: Arc<dyn Wakes>,
    pre_submit: Option<PreSubmitTrace>,
    /// Most recent 1-row-per-sequence plain target decode step duration
    /// (seconds), consumed once by runtime drafter yield counterfactual verification.
    last_plain_step_seconds: Option<f64>,
    /// Most recent adaptive drafting signal observed from an active or just-retired
    /// request, so idle-boundary `evaluate_runtime_drafter_yield` (`self.requests.is_empty()`)
    /// can trigger Trigger A runtime drafter yield cleanly without mid-request stalls.
    last_adaptive_yield_signal: Option<perchcore_executor::DrafterYieldSignal>,
    /// Boxed as it is made (`ExecutorDomain::with_family`). Declared last so
    /// `requests` and `prefix_cache` (which may hold `OwnedTensor`-backed
    /// `FeatureRef`s and `StateCheckpoint`s) drop while the domain's ledger
    /// owner is still registered on this thread and `StateStore` drops inside
    /// the domain's teardown change.
    domain: Box<ExecutorDomain<F>>,
}

/// One bank tier's resize state: its running resize (if any) and the reading
/// its last resize began on, against which the next one's moved terms are read.
struct TierResize {
    /// The running expert bank resize this owner began: the stores resize on
    /// their own (`BankStep::Begun`).
    began: Option<BankBegun>,
    /// The reading this tier's last resize began on.
    sized: Option<SizingTerms>,
}

/// Whether a memory reading is owed at the next step and whether the worker is
/// waking from a [`Reread::Settled`] idle period.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadingState {
    /// Active: no reading owed, not waking from an idle period.
    Active,
    /// A reading is owed at the next step whatever brings it: the load's
    /// first, the worker's timed one ([`Owner::reread`]), or one a change
    /// beside it deferred (`MemoryReading::Beside`).
    Owed,
    /// The worker went idle with [`Reread::Settled`] (no flight and no timed
    /// reading running) at this `readings_generation`; no reading is owed yet.
    Settled(u64),
    /// Was [`Self::Settled`] at this `readings_generation` and now owes a
    /// fresh reading (e.g., after admission or a deferred wake reading): an
    /// unpressured wake whose stores were unread while asleep opens a fresh
    /// baseline.
    WakingFromIdle(u64),
}

impl ReadingState {
    fn is_owed(self) -> bool {
        matches!(self, Self::Owed | Self::WakingFromIdle(_))
    }

    /// Mark a reading owed at the next step, preserving any settled idle
    /// baseline generation.
    fn owe(&mut self) {
        *self = match *self {
            Self::Active | Self::Owed => Self::Owed,
            Self::Settled(generation) | Self::WakingFromIdle(generation) => {
                Self::WakingFromIdle(generation)
            }
        };
    }

    /// A new request was admitted: if the worker was idle-settled, it owes a
    /// fresh reading before selection/provisioning while keeping its idle
    /// baseline generation.
    fn on_admit(&mut self) {
        if let Self::Settled(generation) = *self {
            *self = Self::WakingFromIdle(generation);
        }
    }

    /// The worker went idle with [`Reread::Settled`] at `generation`.
    fn mark_settled(&mut self, generation: u64) {
        *self = match *self {
            Self::Active | Self::Settled(_) => Self::Settled(generation),
            Self::Owed | Self::WakingFromIdle(_) => Self::WakingFromIdle(generation),
        };
    }

    /// Begin a memory observation step: consume any owed flag, clear any idle
    /// baseline if `pressured`, and return `(owed, after_idle)`.
    fn begin_step(&mut self, pressured: bool, readings_generation: u64) -> (bool, bool) {
        let owed = self.is_owed();
        let after_idle = if pressured {
            *self = Self::Active;
            false
        } else {
            match *self {
                Self::Active | Self::Owed => {
                    *self = Self::Active;
                    false
                }
                Self::Settled(generation) | Self::WakingFromIdle(generation) => {
                    *self = Self::Settled(generation);
                    generation == readings_generation
                }
            }
        };
        (owed, after_idle)
    }

    /// A reading completed: clear any idle baseline.
    fn on_read(&mut self) {
        *self = Self::Active;
    }
}

const ACTIVE_MIN_REREAD: Duration = Duration::from_millis(50);
const ACTIVE_MAX_REREAD: Duration = Duration::from_secs(1);
const OPPORTUNITY_REREAD: Duration = Duration::from_secs(2);
const PENDING_RETRY_MIN_REREAD: Duration = Duration::from_millis(25);
const PENDING_RETRY_MAX_REREAD: Duration = Duration::from_millis(50);
/// Maximum wall-clock time a request parked on `WaitsOn::Memory` waits when no
/// other progressing request holds state to free memory for it (for example
/// while `admission_waits` stands or async cache reclaim is pending). Covers
/// transient 1–2 s OS pressure blips and async bank shrinks while ensuring
/// persistent shortages return retryable `RequestError::Capacity` (HTTP 503
/// `insufficient_memory`) instead of hanging silently forever (#698).
const SOLO_MEMORY_WAIT_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum interval between synchronous OS/driver memory readings during
/// steady-state decode when our own `holdings_generation()` has not moved
/// (external pressure, completed resizes, owed readings, and holdings changes
/// still trigger an immediate read).
const STEADY_MEMORY_READ_INTERVAL: Duration = Duration::from_millis(250);

/// What a loaded model's owner holds of its memory between flights
/// ([`between_flights`]): the expert bank's running resizes, the load's
/// newly stored measures, and whether new work waits on a real shortage.
pub struct BetweenFlights {
    /// Each store's expert bank resize state.
    tiers: [TierResize; BankTier::COUNT],
    /// Costs the executor stored since the load was priced, which price it
    /// from the next flight boundary on ([`Owner::measure_load`]).
    measures: Option<LoadMeasures>,
    /// The last reading's shortage holds the bank at its floor: no request
    /// becomes resident anew until a reading finds none (the ordered
    /// response's second step, `MemoryResponse::admission_waits`).
    admission_waits: bool,
    /// A synchronous cache reclaimer reported [`ReclaimOutcome::Pending`] while
    /// idle (for example, transiently pinned bank slots or fenced GPU pool
    /// blocks): keeps `check_no_unwakeable_wait` satisfied and schedules a
    /// bounded timed reread wakeup whose arrival advances the epoch so parked
    /// requests retry without busy-spinning (#620).
    reclaim_pending: bool,
    /// Whether a memory reading is owed and whether the worker is waking from
    /// an idle [`Reread::Settled`] period.
    reading: ReadingState,
    /// Whether the worker currently holds a live scheduled reread timer
    /// (`Rereading::Scheduled`): armed when `Owner::run` returns
    /// `Reread::Stands` or `Reread::After`, cleared when `Owner::run` returns
    /// `Reread::Settled` (including while a flight is in progress) or when
    /// `Owner::reread` consumes a fired timer (`Rereading::Fired`). Prevents
    /// an idle owner from returning `Reread::Unread` into a disarmed worker
    /// while `admission_waits`, an active/opportunity standing, or a deferred
    /// owed reading (`MemoryReading::Beside`) still requires a wake (#660).
    worker_rereading: bool,
    /// The domain's `holdings_generation()` at the last completed memory
    /// reading: lets a pure speculative `Head` flight boundary skip redundant
    /// synchronous OS/driver reads when our own holdings did not change.
    last_read_holdings: Option<u64>,
    /// Wall-clock time of the last completed memory reading, used to bound
    /// external-pressure polling during steady-state decode.
    last_read_at: Option<Instant>,
}

impl BetweenFlights {
    /// A resize of `tier` storage began, as `begun`: the bank begins none of
    /// a store while one of it runs.
    fn bank_begun(&mut self, tier: BankTier, begun: BankBegun) -> Result<(), String> {
        match &mut self.tiers[tier.index()].began {
            Some(running) => Err(format!("a {tier:?} resize began beside one running since {:?}", running.cause)),
            slot => {
                *slot = Some(begun);
                Ok(())
            }
        }
    }

    /// A load's memory as it opens: nothing in motion, read at its first
    /// step.
    pub fn new() -> Self {
        Self {
            tiers: [const { TierResize { began: None, sized: None } }; BankTier::COUNT],
            measures: None,
            admission_waits: false,
            reclaim_pending: false,
            reading: ReadingState::Owed,
            worker_rereading: false,
            last_read_holdings: None,
            last_read_at: None,
        }
    }
    /// Whether a flight boundary should perform a synchronous OS/driver memory
    /// read: true whenever our own `holdings_generation()` moved since the last
    /// completed reading, or (when `allow_steady`) once `STEADY_MEMORY_READ_INTERVAL`
    /// has elapsed since the last reading. External pressure, completed resizes,
    /// and owed readings still force a read inside `observe_memory`.
    fn boundary_read_due(&self, holdings: u64, allow_steady: bool) -> bool {
        self.boundary_read_due_at(holdings, allow_steady, Instant::now())
    }

    fn boundary_read_due_at(&self, holdings: u64, allow_steady: bool, now: Instant) -> bool {
        let steady_due = allow_steady
            && self
                .last_read_at
                .is_none_or(|at| now.saturating_duration_since(at) >= STEADY_MEMORY_READ_INTERVAL);
        self.last_read_holdings != Some(holdings) || steady_due
    }
}

/// What [`between_flights`] runs on: the loaded model's domain and the
/// owner's memory, the service clock and its completion wakes, and the
/// model's unload (below the scheduler, an instrument has no requests): the
/// one owner of the between-flight memory step is that function, and a host
/// gives it only these.
pub trait MemoryHost {
    type Family: ProgramFamily;
    fn domain(&mut self) -> &mut ExecutorDomain<Self::Family>;
    fn memory(&mut self) -> &mut BetweenFlights;
    /// The service clock, in nanoseconds.
    fn now(&self) -> u64;
    fn completion(&self) -> perchcore_executor::CompletionWake;
    /// An availability change: what waits on one retries.
    fn advance_epoch(&mut self);
    /// Unload the model for memory: every request is terminated.
    fn unload(&mut self);
    /// Sync any pinned-prefix hint before invoking domain memory paths that
    /// may synchronously reclaim `CacheKind::Prefix` through the ledger.
    fn sync_pinned_prefixes(&self) {}
    /// Evict the retained prefixes worth least while the ledger owes their
    /// cache (`ExecutorDomain::prefix_owed`), settling the slabs after
    /// each: whether any was. A host without a prefix cache retains none.
    fn evict_owed_prefixes(&mut self) -> bool;
    /// Evict the single retained prefix worth least (including spared
    /// conversation checkpoints) and settle the freed state slabs: used when
    /// `StateStore` row or recurrent-bank capacity (`ResourceKind::StateRows`
    /// or `ResourceKind::RecurrentBanks`) is short.
    fn evict_one_prefix(&mut self) -> bool {
        false
    }
    /// Live valuation summary of unsubmitted retained prefixes across both
    /// state pools (`ExecutorDomain::value_cache`); none without one.
    fn prefix_value(&self) -> Option<perchcore_executor::PrefixValuation>;
    /// The requests the host can evict now: the only ones a real
    /// shortage's relief names ([`Self::preempt`]).
    fn evictable(&self) -> BTreeSet<RequestId>;
    /// Evict `sequences`, the requests a real shortage's relief named, each
    /// of them evictable since the reading that named them.
    fn preempt(&mut self, sequences: &[RequestId]) -> Result<(), RequestError>;
    /// Evaluate runtime drafter memory yield between unchained flights (if any
    /// active adaptive drafting method or existing runtime yield applies) and
    /// propagate the resulting yielded flag into live generations.
    fn evaluate_runtime_drafter_yield(&mut self, _bindings: &mut StateBindings) -> Result<(), RequestError> {
        Ok(())
    }
    /// Propagate the domain's live `drafter_is_runtime_yielded()` state into
    /// all resident generations after a pressure yield.
    fn sync_drafter_yielded(&self) {}
}

pub struct Owner<F: ProgramFamily = NativeFamily> {
    /// Declared before `service` so `StateBindings` and any in-flight flight
    /// or member drop before `service.domain` releases its ledger owner.
    pipeline: Pipeline<F>,
    service: Service<F>,
}

impl<F: ProgramFamily> Owner<F> {
    pub fn new(
        domain: Box<ExecutorDomain<F>>,
        bindings: StateBindings,
        limits: ServiceLimits,
        wakes: Arc<dyn Wakes>,
    ) -> Result<Self, String> {
        Self::with_prefix_cache_capacity(
            domain,
            bindings,
            limits,
            PrefixCacheCapacity::disabled(),
            wakes,
        )
    }

    pub fn with_prefix_cache_capacity(
        domain: Box<ExecutorDomain<F>>,
        bindings: StateBindings,
        limits: ServiceLimits,
        capacity: PrefixCacheCapacity,
        wakes: Arc<dyn Wakes>,
    ) -> Result<Self, String> {
        // The OS's pressure events wake the owner, whose run reads memory.
        domain.watch_pressure(wakes.pressure());
        let prefix_cache = std::rc::Rc::new(std::cell::RefCell::new(PrefixCache::new(capacity)));
        let pinned_prefixes = std::rc::Rc::new(std::cell::RefCell::new(PinnedPrefixes::default()));
        {
            let cache = std::rc::Rc::downgrade(&prefix_cache);
            let pinned = std::rc::Rc::downgrade(&pinned_prefixes);
            domain.register_prefix_evictor(std::rc::Rc::new(move || {
                let (Some(cache), Some(pinned)) = (cache.upgrade(), pinned.upgrade()) else {
                    return false;
                };
                let pinned = pinned.borrow();
                let evicted = cache
                    .borrow_mut()
                    .evict_one_excluding(&pinned.held, pinned.opening);
                evicted
            }));
            let cache = std::rc::Rc::downgrade(&prefix_cache);
            domain.register_prefix_valuer(std::rc::Rc::new(move || {
                cache.upgrade().and_then(|cache| cache.borrow().valuation())
            }));
        }
        Ok(Self {
            service: Service {
                domain,
                scheduler: Scheduler::new(limits)?,
                requests: BTreeMap::new(),
                epoch: AvailabilityEpoch::default(),
                now: 0,
                prefix_cache,
                pinned_prefixes,
                memory: BetweenFlights::new(),
                unloaded: false,
                reread: Reread::Unread,
                wakes,
                pre_submit: None,
                last_plain_step_seconds: None,
                last_adaptive_yield_signal: None,
            },
            pipeline: Pipeline::Idle(bindings),
        })
    }

    pub fn with_resource_plan(
        domain: Box<ExecutorDomain<F>>,
        bindings: StateBindings,
        limits: ServiceLimits,
        plan: &ResourcePlan,
        wakes: Arc<dyn Wakes>,
    ) -> Result<Self, String> {
        Self::with_prefix_cache_capacity(
            domain,
            bindings,
            limits,
            PrefixCacheCapacity::from_resource_plan(plan),
            wakes,
        )
    }

    /// Logical admission: record the request and hand the host its stream.
    /// It opens no state and grows nothing; it becomes resident when a round
    /// selects it.
    pub fn admit(
        &mut self,
        generation: Generation,
        input: PreparedModelInput,
        retention: PrefixRetention,
        output_capacity: usize,
        now: u64,
    ) -> Result<(RequestId, PublicationReceiver), AdmissionError> {
        let members = match &mut self.pipeline {
            Pipeline::InFlight(round, _) => Some(&mut round.members),
            Pipeline::Idle(_) => None,
        };
        self.service
            .admit(generation, input, retention, output_capacity, now, members)
    }

    /// Stop a live request through its ordered stream. Work in flight still
    /// reconciles before the request retires.
    pub fn stop(&mut self, request: RequestId) {
        self.terminate_request(request, false);
    }

    /// Release a request the host abandoned: no terminal outcome reaches it.
    pub fn cancel(&mut self, request: RequestId) {
        self.terminate_request(request, true);
    }

    fn terminate_request(&mut self, id: RequestId, release: bool) {
        if let Pipeline::InFlight(round, _) = &mut self.pipeline {
            if let Some(Member { mut record, state }) = round.members.remove(&id) {
                // Work in flight reconciles as aborted; queued work is dropped.
                let mut generation = state.terminate(true);
                generation.discard_output();
                if release {
                    record.release_publication();
                } else if let Some(publication) = &mut record.publication {
                    publication.clear_pending();
                }
                round.members.insert(
                    id,
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                );
                return;
            }
        }
        self.service.terminate_request(id, release);
    }

    pub fn snapshot(&self, request: RequestId) -> Option<RequestSnapshot> {
        if let Pipeline::InFlight(round, _) = &self.pipeline {
            if let Some(member) = round.members.get(&request) {
                return Some(snapshot(
                    member.state.generation(),
                    match member.state.generation().finish_reason() {
                        Some(finish) if ended(member.state.generation()) => {
                            Status::Terminal(finish)
                        }
                        _ => Status::AwaitingCompletion,
                    },
                ));
            }
        }
        let request = self.service.requests.get(&request)?;
        Some(snapshot(
            request.state.generation(),
            self.service.status(request),
        ))
    }

    /// A fresh reading of every memory domain, then what each store's
    /// ledger holds allocated, by class.
    pub fn observe(&self) -> Result<WorkerReply, String> {
        Ok(WorkerReply::Observed {
            readings: self.service.domain.observe_memory(),
            stores: self.store_allocations(),
            serving: self.serving_census()?,
        })
    }

    /// How the model serves now ([`ServingCensus`]).
    pub fn serving_census(&self) -> Result<ServingCensus, String> {
        let service = &self.service;
        let experts = service.domain.expert_residency().map_err(|error| error.to_string())?;
        Ok(ServingCensus {
            group_places: service.domain.group_places(),
            group_capacity: service.domain.chain_capacity(),
            experts,
        })
    }

    /// What each store's ledger holds allocated, by class.
    pub fn store_allocations(&self) -> Vec<StoreAllocation> {
        self.service.domain.store_allocations()
    }

    /// The state stores' bytes, every holder's (cached prefixes included)
    /// read from the stores' own records.
    pub fn state_bytes(&self) -> StateBytes {
        self.service.domain.state_bytes()
    }

    pub fn completed_service_ns(&self) -> u128 {
        self.service.scheduler.completed_service_ns()
    }

    pub fn cached_prefixes(&self) -> usize {
        self.service.prefix_cache.borrow().len()
    }

    /// Claim `bytes` of memory beside the model for the service's
    /// measurement job, in place of any claim before, which is released
    /// (`ExecutorDomain::claim_measurement_room`): a committed claim on the
    /// device's ledger, which cache yields to at once, so it is answered
    /// now, refused only where the model's committed memory leaves it short.
    /// A measurement waits for no request's end: short is short.
    pub fn claim_measurement_room(&mut self, bytes: u64) -> RoomGrant {
        let (granter, grant) = RoomGrant::new();
        let claimed = self.service.domain.claim_measurement_room(bytes);
        granter.answer(claimed.map_err(|short| RoomRefusal::Short { bytes: short.over }));
        grant
    }

    /// The measurement job holding the room was started as `process`
    /// (`ExecutorDomain::attach_measurement_process`).
    pub fn attach_measurement_process(&mut self, process: perchcore_executor::ProcessId) {
        self.service.domain.attach_measurement_process(process);
    }

    /// The measurement job ended: its claim is released.
    pub fn release_measurement_room(&mut self) {
        self.service.domain.release_measurement_room();
    }

    /// Price the load by `measures` from the next flight boundary on
    /// ([`between_flights`]), a later call's replacing an earlier one's not
    /// yet applied: no step in flight is recorded or priced by measures it
    /// did not run under.
    pub fn measure_load(&mut self, measures: LoadMeasures) {
        self.service.memory.measures = Some(measures);
    }

    /// The worker's timed reading of memory is due ([`Reread`]): the next
    /// run reads memory.
    pub fn reread(&mut self) {
        self.service.memory.worker_rereading = false;
        self.service.memory.reading.owe();
        if std::mem::take(&mut self.service.memory.reclaim_pending) {
            self.service.advance_epoch();
        }
    }

    /// What the census counts moves only with: the generation of what the
    /// load's ledgers hold (`ExecutorDomain::holdings_generation`), and the
    /// expert bank's cover (`ExecutorDomain::expert_cover`), which moves
    /// through decode with no holding moving. Equal across two runs,
    /// nothing the census counts changed.
    pub fn census_key(&self) -> (u64, Option<perchcore_executor::ExpertCover>) {
        (self.service.domain.holdings_generation(), self.service.domain.expert_cover())
    }

    pub fn inspect_domain<R>(
        &self,
        inspect: impl FnOnce(&ExecutorDomain<F>) -> Result<R, String>,
    ) -> Result<R, String> {
        inspect(&self.service.domain)
    }

    /// Consume a reserved wake for this request's exact queue. Output credit
    /// lets a request waiting on it start its next round; receiver closure
    /// releases the request.
    pub fn publication_wake(&mut self, request: RequestId, wake: PublicationWake) {
        let cancelled = match wake.kind() {
            PublicationWakeKind::OutputCredit => {
                self.service.output_credit(request, wake, &mut self.pipeline);
                false
            }
            PublicationWakeKind::Cancelled => self
                .service
                .publication_sender(request, &mut self.pipeline)
                .is_some_and(|sender| sender.process_cancelled(wake)),
        };
        if cancelled {
            self.cancel(request);
        }
    }

    /// Terminate every live request with `error`: the lifecycle is draining.
    pub fn terminate_all(&mut self, error: RequestError) {
        let members = match &mut self.pipeline {
            Pipeline::InFlight(round, _) => Some(&mut round.members),
            Pipeline::Idle(_) => None,
        };
        self.service.terminalize_all(error, members);
    }

    /// Run every transition that is possible now. An error is fatal: every
    /// request has been terminated with it and execution must stop.
    pub fn run(self, now: u64) -> Result<(Self, Ran), RequestError> {
        let Owner {
            mut service,
            pipeline,
        } = self;
        match service.drive(pipeline, now) {
            Ok((pipeline, ran)) => {
                if let Pipeline::Idle(_) = &pipeline {
                    assert!(
                        ran.unload
                            || (!service.memory.admission_waits
                                && !service.memory.reclaim_pending
                                && !service.memory.reading.is_owed())
                            || service.memory.worker_rereading,
                        "invariant violated: an idle owner exited with admission_waits={}, reclaim_pending={}, reading_owed={} without an armed reread timer (reread={:?})",
                        service.memory.admission_waits,
                        service.memory.reclaim_pending,
                        service.memory.reading.is_owed(),
                        ran.reread,
                    );
                    service.check_no_unwakeable_wait();
                }
                Ok((Owner { service, pipeline }, ran))
            }
            Err((mut members, error)) => {
                // Members are dropped with the owner; terminating them first
                // delivers their outcome.
                service.terminalize_all(error.clone(), members.as_mut());
                Err(error)
            }
        }
    }
}

fn snapshot(generation: &Generation, status: Status) -> RequestSnapshot {
    let usage = generation.detailed_usage();
    RequestSnapshot {
        status,
        prompt_tokens: usage.prompt_tokens,
        cached_tokens: usage.cached_tokens,
        resident_position: generation.resident_position(),
        output_tokens: generation.output_len(),
    }
}

type Fatal = (Option<BTreeMap<RequestId, Member>>, RequestError);

fn head_timed_launch(phase: HeadPhase, proposals_empty: bool) -> Option<TimedLaunch> {
    match phase {
        HeadPhase::Priming { .. } => None,
        HeadPhase::Generation if proposals_empty => Some(TimedLaunch::Entry),
        HeadPhase::Generation => Some(TimedLaunch::Draft),
    }
}

impl<F: ProgramFamily> Service<F> {
    fn time(&mut self, now: u64) -> Result<(), RequestError> {
        if now < self.now {
            return Err(invariant("service clock")("service clock moved backwards".into()));
        }
        self.now = now;
        Ok(())
    }

    fn admit(
        &mut self,
        mut generation: Generation,
        input: PreparedModelInput,
        retention: PrefixRetention,
        output_capacity: usize,
        now: u64,
        members: Option<&mut BTreeMap<RequestId, Member>>,
    ) -> Result<(RequestId, PublicationReceiver), AdmissionError> {
        self.time(now).map_err(AdmissionError::Refused)?;
        self.domain.stop_expert_rehome();
        self.domain.served_request(!input.vision().is_empty());
        if generation.is_resident() || generation.usage().completion_tokens != 0 {
            return Err(AdmissionError::invariant("admission")(
                "only a fresh generation can be admitted".into(),
            ));
        }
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
        let prefix_cache = matches!(reuse, PrefixReuse::Reusable { .. });
        if let Some(point) = user_branch {
            if !cache_points.contains(&point) {
                cache_points.push(point);
            }
        }
        generation
            .set_prefix_reuse(reuse)
            .map_err(AdmissionError::invariant("admission"))?;
        if !input.tokens().is_empty()
            && (input.tokens() != generation.prompt()
                || input.layout() != generation.layout()
                || input.prompt_coordinates() != *generation.coordinates())
        {
            return Err(AdmissionError::invariant("admission")(
                "prepared input does not match generation prompt, layout, or coordinates".into(),
            ));
        }
        let path = PrefixPath::of(&generation);
        if cache_points
            .iter()
            .any(|&point| point >= generation.prompt().len() || !path.exact_boundary(point))
        {
            return Err(AdmissionError::invariant("admission")(
                "a cache point must be an exact boundary inside the prompt".into(),
            ));
        }
        let id = RequestId::admitted();
        let wakes = self.wakes.clone();
        let (sender, receiver) = PublicationQueue::bounded(output_capacity, move |wake| {
            wakes.publication(id, wake);
        })
        .map_err(|error| AdmissionError::invariant("publication")(error.to_owned()))?;
        self.domain
            .install_input(id, input)
            .map_err(|error| AdmissionError::Refused(RequestError::Input(error)))?;
        let is_idle = members.is_none();
        let (prefix, stage) = if prefix_cache {
            let plan = self.plan_branches(path, generation.resume_bound(), &cache_points, members);
            let stops: Vec<usize> = plan.branches.iter().copied().collect();
            generation.set_prefix_stops(&stops);
            let stage = match plan.awaited {
                Some((producer, through)) => Stage::AwaitingPrefix { producer, through },
                None => Stage::NonResident(None),
            };
            (Some(PrefixParticipation::new(plan.branches, user_branch)), stage)
        } else {
            (None, Stage::NonResident(None))
        };
        if is_idle
            && self
                .memory
                .last_read_at
                .is_none_or(|at| at.elapsed() >= STEADY_MEMORY_READ_INTERVAL)
        {
            self.memory.reading.owe();
        } else {
            self.memory.reading.on_admit();
        }
        self.requests.insert(
            id,
            Request {
                record: Record {
                    waiting_since: now,
                    solo_memory_wait_since: None,
                    service_ns: 0,
                    clock: RequestClock::Waiting,
                    error: None,
                    preemption_debt: 0,
                    prefix,
                    publication: Some(ActivePublication::new(sender, output_capacity)),
                    retirement: receiver.retirement(),
                },
                state: State::Between(generation, stage),
            },
        );
        Ok((id, receiver))
    }

    /// Branch points for a new request's `path`: each declared cache point
    /// no entry holds yet, and the deepest position where it diverges from a
    /// cached path or a live request's prompt. A live request that has not
    /// yet prefilled to its divergence from this one stops there too, so the
    /// shared prefix is cached by whichever request reaches it first and
    /// every later request resumes at it instead of recomputing.
    fn plan_branches(
        &mut self,
        path: PrefixPath,
        bound: usize,
        cache_points: &[usize],
        mut members: Option<&mut BTreeMap<RequestId, Member>>,
    ) -> BranchPlan {
        let resumed = self.prefix_cache.borrow().deepest(path, bound);
        let mut branches = BTreeSet::new();
        for &point in cache_points {
            if !self.prefix_cache.borrow().holds(path, point) {
                plan_declared(&mut branches, point, resumed, path.len());
            }
        }
        // When retained checkpoints are endpoint-only (hybrid/recurrent or
        // sliding-window models, or drafter-coupled states where interior
        // forking is impossible), plan pass-aligned periodic interior
        // checkpoints so a follow-up request sharing a long single-message
        // document prefix with a different trailing question hits the deepest
        // stride checkpoint instead of cold-prefilling from token 0 (#532),
        // without ever splitting a streamed MoE prompt-group pass.
        let endpoint_only = !self.domain.supports_unbounded_interior_fork()
            || path.method() != MethodChoice::Plain;
        // Skip extra periodic interior checkpoints only when defending a live
        // wholly-resident expert bank that is already past its hold ceiling;
        // streamed MoEs (`!whole`) always keep pass-aligned `#532` checkpoints.
        if endpoint_only
            && self.prefix_cache.borrow().max_entries() > 0
            && !self.domain.resident_bank_exceeds_headroom()
        {
            let chunk_rows = self
                .domain
                .fitting_prefill_rows(self.scheduler.limits().prefill_tokens().max(1))
                .max(1);
            let pass_tokens = chunk_rows.saturating_mul(self.domain.prompt_group_places().get());
            let stride = crate::prefix_cache::periodic_checkpoint_stride(pass_tokens);
            let cache = self.prefix_cache.borrow();
            crate::prefix_cache::plan_periodic_checkpoints(
                &mut branches,
                path,
                resumed,
                stride,
                |point| cache.holds(path, point),
            );
        }
        let mut deepest = self.prefix_cache.borrow().shared_boundary(path);
        // The deepest shared prefix a live peer is still prefilling toward
        // and will cache at its branch point, with that peer's identity.
        let mut in_flight: Option<(RequestId, usize)> = None;
        let mut added_peer_stops: Vec<(RequestId, usize)> = Vec::new();
        let live = self
            .requests
            .iter_mut()
            .filter_map(|(&id, request)| {
                let prefix = request.record.prefix.as_mut()?;
                Some((id, prefix, request.state.generation(), Some(&request.state)))
            })
            .chain(
                members
                    .as_deref_mut()
                    .into_iter()
                    .flat_map(|members| members.iter_mut())
                    .filter_map(|(&id, member)| {
                        let prefix = member.record.prefix.as_mut()?;
                        Some((id, prefix, member.state.generation(), None))
                    }),
            );
        for (peer_id, prefix, generation, outside) in live {
            let shared = path.shared_with_prompt_of(PrefixPath::of(generation));
            deepest = deepest.max(shared);
            let before_len = prefix.branches.len();
            plan_branch(
                &mut prefix.branches,
                shared,
                generation.resident_position(),
                generation.prompt().len(),
            );
            if prefix.branches.len() > before_len {
                added_peer_stops.push((peer_id, shared));
            }
            if let Some(stop) = peer_stop(&prefix.branches, shared) {
                // A round member is resident; a request outside the
                // pipeline may not be yet.
                let computes = match outside {
                    Some(state) => computes_toward(state, stop, |peer| {
                        self.prefix_cache
                            .borrow()
                            .deepest(PrefixPath::of(peer), peer.resume_bound())
                    }),
                    None => prefilling_toward(generation, stop),
                };
                if computes && in_flight.is_none_or(|(_, best)| stop > best) {
                    in_flight = Some((peer_id, stop));
                }
            }
        }
        for (peer_id, stop) in added_peer_stops {
            if let Some(request) = self.requests.get_mut(&peer_id) {
                request.state.add_prefix_stop(stop);
            } else if let Some(member) = members.as_deref_mut().and_then(|m| m.get_mut(&peer_id)) {
                member.state.add_prefix_stop(stop);
            }
        }
        if !worthwhile(deepest, resumed, path.len()) {
            return BranchPlan {
                branches,
                awaited: None,
            };
        }
        if let Some((producer, through)) = in_flight.and_then(|(producer, stop)| {
            awaited_prefix(stop, deepest, resumed, path.len()).map(|through| (producer, through))
        }) {
            // A peer computes this prefix now: wait for it to be cached.
            return BranchPlan {
                branches,
                awaited: Some((producer, through)),
            };
        }
        plan_branch(&mut branches, deepest, resumed, path.len());
        BranchPlan {
            branches,
            awaited: None,
        }
    }

    /// The cached entries live requests hold, among the service's requests
    /// and the in-flight round's `members`: the entry each resumed from and
    /// the deepest within its resident rows (see [`PrefixCache::held`]).
    /// Each costs one bank while its holder lives: the cache releases it
    /// last.
    fn held_entries(&self, members: Option<&BTreeMap<RequestId, Member>>) -> BTreeSet<u64> {
        self.requests
            .values()
            .map(|request| (&request.record, request.state.generation()))
            .chain(
                members
                    .into_iter()
                    .flat_map(BTreeMap::values)
                    .map(|member| (&member.record, member.state.generation())),
            )
            .filter(|(_, generation)| generation.is_resident() && generation.finish_reason().is_none())
            .filter_map(|(record, _)| record.prefix.as_ref())
            .flat_map(|prefix| [prefix.source, prefix.last_retained].into_iter().flatten())
            .collect()
    }

    fn sync_pinned_prefixes(&self, members: Option<&BTreeMap<RequestId, Member>>) {
        self.pinned_prefixes.borrow_mut().held = self.held_entries(members);
    }

    /// Whether `peer` is a live, prefix-compatible producer still computing
    /// toward a planned branch point at `through` for `waiter`.
    fn is_prefix_producer(&self, waiter: &Generation, peer: &Request, through: usize) -> bool {
        peer.record
            .prefix
            .as_ref()
            .is_some_and(|prefix| prefix.branches.contains(&through))
            && PrefixPath::of(waiter)
                .shared_with_prompt_of(PrefixPath::of(peer.state.generation()))
                >= through
            && computes_toward(&peer.state, through, |generation| {
                self.prefix_cache
                    .borrow()
                    .deepest(PrefixPath::of(generation), generation.resume_bound())
            })
    }

    fn status(&self, request: &Request) -> Status {
        let generation = request.state.generation();
        if let Some(finish) = generation.finish_reason() {
            if !owes_reconciliation(&request.record, generation) {
                return Status::Terminal(finish);
            }
        }
        match request.state.wait() {
            Some(_) if self.waits_on_memory(request) => return Status::MemoryBlocked,
            // Behind another request's chain it waits on no memory: it runs
            // once the chain ends.
            Some(Wait { on: WaitsOn::Chain, .. }) => {}
            Some(_) => return Status::Preempted,
            None => {}
        }
        match &request.state {
            State::Between(_, Stage::AwaitingCredit) => Status::OutputBlocked,
            State::Between(_, Stage::NonResident(_)) if request.record.preemption_debt > 0 => {
                Status::Preempted
            }
            _ => Status::Runnable,
        }
    }

    fn publication_sender<'a>(
        &'a mut self,
        request: RequestId,
        pipeline: &'a mut Pipeline<F>,
    ) -> Option<&'a mut PublicationSender> {
        if let Pipeline::InFlight(round, _) = pipeline {
            if let Some(member) = round.members.get_mut(&request) {
                return member.record.publication.as_mut().map(|publication| &mut publication.sender);
            }
        }
        self.requests
            .get_mut(&request)
            .and_then(|request| request.record.publication.as_mut().map(|publication| &mut publication.sender))
    }

    /// A credit wake sends a request waiting on credit back to selection,
    /// whatever the ring holds now: its next reservation either fits or,
    /// refused, re-arms the queue's next wake.
    fn output_credit(&mut self, id: RequestId, wake: PublicationWake, pipeline: &mut Pipeline<F>) {
        if let Some(sender) = self.publication_sender(id, pipeline) {
            sender.process_output_credit(wake);
        }
        if let Some(request) = self.requests.get_mut(&id) {
            if let State::Between(_, stage @ Stage::AwaitingCredit) = &mut request.state {
                *stage = Stage::Ready;
            }
        }
    }

    /// Terminate a request outside the pipeline, and retire it once nothing
    /// remains for its host.
    fn terminate_request(&mut self, id: RequestId, release: bool) {
        let Some(Request { mut record, state }) = self.requests.remove(&id) else {
            return;
        };
        let mut generation = state.terminate(true);
        generation.discard_output();
        if release {
            record.release_publication();
        } else if let Some(publication) = &mut record.publication {
            publication.clear_pending();
        }
        self.requests.insert(
            id,
            Request {
                record,
                state: State::Between(generation, Stage::Ready),
            },
        );
        self.epoch.advance();
    }

    /// Terminate every live request with `error`, delivering each host its
    /// outcome now.
    fn terminalize_all(
        &mut self,
        error: RequestError,
        members: Option<&mut BTreeMap<RequestId, Member>>,
    ) {
        let terminate = |record: &mut Record, generation: &mut Generation| {
            if generation.finish_reason().is_none() {
                generation.fail();
                record.error.get_or_insert_with(|| error.clone());
            }
            // Only output already accepted by the queue precedes a terminal
            // outcome. Unpublished generation output is not promoted by a
            // second, unbounded failure delivery channel.
            if let Some(publication) = record.publication.take() {
                generation.discard_output();
                match generation.finish_reason() {
                    Some(FinishReason::Failed) | None => {
                        publication.sender.fail(record.error.clone().unwrap_or_else(|| error.clone()));
                    }
                    Some(finish) => publication.sender.complete(
                        finish,
                        generation.detailed_usage(),
                        generation.method_identity().to_owned(),
                        record.clock.timings(Instant::now()),
                    ),
                }
            }
        };
        let ids = self.requests.keys().copied().collect::<Vec<_>>();
        for id in ids {
            let Request { mut record, state } = self.requests.remove(&id).expect("listed request");
            let mut generation = match state {
                State::Between(generation, _) => generation,
                State::Parked(round, ..) => round.fail(),
            };
            terminate(&mut record, &mut generation);
            self.requests.insert(
                id,
                Request {
                    record,
                    state: State::Between(generation, Stage::Ready),
                },
            );
        }
        if let Some(members) = members {
            let ids = members.keys().copied().collect::<Vec<_>>();
            for id in ids {
                let Member { mut record, state } = members.remove(&id).expect("listed member");
                let mut generation = match state {
                    Membership::Generation(generation) => generation,
                    Membership::Started(round) => round.fail(),
                };
                terminate(&mut record, &mut generation);
                members.insert(
                    id,
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                );
            }
        }
    }

    fn drive(&mut self, mut pipeline: Pipeline<F>, now: u64) -> Result<(Pipeline<F>, Ran), Fatal> {
        self.time(now).map_err(|error| (None, error))?;
        let mut unload = false;
        // A flight submitted by this run is reconciled by a later one, even
        // when the device completed it during submission (CPU): its
        // completion event returns the worker here only after it has applied
        // the controls and events that arrived during the flight.
        let mut submitted = false;
        let mut deferred_boundary = false;
        loop {
            pipeline = match pipeline {
                Pipeline::InFlight(round, mut active) => {
                    if submitted || !active.flight.completion().is_complete() {
                        // A routine flight-boundary memory probe runs here in
                        // the shadow of the submitted GPU flight rather than
                        // stalling the next submission on the critical path.
                        let boundary = std::mem::take(&mut deferred_boundary);
                        // The round's members end with a fatal error, not
                        // dropped with the round.
                        if let Err(error) = self.step(None, boundary) {
                            return Err((Some(round.members), error));
                        }
                        unload |= std::mem::take(&mut self.unloaded);
                        if let Some(trace) = &mut self.pre_submit {
                            trace.drive_exits += 1;
                        }
                        let ran = match self.ran(true, unload) {
                            Ok(ran) => ran,
                            Err(error) => return Err((Some(round.members), error)),
                        };
                        return Ok((Pipeline::InFlight(round, active), ran));
                    }
                    // Reconciling runs in-memory boundary bookkeeping and
                    // submits the round's next flight; routine OS/driver reads
                    // run in the shadow of that flight above.
                    submitted = true;
                    self.reconcile(round, active, &mut deferred_boundary)?
                }
                Pipeline::Idle(mut bindings) => {
                    let t_step = self.pre_submit.is_some().then(Instant::now);
                    self.step(Some(&mut bindings), false).map_err(|error| (None, error))?;
                    if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_step) {
                        trace.step_idle += t.elapsed();
                    }
                    unload |= std::mem::take(&mut self.unloaded);
                    // Unloading terminated every request: nothing is left to
                    // select, and observing again would decide it again.
                    if unload {
                        self.publish_ready().map_err(|error| (None, error))?;
                        return Ok((
                            Pipeline::Idle(bindings),
                            self.ran(false, true).map_err(|error| (None, error))?,
                        ));
                    }
                    self.expire_solo_memory_waits();
                    let t_pub = self.pre_submit.is_some().then(Instant::now);
                    self.publish_ready().map_err(|error| (None, error))?;
                    if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_pub) {
                        trace.publish_ready += t.elapsed();
                    }
                    let t_sel = self.pre_submit.is_some().then(Instant::now);
                    let selected = self.select(&mut bindings)?;
                    if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_sel) {
                        trace.select += t.elapsed();
                    }
                    match selected {
                        Selected::Round(round) => {
                            submitted = true;
                            self.advance(round, bindings)?
                        }
                        Selected::Retry => Pipeline::Idle(bindings),
                        Selected::Empty => {
                            let had_admission_wait = self.memory.admission_waits;
                            let holdings_changed_under_wait = had_admission_wait
                                && self.memory.last_read_holdings
                                    != Some(self.domain.byte_holdings_generation());
                            let boundary = std::mem::take(&mut deferred_boundary)
                                || holdings_changed_under_wait;
                            let idle_drafter_check = self.requests.is_empty()
                                && (self.last_adaptive_yield_signal.is_some()
                                    || self.domain.drafter_is_runtime_yielded());
                            if boundary || idle_drafter_check {
                                self.step(Some(&mut bindings), boundary)
                                    .map_err(|error| (None, error))?;
                                unload |= std::mem::take(&mut self.unloaded);
                                if unload {
                                    self.publish_ready().map_err(|error| (None, error))?;
                                    return Ok((
                                        Pipeline::Idle(bindings),
                                        self.ran(false, true).map_err(|error| (None, error))?,
                                    ));
                                }
                                // If retiring a finished request or settling yields
                                // just cleared `admission_waits`, re-enter selection
                                // immediately so waiting requests launch without
                                // waiting for a timer tick.
                                if had_admission_wait
                                    && !self.memory.admission_waits
                                    && !self.requests.is_empty()
                                {
                                    pipeline = Pipeline::Idle(bindings);
                                    continue;
                                }
                            }
                            // Waiting for work is no launch's service.
                            self.domain.host_idle();
                            self.pre_submit = None;
                            let ran = self.ran(false, unload).map_err(|error| (None, error))?;
                            if ran.reread == Reread::Settled {
                                self.memory.reading.mark_settled(self.domain.readings_generation());
                            }
                            return Ok((Pipeline::Idle(bindings), ran));
                        }
                    }
                }
            };
        }
    }

    /// The memory step at an event ([`MemoryStep::observe`]), `boundary`
    /// where it is a flight's: the timed reading it leaves kept for the
    /// run's end ([`Self::ran`]); an unload is the host's
    /// ([`MemoryHost::unload`]).
    fn step(&mut self, bindings: Option<&mut StateBindings>, boundary: bool) -> Result<(), RequestError> {
        let observed = self.observe(bindings, boundary)?;
        if observed.reread != Reread::Unread {
            self.reread = observed.reread;
        }
        Ok(())
    }

    /// What the run came to. A flight in progress, or an unload, owes no
    /// timed reading (`Reread::Settled`, clearing `worker_rereading`);
    /// otherwise the last step that read memory this run sets it, and when
    /// the worker has no live scheduled timer (`!worker_rereading` — e.g.
    /// right after transitioning `InFlight -> Idle` within the steady-state
    /// read interval, or after `Event::Reread` hit `MemoryReading::Beside`)
    /// or `reclaim_pending` / `reading.is_owed()` / `admission_waits` stands,
    /// `ran` re-derives the standing `Reread` so the worker never parks
    /// unwakeable on the condvar (#660).
    fn ran(&mut self, in_flight: bool, unload: bool) -> Result<Ran, RequestError> {
        let reread = std::mem::replace(&mut self.reread, Reread::Unread);
        let short_retry = || Reread::Stands {
            cost: PENDING_RETRY_MIN_REREAD,
            changed: true,
            ceiling: Some(PENDING_RETRY_MAX_REREAD),
        };
        let reread = if in_flight || unload {
            Reread::Settled
        } else {
            let needs_short_retry = self.memory.reclaim_pending || self.memory.reading.is_owed();
            let base = match reread {
                Reread::Stands { .. } | Reread::After(_) => reread,
                Reread::Settled if needs_short_retry => short_retry(),
                Reread::Settled if self.memory.admission_waits => {
                    self.standing_reread(ACTIVE_MIN_REREAD, false)?
                }
                Reread::Settled => Reread::Settled,
                Reread::Unread if needs_short_retry => short_retry(),
                Reread::Unread if !self.memory.worker_rereading => {
                    self.standing_reread(ACTIVE_MIN_REREAD, false)?
                }
                Reread::Unread => Reread::Unread,
            };
            // While any request is parked on a solo `WaitsOn::Memory` wait
            // without a progressing peer, cap the reread deadline so the
            // worker wakes promptly on recovery or at `SOLO_MEMORY_WAIT_TIMEOUT`
            // instead of backing off indefinitely (#698).
            match self.solo_memory_wait_remaining() {
                Some(remaining) => {
                    let bound = remaining.max(Duration::from_millis(1)).min(ACTIVE_MAX_REREAD);
                    match base {
                        Reread::Stands { cost, changed, ceiling } => Reread::Stands {
                            cost: cost.min(bound),
                            changed,
                            ceiling: Some(ceiling.map_or(bound, |c| c.min(bound))),
                        },
                        Reread::After(delay) => Reread::After(delay.min(bound)),
                        Reread::Settled | Reread::Unread => Reread::After(bound),
                    }
                }
                None => base,
            }
        };
        match reread {
            Reread::Stands { .. } | Reread::After(_) => self.memory.worker_rereading = true,
            Reread::Settled => self.memory.worker_rereading = false,
            Reread::Unread => {}
        }
        Ok(Ran { in_flight, unload, reread })
    }
}

/// What one memory step came to: whether the model unloaded, and the timed
/// reading it leaves ([`Reread`]).
struct Observed {
    unload: bool,
    reread: Reread,
}

/// The owner's memory between flights, on what a host gives it
/// ([`MemoryHost`]): every host takes these, and none has its own.
trait MemoryStep: MemoryHost + Sized {
    /// The memory step at an event: `boundary` where it is a flight's
    /// boundary, `bindings` there where no flight holds them. Returns
    /// whether the model unloaded, after terminating every request, and
    /// the timed reading the step leaves. This is the owner's own work,
    /// which serves no request: no launch is charged the time it takes
    /// (`ExecutorDomain::owner_worked`).
    fn observe(&mut self, bindings: Option<&mut StateBindings>, boundary: bool) -> Result<Observed, RequestError> {
        let began = std::time::Instant::now();
        let observed = self.observe_memory(bindings, boundary);
        let elapsed = began.elapsed();
        if boundary {
            self.domain().boundary_owner_worked(elapsed);
        } else {
            self.domain().owner_worked(elapsed);
        }
        observed
    }

    /// The OS is read only at events (design §4.8), never at every run of
    /// the owner: a flight's boundary, the completion of a change of ours
    /// (a measured load priced, a bank resize or a slot release finished),
    /// an OS pressure event, and a reading owed (the load's first, the
    /// worker's timed one, one a change beside deferred). The reading
    /// (`ExecutorDomain::read_memory`) never reads our own change as another
    /// program's, and a real shortage is answered once per reading, in its
    /// order (spec §4.5), each step only where the one before did not meet
    /// it:
    /// 1. cache yields in rank order at once (taken by the reading); each
    ///    holder frees what was taken of it here, and the bank follows its
    ///    target, derived from the ledgers afresh;
    /// 2. new work waits while the bank sits at its floor;
    /// 3. the named sequences are preempted, the lowest value first;
    /// 4. the model unloads, only on a shortage that holds across readings
    ///    spanning the store's lag with no change of ours pending.
    ///
    /// Where no flight holds the bindings, what claims took of the cache is
    /// freed and the bank follows its target at every step: neither reads
    /// the OS.
    fn observe_memory(&mut self, mut bindings: Option<&mut StateBindings>, boundary: bool) -> Result<Observed, RequestError> {
        // A cut of the expert bank a chain's encoding began beside its
        // running steps (`ExecutorDomain::take_running_release`) is a shrink
        // this owner holds as begun: the advance that finishes it reports
        // it as any.
        if let Some(tier) = self.domain().take_running_release() {
            let held = self.domain().held_bytes_of(tier);
            let reading = self.domain().sizing_terms(tier);
            self.begin_resize(tier, BankBegunFor::Shrink, held, reading)?;
        }
        // Own changes that complete here: newly stored costs price the load
        // first, so every decision past it is made on them; the expert
        // bank's and the graph slots' releases advance. The cache and each
        // sequence's state are valued afresh.
        let mut completed = false;
        if let Some(bindings) = bindings.as_deref_mut() {
            // A refusal (the device would not take the tier copy's grid) is a device
            // fault the load ends on, the experts still priced as before.
            if let Some(measures) = self.memory().measures.take() {
                self.domain().measure_load(measures, bindings).map_err(classify_domain_error)?;
                completed = true;
            }
            completed |= self.domain().advance_expert_rehome().map_err(classify_domain_error)?;
            completed |= self.advance_expert_bank()?;
            completed |= self.advance_slot_release();
            let prefix = self.prefix_value();
            self.domain().value_cache(prefix).map_err(classify_domain_error)?;
            self.domain().value_state().map_err(classify_domain_error)?;
        }
        let pressured = self.domain().take_pressure();
        if pressured {
            self.domain().stop_expert_rehome();
        }
        let readings_generation = self.domain().readings_generation();
        let (owed, after_idle) = self.memory().reading.begin_step(pressured, readings_generation);
        let read = match boundary || completed || owed || pressured {
            false => None,
            true => {
                let evictable = self.evictable();
                let reading = self
                    .domain()
                    .read_memory_at_boundary(bindings.as_deref_mut(), after_idle, &evictable)
                    .map_err(classify_domain_error)?;
                match reading {
                    MemoryReading::Read(read) => {
                        let holdings = self.domain().byte_holdings_generation();
                        self.memory().reading.on_read();
                        self.memory().last_read_holdings = Some(holdings);
                        self.memory().last_read_at = Some(Instant::now());
                        Some(read)
                    }
                    // A change off this thread stood beside the sample: its
                    // completion wakes the owner, whose step reads then.
                    MemoryReading::Beside => {
                        self.memory().reading.owe();
                        None
                    }
                }
            }
        };
        if let Some(bindings) = bindings {
            let holdings_before = self.domain().byte_holdings_generation();
            self.evaluate_runtime_drafter_yield(bindings)?;
            self.follow_yields(bindings)?;
            // Re-value caches after `read_memory()` or yield/drafter changes so
            // `follow_cache_targets()` (`reclaim_over_bank_ceiling` and
            // `next_bank_move`) always sees fresh `bank_marginal_*` and `Prefix`
            // valuations matching the post-reading ledger state.
            if read.is_some() || self.domain().byte_holdings_generation() != holdings_before {
                let prefix = self.prefix_value();
                self.domain().value_cache(prefix).map_err(classify_domain_error)?;
            }
            let sizing = [BankTier::Bank, BankTier::Host].map(|tier| self.domain().sizing_terms(tier));
            // `follow_cache_targets` runs only here (in `between_flights`) for
            // external `HostRam` pressure and bank growth targets — never to
            // make room for claims, which reclaim synchronously inside
            // `Ledger::admit_or_reclaim`. Both paths reach the same bank shrink
            // release (`ExpertBank::release_evicted`).
            self.follow_cache_targets(bindings, sizing)?;
            self.sync_drafter_yielded();
        }
        let Some(read) = read else {
            return Ok(Observed { unload: false, reread: Reread::Unread });
        };
        let response = read.response.unwrap_or_default();
        if response.unload {
            self.unload();
            return Ok(Observed { unload: true, reread: Reread::Settled });
        }
        // Each store's relief plan already shed its cache in `read_memory`;
        // a request two stores' plans name is evicted once.
        let preempt: BTreeSet<_> = response.preempt.into_iter().collect();
        let preempted = !preempt.is_empty();
        if preempted {
            let preempt = preempt.into_iter().collect::<Vec<_>>();
            tracing::info!(requests = ?preempt, "a real memory shortage preempts the requests worth least");
            self.preempt(&preempt)?;
        }
        // New work waits while a shortage holds the bank at its floor; the
        // reading that finds none lets it retry.
        let waited = std::mem::replace(&mut self.memory().admission_waits, response.admission_waits);
        if waited && !response.admission_waits {
            self.advance_epoch();
        }
        // The reading changed something where its response moved what we
        // hold (the ledgers' generation past the reading's own), or
        // preempted, or let new work in or held it back.
        let changed = preempted
            || waited != response.admission_waits
            || self.domain().memory_generation() != read.generation;
        let reread = self.standing_reread(read.cost, changed)?;
        Ok(Observed { unload: false, reread })
    }

    /// Derive the idle timed-reread schedule from the current memory standing.
    /// While `admission_waits` holds new work back, the standing is always at
    /// least `Active` even if preemption or cache shedding just relieved the
    /// shortage, because only a subsequent reading clears `admission_waits`
    /// (#660).
    fn standing_reread(&mut self, cost: Duration, changed: bool) -> Result<Reread, RequestError> {
        let standing = if self.memory().admission_waits {
            perchcore_executor::MemoryStanding::Active
        } else {
            self.domain().memory_standing().map_err(classify_domain_error)?
        };
        Ok(match standing {
            perchcore_executor::MemoryStanding::Active => Reread::Stands {
                cost: cost.max(ACTIVE_MIN_REREAD),
                changed,
                ceiling: self
                    .domain()
                    .others_interval()
                    .map(|interval| interval.clamp(ACTIVE_MIN_REREAD, ACTIVE_MAX_REREAD)),
            },
            perchcore_executor::MemoryStanding::Opportunity => Reread::Stands {
                cost: OPPORTUNITY_REREAD,
                changed: false,
                ceiling: Some(OPPORTUNITY_REREAD),
            },
            perchcore_executor::MemoryStanding::Settled => Reread::Settled,
        })
    }

    /// A resize of `tier`'s storage begun for `cause`, `held` the bytes the
    /// process held as it began: held as begun with the reading its target
    /// was derived from and the terms that moved since the store's last.
    fn begin_resize(
        &mut self,
        tier: BankTier,
        cause: BankBegunFor,
        held: u64,
        reading: perchcore_executor::SizingTerms,
    ) -> Result<(), RequestError> {
        let origin = ResizeOrigin::from_previous(
            self.memory().tiers[tier.index()].sized.replace(reading.clone()),
            &reading,
        );
        let begun = BankBegun { held, cause, reading, origin };
        self.memory().bank_begun(tier, begun).map_err(invariant("expert bank"))
    }

    /// Follow the expert bank's derived target
    /// (`ExecutorDomain::follow_cache_targets`): called only from `observe`
    /// (`between_flights`) for external `HostRam` pressure and bank growth
    /// targets, never for claims (which reclaim synchronously through
    /// `Ledger::admit_or_reclaim`); both shrink paths reach the same bank
    /// shrink release (`ExpertBank::release_evicted`). A resize it begins is
    /// held as begun, a growth as one and a shrink as the target's. One
    /// deferred or running is followed again at the next boundary, which
    /// derives afresh.
    fn follow_cache_targets(
        &mut self,
        bindings: &mut StateBindings,
        sizing: [perchcore_executor::SizingTerms; 2],
    ) -> Result<bool, RequestError> {
        self.sync_pinned_prefixes();
        let [before_bank, before_host] =
            [BankTier::Bank, BankTier::Host].map(|tier| self.domain().held_bytes_of(tier));
        let (wake, slot_wake) = (self.completion(), self.completion());
        let followed = self.domain().follow_cache_targets(bindings, wake, slot_wake).map_err(classify_domain_error)?;
        let (tier, cause) = match followed {
            Followed::Grew(BankStep::Begun(tier)) => (tier, BankBegunFor::Growth),
            Followed::Shrank(BankStep::Begun(tier)) => (tier, BankBegunFor::Shrink),
            Followed::Shrank(BankStep::Running | BankStep::Deferred) => return Ok(true),
            Followed::Holds | Followed::Grew(_) | Followed::Shrank(BankStep::AtLimit) => return Ok(false),
        };
        let [bank, host] = sizing;
        let (before, reading) = match tier {
            BankTier::Bank => (before_bank, bank),
            BankTier::Host => (before_host, host),
        };
        self.begin_resize(tier, cause, before, reading)?;
        Ok(cause == BankBegunFor::Shrink)
    }

    /// Free what the ledger took of the load's non-bank cache, as its holders
    /// do: the domain's own kinds at once (`ExecutorDomain::release_yielded`)
    /// and the retained prefixes worth least while their cache is owed
    /// ([`MemoryHost::evict_owed_prefixes`]). The expert bank reclaims
    /// synchronously inside `Ledger::admit_or_reclaim` before any claim is
    /// handed out, never asynchronously on yield; `follow_cache_targets` runs
    /// only in `observe` (`between_flights`) for external `HostRam` pressure
    /// and bank growth.
    fn follow_yields(&mut self, bindings: &mut StateBindings) -> Result<Yielded, RequestError> {
        let (before, started, wake) = (self.domain().held_bytes(), std::time::Instant::now(), self.completion());
        let evicted = self.evict_owed_prefixes();
        let yielded = combine_yielded(evicted, self.domain().release_yielded(bindings, wake).map_err(classify_domain_error)?);
        if let Yielded::Released { released, returned } = yielded {
            tracing::info!(
                micros = started.elapsed().as_micros() as u64,
                held_before = before,
                held_after = self.domain().held_bytes(),
                state_released = released,
                state_returned = returned,
                "memory released: the cache the ledger took"
            );
            self.advance_epoch();
        }
        Ok(yielded)
    }

    /// At a flight boundary, finish the state pool's async release and the
    /// idle graph slots' release off the submitting thread
    /// (`ExecutorDomain::advance_state_pool_release`,
    /// `ExecutorDomain::advance_slot_release`). Either freed memory, so what
    /// waited on memory may retry. Whether one finished.
    fn advance_slot_release(&mut self) -> bool {
        let pool_released = self.domain().advance_state_pool_release();
        let slots = self.domain().advance_slot_release();
        if let Some(released) = slots {
            tracing::info!(
                slots = released.slots,
                released = released.bytes,
                release_micros = released.released.duration_since(released.began).as_micros() as u64,
                held_after = self.domain().held_bytes(),
                "graph slots released"
            );
        }
        if pool_released || slots.is_some() {
            self.advance_epoch();
            true
        } else {
            false
        }
    }

    /// At a flight boundary, advance the expert bank's resize
    /// (`ExecutorDomain::advance_expert_bank`). A finished one is recorded as
    /// a release is (a shrink as memory released, a growth as memory
    /// grown): how long it held this thread, the bank's slots after it,
    /// what the process held when it began and now, and the reading it
    /// began on with the terms of it that moved. A finished shrink freed
    /// memory: what waited on memory may retry. Whether one finished.
    fn advance_expert_bank(&mut self) -> Result<bool, RequestError> {
        let wake = self.completion();
        let Some((finished, held)) = self.domain().advance_expert_bank(wake).map_err(classify_domain_error)? else {
            return Ok(false);
        };
        let tier = self.domain().expert_holding_storage(finished.holding()).map_err(classify_domain_error)?;
        let after = self.domain().held_bytes_of(tier);
        let BankBegun { held: before, cause, reading, origin } = self.memory().tiers[tier.index()]
            .began
            .take()
            .ok_or_else(|| invariant("expert bank")(format!("a {tier:?} resize finished that never began")))?;
        let at_unix_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|error| invariant("expert bank")(format!("the clock is before the Unix epoch: {error}")))?
            .as_millis() as u64;
        let resized = |from, to| cause.finished(from, to, at_unix_ms).map_err(invariant("expert bank"));
        // A finished resize has held this thread for a measured time, by
        // source: the call that began it, the boundaries' advances while it
        // ran, and the decisions that began nothing meanwhile.
        let micros = (held.total() * 1e6) as u64;
        let begun_micros = (held.begun * 1e6) as u64;
        let (advances, advance_micros) = (held.advances.count, (held.advances.seconds * 1e6) as u64);
        let (decisions, decision_micros) = (held.decisions.count, (held.decisions.seconds * 1e6) as u64);
        // Each step of the resize, in microseconds: those on this thread, and
        // how long before now the others happened, so a decode stall around
        // it is placed on the decode's timeline.
        let now = std::time::Instant::now();
        let before_now = |at: std::time::Instant| now.duration_since(at).as_micros() as u64;
        // The reading the resize began on: its store, its generation (as
        // its `memory read` record states it), how long before now it was
        // taken, its terms, the generation of the reading the store's last
        // resize began on (none for its first, whose term is `load`), the
        // terms that moved between the two, and the one whose change set
        // the target.
        let (before_generation, term, moved) = (origin.before_generation(), origin.term(), origin.moved());
        let read_before = before_now(reading.read_at);
        let (store, figures) = (reading.store, reading.figures);
        let reading = reading.reading;
        match finished {
            BankResized::Shrunk { holding, from, to, released, returned, times } => {
                self.domain().record_expert_resize(holding, resized(from, to)?);
                tracing::info!(
                    micros,
                    begun_micros,
                    advances,
                    advance_micros,
                    decisions,
                    decision_micros,
                    bank_slots = self.domain().expert_bank_slots(),
                    ?holding,
                    from,
                    to,
                    released,
                    returned,
                    held_before = before,
                    held_after = after,
                    store = ?store,
                    reading,
                    before_generation,
                    term,
                    read_before,
                    figures = ?figures,
                    moved = ?moved,
                    deciding_micros = times.decided.duration_since(held.started).as_micros() as u64,
                    queued_micros = times.queued.as_micros() as u64,
                    planned_micros = times.planned.as_micros() as u64,
                    plan_picked_micros = times.trips[0].picked.as_micros() as u64,
                    plan_served_micros = times.trips[0].served.as_micros() as u64,
                    commit_picked_micros = times.trips[1].picked.as_micros() as u64,
                    commit_served_micros = times.trips[1].served.as_micros() as u64,
                    decided_before = before_now(times.decided),
                    prepared_before = before_now(times.prepared),
                    installed_before = before_now(times.installed),
                    released_before = before_now(times.released),
                    "memory released"
                );
                self.advance_epoch();
            }
            // A growth's `prepared` is when its first slot joined and
            // `installed` its last (`ResizeTimes`).
            BankResized::Grown { holding, from, to, grown, refused, times } => {
                self.domain().record_expert_resize(holding, resized(from, to)?);
                tracing::info!(
                    micros,
                    begun_micros,
                    advances,
                    advance_micros,
                    decisions,
                    decision_micros,
                    bank_slots = self.domain().expert_bank_slots(),
                    ?holding,
                    from,
                    to,
                    grown,
                    refused = refused.as_ref().map(ToString::to_string),
                    held_before = before,
                    held_after = after,
                    store = ?store,
                    reading,
                    before_generation,
                    term,
                    read_before,
                    figures = ?figures,
                    moved = ?moved,
                    decided_before = before_now(times.decided),
                    prepared_before = before_now(times.prepared),
                    installed_before = before_now(times.installed),
                    released_before = before_now(times.released),
                    "memory grown"
                )
            }
            // Nothing changed: no resize of the holding is recorded.
            BankResized::Stopped { holding, at, .. } => {
                tracing::info!(?holding, at, store = ?store, reading, term, read_before, figures = ?figures, moved = ?moved, "the expert bank's growth stopped before its first slot")
            }
            // Only a growth needs memory: a shrink's refusal broke the bank,
            // which reports it as an invariant violation instead.
            BankResized::GrowthRefused { holding, at, refusal } => {
                if cause != BankBegunFor::Growth {
                    return Err(invariant("expert bank")(format!("a shrink of {holding:?} reported a refusal: {refusal}")));
                }
                tracing::warn!(?holding, at, %refusal, store = ?store, reading, term, read_before, figures = ?figures, moved = ?moved, "the expert bank's storage refused a growth")
            }
        }
        Ok(true)
    }

    /// The one path a claim short of memory takes, from its `first` try,
    /// trying again by `attempt`: first free the cache the ledger took for
    /// claims already admitted ([`MemoryStep::follow_yields`]); where that
    /// frees nothing, ask the device's ledger for relief that covers what
    /// the claim lacks, taking cache, and where `preempting`, the requests
    /// that can be evicted now (`Ledger::plan_relief`), and carry it out
    /// whole: its cache yields and its requests are evicted
    /// ([`MemoryHost::preempt`]). Where no relief covers it, nothing yields. Each
    /// that freed anything tries again; one that
    /// frees memory only later (a round's end, slots releasing off this
    /// thread, the expert bank's shrink) leaves the claim pending, and the
    /// caller decides from there whether it waits or fails. Pending is
    /// only ever a change under way, whose end advances the epoch.
    fn relieve<T>(
        &mut self,
        bindings: &mut StateBindings,
        first: Result<T, DomainError>,
        preempting: bool,
        attempt: impl FnMut(&mut Self, &mut StateBindings) -> Result<Result<T, DomainError>, RequestError>,
    ) -> Result<Relieved<T>, RequestError> {
        self.relieve_excluding(bindings, first, preempting, |_| &[], attempt)
    }

    /// One capacity-relief pass for `capacity`, shared by [`Self::relieve_excluding`]
    /// and mid-submit capacity recovery in [`Owner::advance`]. Capacity relief
    /// (prefix eviction, ledger reclaim, bank shrink, preemption) is non-steady-state
    /// memory management work and is excluded from the next launch's host/verify turn.
    fn relieve_capacity_step(
        &mut self,
        bindings: &mut StateBindings,
        capacity: &perchcore_executor::CapacityError,
        preempting: bool,
        excluded: impl FnMut(&Self) -> &'static [CacheKind],
        exhausted: &mut BTreeSet<perchcore_executor::memory::ledger::EntryId>,
    ) -> Result<ReliefStep, RequestError> {
        let began = Instant::now();
        let result = self.relieve_capacity_step_inner(bindings, capacity, preempting, excluded, exhausted);
        self.domain().owner_worked(began.elapsed());
        result
    }

    fn relieve_capacity_step_inner(
        &mut self,
        bindings: &mut StateBindings,
        capacity: &perchcore_executor::CapacityError,
        preempting: bool,
        mut excluded: impl FnMut(&Self) -> &'static [CacheKind],
        exhausted: &mut BTreeSet<perchcore_executor::memory::ledger::EntryId>,
    ) -> Result<ReliefStep, RequestError> {
        let mut any_pending = false;
        loop {
            match self.follow_yields(bindings)? {
                Yielded::Released { .. } => return Ok(ReliefStep::Retry),
                Yielded::Pending => return Ok(ReliefStep::Pending),
                Yielded::Nothing => {}
            }
            if matches!(capacity.resource, ResourceKind::StateRows | ResourceKind::RecurrentBanks) {
                // `StateStore` row/bank capacity is not tracked by
                // the byte ledger (`plan_relief_excluding` returns
                // `None`). Evict retained prefixes (including spared
                // conversation checkpoints) directly so idle cached
                // prefixes never refuse a live request for rows or
                // recurrent banks.
                return if self.evict_one_prefix() {
                    self.advance_epoch();
                    Ok(ReliefStep::Retry)
                } else {
                    Ok(ReliefStep::Exhausted)
                };
            }
            let lacks = capacity.lacks();
            debug_assert!(lacks > 0, "CapacityError::lacks must be positive");
            let evictable = self.evictable();
            let excluded_kinds = excluded(self);
            let allow = match preempting {
                true if !excluded_kinds.is_empty() => Relief::CacheAndRequestsExcluding {
                    requests: &evictable,
                    excluded: excluded_kinds,
                },
                true => Relief::CacheAndRequests(&evictable),
                false if !excluded_kinds.is_empty() => Relief::CacheExcluding(excluded_kinds),
                false => Relief::CacheOnly,
            };
            let plan = self.domain().plan_relief_excluding(capacity.resource, lacks, allow, exhausted);
            // Before executing a device-memory relief plan that would detach
            // warm `IdleClass` (`CacheKind::GraphSlots`), evict retained KV
            // `CacheKind::Prefix`, preempt live requests, or exhaust cache,
            // yield any resident runtime-yieldable optional drafter first.
            if matches!(capacity.resource, ResourceKind::DeviceMemory | ResourceKind::RequestState)
                && self.domain().drafter_is_runtime_yieldable()
                && plan.as_ref().is_none_or(|p| p.yields_graph_slots_or_prefix() || !p.preempt().is_empty())
            {
                let freed = self
                    .domain()
                    .yield_drafter_under_pressure(bindings, "capacity relief")
                    .map_err(classify_domain_error)?;
                if freed > 0 {
                    self.sync_drafter_yielded();
                    self.advance_epoch();
                    return Ok(ReliefStep::Retry);
                }
            }
            let Some(plan) = plan else {
                if any_pending {
                    self.memory().reclaim_pending = true;
                    return Ok(ReliefStep::Pending);
                }
                return Ok(ReliefStep::Exhausted);
            };
            self.sync_pinned_prefixes();
            let owed = self.domain().execute_relief(plan);
            any_pending |= owed.pending;
            let newly_exhausted = owed.exhausted.iter().fold(false, |any, &id| exhausted.insert(id) || any);
            if !owed.preempt.is_empty() {
                self.preempt(&owed.preempt)?;
            }
            // Retry when physical memory was freed synchronously
            // (reclaimed cache or preempted requests) or by
            // `follow_yields`. If a backed reclaimer reported `Pending`
            // (busy with a flight/gap), wait via `ReliefStep::Pending`
            // rather than falsely exhausting relief (#620). If only
            // logical/deferred cache was drained from the ledger without
            // freeing physical memory, or a reclaimer reported `AtFloor`,
            // loop to plan relief from the remaining cache tiers (e.g.
            // `CacheKind::Bank`) before giving up.
            match self.follow_yields(bindings)? {
                Yielded::Released { .. } => return Ok(ReliefStep::Retry),
                Yielded::Pending => return Ok(ReliefStep::Pending),
                Yielded::Nothing => match owed.reclaimed > 0 || !owed.preempt.is_empty() {
                    true => return Ok(ReliefStep::Retry),
                    false if owed.yielded > 0 || newly_exhausted => continue,
                    false if any_pending => {
                        self.memory().reclaim_pending = true;
                        return Ok(ReliefStep::Pending);
                    }
                    false => return Ok(ReliefStep::Exhausted),
                },
            }
        }
    }

    fn relieve_excluding<T>(
        &mut self,
        bindings: &mut StateBindings,
        first: Result<T, DomainError>,
        preempting: bool,
        mut excluded: impl FnMut(&Self) -> &'static [CacheKind],
        mut attempt: impl FnMut(&mut Self, &mut StateBindings) -> Result<Result<T, DomainError>, RequestError>,
    ) -> Result<Relieved<T>, RequestError> {
        let mut current = first;
        let mut exhausted: BTreeSet<perchcore_executor::memory::ledger::EntryId> = BTreeSet::new();
        loop {
            let step = match &current {
                Err(DomainError::Capacity(capacity)) => {
                    self.relieve_capacity_step(bindings, capacity, preempting, &mut excluded, &mut exhausted)?
                }
                _ => ReliefStep::Exhausted,
            };
            match step {
                ReliefStep::Retry => current = attempt(self, bindings)?,
                ReliefStep::Pending => return Ok(Relieved { current, pending: true }),
                ReliefStep::Exhausted => return Ok(Relieved { current, pending: false }),
            }
        }
    }
}

impl<H: MemoryHost> MemoryStep for H {}

/// The owner's memory step at an event, `bindings` there where no flight
/// holds them: memory read now, the expert bank's running resize advanced
/// and its derived target followed, and a real shortage answered in order,
/// the model unloaded only where it persists. Whether it unloaded. The one
/// step every host runs: the owner at each of its events, and an instrument
/// that drives the domain below the scheduler at each of its own, each of
/// which is a flight's boundary.
pub fn between_flights<H: MemoryHost>(host: &mut H, bindings: Option<&mut StateBindings>) -> Result<bool, RequestError> {
    let holdings = host.domain().byte_holdings_generation();
    let boundary = host.memory().boundary_read_due(holdings, true);
    host.observe(bindings, boundary).map(|observed| observed.unload)
}

/// The one relief of a claim short of memory, for every host: from its
/// `first` try, retried by `attempt` after each release
/// ([`MemoryStep::relieve`]); where `preempting`, the host's evictable
/// requests may be preempted for it.
pub fn relieve<H: MemoryHost, T>(
    host: &mut H,
    bindings: &mut StateBindings,
    first: Result<T, DomainError>,
    preempting: bool,
    attempt: impl FnMut(&mut H, &mut StateBindings) -> Result<Result<T, DomainError>, RequestError>,
) -> Result<Relieved<T>, RequestError> {
    host.relieve(bindings, first, preempting, attempt)
}

impl<F: ProgramFamily> Service<F> {
    /// Whether `request` waits on memory to become resident: it never was,
    /// and memory is being reclaimed or its last attempt was refused for
    /// memory. Preemption is the only eviction and it counts itself
    /// (`preemption_debt`), so a non-resident request without that debt never
    /// was resident; a preempted one is not refused, mid-prefill included.
    /// Such a request is the one refused once only the model's unload could
    /// make room for it.
    fn waits_on_memory(&self, request: &Request) -> bool {
        request.record.preemption_debt == 0
            && matches!(&request.state, State::Between(_, Stage::NonResident(Some(Wait { on: WaitsOn::Memory, .. }))))
    }

    /// End the waits that have ended in place, then report the requests
    /// selection can start while keeping every record owner-held in
    /// `self.requests`.
    fn selectable_requests(&mut self) -> BTreeSet<RequestId> {
        let epoch = self.epoch;
        let awaiting = self
            .requests
            .iter()
            .filter_map(|(&id, request)| match request.state {
                State::Between(_, Stage::AwaitingPrefix { producer, through }) => {
                    Some((id, producer, through))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        for (id, producer, through) in awaiting {
            let waiter = self.requests[&id].state.generation();
            let cached = self
                .prefix_cache
                .borrow()
                .deepest(PrefixPath::of(waiter), waiter.resume_bound())
                >= through;
            if cached {
                if let State::Between(_, stage) = &mut self.requests.get_mut(&id).unwrap().state {
                    *stage = Stage::NonResident(None);
                }
                continue;
            }
            if self
                .requests
                .get(&producer)
                .is_some_and(|peer| self.is_prefix_producer(waiter, peer, through))
            {
                continue;
            }
            let replacement = self
                .requests
                .iter()
                .find(|(&peer_id, peer)| {
                    peer_id != id && self.is_prefix_producer(waiter, peer, through)
                })
                .map(|(&peer_id, _)| peer_id);
            if let State::Between(_, stage) = &mut self.requests.get_mut(&id).unwrap().state {
                *stage = match replacement {
                    Some(producer) => Stage::AwaitingPrefix { producer, through },
                    None => Stage::NonResident(None),
                };
            }
        }
        let mut selectable = BTreeSet::new();
        for (&id, request) in &mut self.requests {
            match &mut request.state {
                State::Between(_, Stage::NonResident(wait) | Stage::Pending(_, wait))
                | State::Parked(_, _, wait) => {
                    if wait.is_some_and(|wait| epoch.changed_since(wait.at)) {
                        *wait = None;
                    }
                }
                State::Between(_, Stage::Ready | Stage::AwaitingPrefix { .. } | Stage::AwaitingCredit) => {}
            }
            let ready = match &request.state {
                State::Between(generation, Stage::Ready) => {
                    generation.finish_reason().is_none()
                        || owes_reconciliation(&request.record, generation)
                }
                State::Between(_, Stage::NonResident(None) | Stage::Pending(_, None))
                | State::Parked(_, _, None) => true,
                State::Between(
                    _,
                    Stage::NonResident(Some(_))
                    | Stage::Pending(_, Some(_))
                    | Stage::AwaitingPrefix { .. }
                    | Stage::AwaitingCredit,
                )
                | State::Parked(_, _, Some(_)) => false,
            };
            if ready {
                selectable.insert(id);
            }
        }
        selectable
    }

    fn select(&mut self, bindings: &mut StateBindings) -> Result<Selected, Fatal> {
        let selectable = self.selectable_requests();
        let mut holder = self.domain.chain_holder();
        // A holder that is no longer scheduled ended mid-chain: its chain
        // concludes, its state the one its reconciled chunks reached.
        if holder.is_some_and(|holder| !selectable.contains(&holder)) {
            self.domain
                .conclude_chain()
                .map_err(|error| (None, classify_domain_error(error)))?;
            holder = None;
        }
        let operations = selectable
            .iter()
            .map(|&id| {
                let request = &self.requests[&id];
                let record = &request.record;
                let generation = request.state.generation();
                let reconciliation = owes_reconciliation(record, generation);
                let prefill = !reconciliation
                    && (!generation.is_resident()
                        || generation.resident_position() < generation.usage().prompt_tokens);
                ScheduledOperation {
                    identity: id,
                    phase: if prefill { Phase::Prefill } else { Phase::Decode },
                    active: record.service_ns > 0,
                    resident: generation.is_resident(),
                    waiting_since_ns: record.waiting_since,
                    service_ns: record.service_ns,
                    preemption_debt: record.preemption_debt,
                    // Its next chunk claims the chain's queued launch before
                    // any other round could orphan it.
                    holds_chain: holder == Some(id),
                }
            })
            .collect::<Vec<_>>();
        let selection = self
            .scheduler
            .select(&operations, self.now)
            .map_err(|error| (None, invariant("scheduler")(error)))?;
        // Idle, the stores' spare state and idle graph slots stay the
        // ledger's cache: they are freed only as it takes them
        // (`ExecutorDomain::release_yielded`), never apart from it.
        let Some(mut selection) = selection else {
            return Ok(Selected::Empty);
        };
        // A decode launch's forwards chain all or none ([`chained`]): it
        // takes the selected requests alike in this with the first, a
        // chained launch within its rows (`ExecutorDomain::chained_rows`),
        // the budget its queued pass was held to. Any other is left
        // out of the selection, uncharged, so its wait carries it ahead of
        // those the launch serves, and it leads a launch of its own kind.
        let chaining = matches!(selection.phase(), Phase::Decode)
            && selection
                .requests()
                .first()
                .is_some_and(|id| chained(&self.requests[id].state));
        let requests = selection
            .requests()
            .iter()
            .copied()
            .filter(|id| {
                !matches!(selection.phase(), Phase::Decode)
                    || chained(&self.requests[id].state) == chaining
            })
            .collect::<Vec<_>>();
        // Requests take rows from one phase-wide token budget in selection
        // order. Additional ready requests wait for the next round. For
        // prefill, cap the budget to the largest sealed prefill row bucket
        // whose 1-place `prefill_arena` fits in free + reclaimable device
        // room (preserving full `prefill_tokens()` whenever headroom suffices).
        let mut budget = match selection.phase() {
            Phase::Prefill => self
                .domain
                .fitting_prefill_rows(self.scheduler.limits().prefill_tokens()),
            Phase::Decode if chaining => self.domain.chained_rows(),
            Phase::Decode => self.scheduler.limits().decode_tokens,
        };
        // The round's vocabulary work: selected target rows and drafting
        // requests together stay within the selection bound. Every such
        // charge also takes a row from the decode budget, so only a prefill
        // round finishing more prompts than the bound meets it.
        let mut launch = Launch::new(self.scheduler.limits().selection_bound());
        // Guessed rows, where every request decodes in front passes, in the
        // form and as many and as deep as the domain grants (`FrontRows`): a
        // claim of the pass queued behind the last, or one the host builds
        // in the form and to the depth the regime prices least. Such a
        // launch reserves every request before it is priced and builds them
        // after (`Launch::build`), so it prices exactly the requests it
        // builds.
        let mut reserved = Vec::new();
        let mut attempted = 0;
        let drafter_yielded = self.domain.drafter_is_runtime_yielded();
        for id in &requests {
            self.requests[id]
                .state
                .generation()
                .observe_drafter_yielded(drafter_yielded);
        }
        if matches!(selection.phase(), Phase::Decode) {
            let prior = self
                .domain
                .streamed_verify_prior(requests.len())
                .map_err(|error| (None, classify_domain_error(error)))?;
            let partial_bank = self.domain.is_partial_expert_bank();
            let cover_reading = self.domain.expert_cover().is_some_and(|cover| cover.reading);
            let prices = self.domain.launch_prices().cloned();
            for id in &requests {
                let gen = self.requests[id].state.generation();
                // Always propagate live `cover_reading` unconditionally on every
                // decode step, decoupled from `Option<StreamedVerifyPrior>`, so
                // a transient `None` prior on a partial bank (e.g. right after
                // cover completion or a bank resize) can never freeze
                // `cover_reading = true`.
                gen.observe_cover_reading(cover_reading);
                // On a partial expert bank, `streamed_verify_prior()` temporarily
                // returns `None` right after a bank resize until the watcher
                // observes its first post-resize shadow miss. Never wipe proven
                // `target_costs` or `verify_prior` across that transient gap;
                // only clear `verify_prior` when the load is actually resident.
                if prior.is_some() || !partial_bank {
                    gen.observe_streamed_prior(prior.clone());
                }
                gen.observe_launch_prices(prices.clone());
            }
        }
        // Requests whose drafted blocks await verification share the launch
        // that verifies them: its rows go to the proposals most often right,
        // whichever request drafted them.
        let drafted = requests
            .iter()
            .filter_map(|id| Some((*id, self.requests[id].state.generation().draft_outlook()?)))
            .collect::<Vec<_>>();
        let outlooks = drafted
            .iter()
            .map(|(_, outlook)| outlook.clone())
            .collect::<Vec<_>>();
        let shares = perchcore_generation::share_rows(
            &outlooks,
            budget * drafted.len() / requests.len().max(1),
        )
        .map(|shares| {
            drafted
                .iter()
                .map(|(id, _)| *id)
                .zip(shares)
                .collect::<BTreeMap<_, _>>()
        })
        .unwrap_or_default();
        for &id in &requests {
            // A reserved round holds a row, the fewest it takes, until its
            // launch builds it.
            let remaining_rows = budget.saturating_sub(launch.rows + reserved.len());
            if remaining_rows == 0 {
                break;
            }
            let allowance = if chaining {
                // Built at its exact row and the guessed rows its launch
                // grants it (`FrontRows::grant`), within these.
                remaining_rows
            } else {
                // Share the remaining rows across requests still eligible in
                // this round. A lone request can use the whole budget, while
                // peers get compatible chunks instead of the first request
                // consuming it.
                shares
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| remaining_rows.div_ceil(requests.len() - attempted))
                    .min(remaining_rows)
            };
            attempted += 1;
            let Request { record, state } = self.requests.remove(&id).expect("selected request");
            let candidate = Candidate::from_state(state);
            let was_non_resident = matches!(candidate, Candidate::NonResident(_));
            let launch_empty = launch.rows == 0 && reserved.is_empty();
            // On a fatal error every selected request, started or not, goes
            // back where the owner terminates it with that error: one held
            // here would be dropped without its outcome.
            let reservation = match self.reserve(
                id,
                record,
                candidate,
                allowance,
                remaining_rows,
                launch_empty,
                launch.selections,
                bindings,
            ) {
                Ok(reservation) => reservation,
                Err((_, error)) => {
                    self.return_reserved(reserved);
                    return Err((Some(launch.members), error));
                }
            };
            // Making a long-context prefill request resident allocates its KV
            // state on the device; re-check the largest prefill row bucket
            // that fits in the remaining device room before lowering its chunk.
            if was_non_resident && matches!(selection.phase(), Phase::Prefill) {
                budget = budget.min(self.domain.fitting_prefill_rows(budget));
            }
            let start = match reservation {
                Reservation::Returned(request) => Start::Returned(request),
                Reservation::Composed(member, work) => {
                    assert!(!chaining, "a chaining launch selects only ready requests");
                    Start::Joined(member, work)
                }
                Reservation::Round(round) if chaining => {
                    reserved.push((id, round));
                    continue;
                }
                Reservation::Round(round) => {
                    if matches!(selection.phase(), Phase::Prefill) {
                        let room_rows = budget.saturating_sub(launch.rows);
                        if !launch_empty && room_rows == 0 {
                            Start::Returned(round.into_request())
                        } else {
                            let build_rows = allowance.min(room_rows).max(1);
                            round.build(id, build_rows, FrontGrant::UpTo(0), |publishes| self.domain.publish_behind(id, publishes))
                        }
                    } else {
                        round.build(id, allowance, FrontGrant::UpTo(0), |publishes| self.domain.publish_behind(id, publishes))
                    }
                }
            };
            if let Err(error) = launch.join(id, start, &mut self.requests) {
                return Err((Some(launch.members), error));
            }
        }
        if chaining {
            let passes = reserved.iter().map(|(id, round)| (*id, round.front_guess()));
            let fronts = FrontRows::of(passes, budget, |requests, fronted| self.domain.front_pass(requests, fronted));
            let fronts = match fronts {
                Ok(fronts) => fronts,
                Err(error) => {
                    self.return_reserved(reserved);
                    return Err((None, classify_domain_error(error)));
                }
            };
            let domain = &mut self.domain;
            let built = launch.build(reserved, &fronts, &mut self.requests, |id, publishes| {
                domain.publish_behind(id, publishes)
            });
            if let Err(error) = built {
                return Err((Some(launch.members), error));
            }
        }
        if launch.operations.is_empty() {
            self.scheduler.completed(selection, 0);
            return Ok(Selected::Retry);
        }
        let joined: Vec<RequestId> = requests[..attempted]
            .iter()
            .copied()
            .filter(|id| launch.members.contains_key(id))
            .collect();
        if let Err(error) = selection.retain(&joined) {
            return Err((Some(launch.members), invariant("scheduler")(error)));
        }
        Ok(Selected::Round(Round {
            selection,
            started: self.now,
            members: launch.members,
            groups: group(&self.domain, launch.operations).into_iter().collect(),
        }))
    }

    /// Requests reserved for a launch that then failed go back as they were
    /// selected, ready.
    fn return_reserved(&mut self, reserved: Vec<(RequestId, ReservedRound)>) {
        for (id, round) in reserved {
            self.requests.insert(id, round.into_request());
        }
    }

    /// Reserve a selected request's start: everything that can turn it
    /// back, its work's selection charge, row budget, residency and its round's
    /// ([`ReservedRound::reserve`]), so whatever it reserves joins the
    /// launch.
    #[allow(clippy::too_many_arguments)]
    fn reserve(
        &mut self,
        id: RequestId,
        mut record: Record,
        candidate: Candidate,
        allowance: usize,
        remaining_rows: usize,
        launch_empty: bool,
        selections: usize,
        bindings: &mut StateBindings,
    ) -> Result<Reservation, Fatal> {
        // Work composed before this round joins as it is, or waits. Admit on
        // an empty launch even if composed work exceeds `remaining_rows` so a
        // parked request never starves, while preventing a peer from pushing a
        // non-empty launch past its row budget.
        if candidate.composed().is_some_and(|work| {
            selection_charge(work) > selections
                || (!launch_empty && composed_rows(work) > remaining_rows)
        }) {
            return Ok(Reservation::Returned(Request {
                record,
                state: candidate.into_state(),
            }));
        }
        record.clock.serve(Instant::now());
        let generation = match candidate {
            Candidate::Parked(round, work) => {
                return Ok(Reservation::Composed(
                    Member {
                        record,
                        state: Membership::Started(round),
                    },
                    work.0,
                ));
            }
            Candidate::Pending(generation, work) => {
                return Ok(Reservation::Composed(
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                    work.0,
                ));
            }
            Candidate::Ready(generation) => generation,
            Candidate::NonResident(generation) => {
                let residency = match self.make_resident(id, &mut record, generation, bindings) {
                    Ok(residency) => residency,
                    // No map holds `record` now: it takes the error itself.
                    Err((members, error)) => {
                        if let Some(publication) = record.publication.take() {
                            publication.sender.fail(error.clone());
                        }
                        return Err((members, error));
                    }
                };
                match residency {
                    Residency::Resident(generation, encodes) => match Work::new(encodes) {
                        Some(work) => {
                            return Ok(Reservation::Composed(
                                Member {
                                    record,
                                    state: Membership::Generation(generation),
                                },
                                work.0,
                            ));
                        }
                        None => generation,
                    },
                    Residency::Waiting(generation, wait) => {
                        return Ok(Reservation::Returned(Request {
                            record,
                            state: State::Between(generation, Stage::NonResident(Some(wait))),
                        }));
                    }
                    Residency::Failed(generation) => {
                        return Ok(Reservation::Returned(Request {
                            record,
                            state: State::Between(generation, Stage::Ready),
                        }));
                    }
                }
            }
        };
        Ok(ReservedRound::reserve(record, generation, allowance, selections, &mut self.epoch))
    }

    /// The single transition that makes a request resident: from the deepest
    /// cached prefix of its path below its resume bound, or from fresh state.
    fn make_resident(
        &mut self,
        id: RequestId,
        record: &mut Record,
        mut generation: Generation,
        bindings: &mut StateBindings,
    ) -> Result<Residency, Fatal> {
        let fatal = |error: RequestError| (None, error);
        // A real shortage holds new work back while the bank sits at its
        // floor (`MemoryResponse::admission_waits`).
        if self.memory.admission_waits {
            if self.progressing_state_beside(&BTreeSet::from([id])) {
                record.solo_memory_wait_since = None;
            } else {
                let since = *record.solo_memory_wait_since.get_or_insert(self.now);
                if self.solo_memory_wait_expired(since) {
                    record.solo_memory_wait_since = None;
                    fail_generation(record, &mut generation, memory_pressure_timeout_error());
                    return Ok(Residency::Failed(generation));
                }
            }
            return Ok(Residency::Waiting(generation, Wait { at: self.epoch, on: WaitsOn::Memory }));
        }
        // It reserves the rows it is about to write as it opens: its prompt,
        // or the history it replays, and a launch's rows ahead
        // (`ExecutorDomain::open_state`), so no prompt row waits on memory.
        // Later rows are reserved ahead at its steps' boundaries
        // (`ExecutorDomain::provision`).
        let rows = generation.resume_bound() as u64;
        // Short of memory, it is relieved as any claim is ([`relieve`]),
        // taking cache alone, its prefix looked up afresh at each try, as an
        // eviction may drop it. While another request's chain is under way
        // the open changes no bindings: it waits for the chain's end, a
        // flight boundary.
        let prefix = record.prefix.is_some();
        let open = |this: &mut Self, bindings: &mut StateBindings| {
                let Some(unchained) = this.domain.unchained(bindings) else {
                    return Ok(Ok(None));
                };
                let matched = match prefix {
                    true => this
                        .prefix_cache
                        .borrow_mut()
                        .lookup(PrefixPath::of(&generation), generation.resume_bound())
                        .map_err(invariant("prefix cache"))?
                        .map(|hit| {
                            (
                                OpenedPrefix {
                                    id: hit.id(),
                                    position: hit.position(),
                                    method: hit.method().clone(),
                                },
                                std::rc::Rc::clone(hit.state()),
                            )
                        }),
                    false => None,
                };
                this.sync_pinned_prefixes(None);
                let _opening_guard = matched.as_ref().map(|(opened, _)| {
                    let mut pinned = this.pinned_prefixes.borrow_mut();
                    pinned.held.insert(opened.id);
                    pinned.opening = Some(opened.id);
                    OpeningPrefixGuard {
                        pinned: std::rc::Rc::clone(&this.pinned_prefixes),
                    }
                });
                let from = matched
                    .as_ref()
                    .map(|(opened, state)| (state.as_ref(), opened.position));
                let opened = this.domain.open_state_at(unchained, id, from, rows);
                let opened_prefix = matched.map(|(opened, _)| opened);
                Ok(opened.map(|encodes| Some((opened_prefix, encodes))))
            };
        let first = open(self, bindings).map_err(fatal)?;
        // Protect the idle drafter only when this request actually uses
        // drafting (not `MethodChoice::Plain`), and protect the idle vision
        // encoder only when the request's current resume position still has
        // uncached/unencoded image spans that require vision encoding.
        // Re-evaluated on each relief iteration because an earlier eviction can
        // drop the prefix cache entry that previously covered an image span.
        let uses_drafter = generation.method_choice() != MethodChoice::Plain;
        let needs_vision = |this: &Self| -> bool {
            let from_state = prefix
                .then(|| {
                    this.prefix_cache
                        .borrow()
                        .peek(PrefixPath::of(&generation), generation.resume_bound())
                        .map(|(entry, position)| (std::rc::Rc::clone(entry.state()), position))
                })
                .flatten();
            let from = from_state
                .as_ref()
                .map(|(state, position)| (state.as_ref(), *position));
            this.domain.request_needs_vision_encode(id, from)
        };
        let mut relieved = self
            .relieve_excluding(
                bindings,
                first,
                false,
                |this| make_resident_excluded(uses_drafter, needs_vision(this)),
                open,
            )
            .map_err(fatal)?;
        // Tight-VRAM / long-context fallback: if protecting the optional idle
        // drafter still left the request short of capacity (with no pending
        // async relief), retry allowing `CacheKind::Drafter` eviction while
        // continuing to protect `CacheKind::Vision` whenever encoding is needed.
        if uses_drafter && !relieved.pending && matches!(relieved.current, Err(DomainError::Capacity(_))) {
            relieved = self
                .relieve_excluding(
                    bindings,
                    relieved.current,
                    false,
                    |this| make_resident_excluded(false, needs_vision(this)),
                    open,
                )
                .map_err(fatal)?;
        }
        generation.observe_drafter_yielded(self.domain.drafter_is_runtime_yielded());
        let (opened_prefix, encodes) = match relieved.current {
            Ok(Some(opened)) => opened,
            Ok(None) => return Ok(Residency::Waiting(generation, Wait { at: self.epoch, on: WaitsOn::Chain })),
            // New work waits for memory a change of ours will free.
            Err(DomainError::Capacity(error))
                if relieved.pending || self.progressing_state_beside(&BTreeSet::from([id])) =>
            {
                if self.progressing_state_beside(&BTreeSet::from([id])) {
                    record.solo_memory_wait_since = None;
                } else {
                    let since = *record.solo_memory_wait_since.get_or_insert(self.now);
                    if self.solo_memory_wait_expired(since) {
                        record.solo_memory_wait_since = None;
                        fail_generation(record, &mut generation, refused_alone(DomainError::Capacity(error)));
                        return Ok(Residency::Failed(generation));
                    }
                }
                return Ok(Residency::Waiting(generation, Wait { at: self.epoch, on: WaitsOn::Memory }));
            }
            Err(error) if is_fatal(&error) => return Err(fatal(classify_domain_error(error))),
            // Nothing of ours can make room: it fails at once.
            Err(error) => {
                fail_generation(record, &mut generation, refused_alone(error));
                return Ok(Residency::Failed(generation));
            }
        };
        let resumed = match &opened_prefix {
            Some(prefix) => generation.resume_at(Some((prefix.position, &prefix.method))),
            None => generation.resume_at(None),
        };
        if let Err(error) = resumed {
            return match self.domain.release_state(&[id]) {
                Ok(()) => {
                    fail_generation(record, &mut generation, invariant("residency")(error));
                    Ok(Residency::Failed(generation))
                }
                Err(rollback) => Err(fatal(invariant("residency")(format!(
                    "{error}; executor rollback failed ({rollback})"
                )))),
            };
        }
        // The table rows of the tokens the host knows it will feed, its path
        // from where its state resumes, are prefetched ahead of their steps.
        let position = generation.resident_position();
        let path = generation.prompt().iter().chain(generation.generated()).skip(position).copied().collect::<Vec<_>>();
        if let Err(error) = self.domain.prefetch_prompt(id, position, &path) {
            return Err(fatal(invariant("stored table prefetch")(error)));
        }
        if let Some(prefix) = &mut record.prefix {
            prefix.source = opened_prefix.map(|prefix| prefix.id);
        }
        record.solo_memory_wait_since = None;
        // Its host answers it admitted only now: one refused before this
        // never was.
        if let Some(publication) = &record.publication {
            publication.sender.began();
        }
        Ok(Residency::Resident(generation, encodes))
    }

    /// Submit the round's next groups until one is on the device or the
    /// round is exhausted.
    fn advance(&mut self, mut round: Round, mut bindings: StateBindings) -> Result<Pipeline<F>, Fatal> {
        let mut submit_retries = 0usize;
        let mut submit_exhausted: BTreeSet<perchcore_executor::memory::ledger::EntryId> = BTreeSet::new();
        let mut shrink_cap: Option<usize> = None;
        let mut max_group_places: Option<usize> = None;
        loop {
            let Some(group_) = round.groups.pop_front() else {
                let t_fin = self.pre_submit.is_some().then(Instant::now);
                self.finish_round(round)
                    .map_err(|error| (None, error))?;
                if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_fin) {
                    trace.finish_round += t.elapsed();
                }
                return Ok(Pipeline::Idle(bindings));
            };
            // Work of a request that ended while the round ran is dropped.
            let live = group_
                .operations()
                .iter()
                .all(|operation| {
                    round
                        .members
                        .get(&operation.request())
                        .is_some_and(|member| !ended(member.state.generation()))
                });
            if !live {
                let live = group_
                    .into_operations()
                    .into_iter()
                    .filter(|operation| {
                        round
                            .members
                            .get(&operation.request())
                            .is_some_and(|member| !ended(member.state.generation()))
                    })
                    .collect::<Vec<_>>();
                for group_ in group(&self.domain, live).into_iter().rev() {
                    round.groups.push_front(group_);
                }
                continue;
            }
            if group_.lane() != crate::domain::DomainLane::Head {
                let mut chunk_rows = self
                    .domain
                    .fitting_prefill_rows(self.scheduler.limits().prefill_tokens().max(1))
                    .max(1);
                if let Some(cap) = shrink_cap {
                    chunk_rows = chunk_rows.min(cap.max(1));
                }
                let decode_owed = round.selection.contended().then(|| self.scheduler.limits().decode_owed());
                let alone = round.members.len() == 1
                    && !self
                        .requests
                        .values()
                        .any(|other| competes(other, self.status(other)));
                // A chain opens only behind the round's last group: a later one would orphan it.
                let last = round.groups.is_empty();
                let t_plan = self.pre_submit.is_some().then(Instant::now);
                let planned = self.domain.plan_prompt(decode_owed, alone, last, |chunks| {
                    planned_prefill(&round, group_.operations(), chunk_rows, chunks)
                });
                if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_plan) {
                    trace.plan_prompt += t.elapsed();
                }
                if let Err(error) = planned {
                    return Err((Some(round.members), error));
                }
            }
            let t_prov = self.pre_submit.is_some().then(Instant::now);
            let provisioned = self.provision(&mut bindings, &mut round, group_, max_group_places);
            if self.domain.drafter_is_runtime_yielded() {
                self.sync_drafter_yielded_round(&round);
                self.sync_drafter_yielded();
            }
            if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_prov) {
                trace.provision += t.elapsed();
            }
            let group_ = match provisioned {
                Ok(Provisioned::Fits(group_)) => {
                    shrink_cap = None;
                    group_
                }
                Ok(Provisioned::Split(leading, trailing)) => {
                    submit_retries = 0;
                    submit_exhausted.clear();
                    max_group_places = None;
                    round.groups.push_front(trailing);
                    round.groups.push_front(leading);
                    continue;
                }
                Ok(Provisioned::Short(group_, wait)) => {
                    submit_retries = 0;
                    submit_exhausted.clear();
                    shrink_cap = None;
                    max_group_places = None;
                    self.park(&mut round, group_, wait);
                    continue;
                }
                Ok(Provisioned::DegradeDrafter(group_, capacity)) => {
                    submit_retries = 0;
                    submit_exhausted.clear();
                    shrink_cap = None;
                    max_group_places = None;
                    self.degrade_drafter(&mut round, group_, &capacity);
                    continue;
                }
                Ok(Provisioned::ShrinkPrefill(group_, max_rows)) => {
                    submit_retries = 0;
                    submit_exhausted.clear();
                    shrink_cap = Some(max_rows);
                    max_group_places = None;
                    self.shrink_prefill(&mut round, group_, max_rows);
                    continue;
                }
                Ok(Provisioned::Refused(group_, error)) => {
                    submit_retries = 0;
                    submit_exhausted.clear();
                    shrink_cap = None;
                    max_group_places = None;
                    self.refuse(&mut round, &group_, error);
                    continue;
                }
                Err(error) => return Err((Some(round.members), error)),
            };
            if group_.lane() == crate::domain::DomainLane::Head {
                if let Some(trace) = self.pre_submit.take() {
                    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
                    eprintln!(
                        "flight head pre_submit total_ms={:.3} reconcile_target_ms={:.3} step_boundary_ms={:.3} publish_members_ms={:.3} finish_round_ms={:.3} step_idle_ms={:.3} publish_ready_ms={:.3} select_ms={:.3} plan_prompt_ms={:.3} provision_ms={:.3} drive_exits={}",
                        ms(trace.finish_done.elapsed()),
                        ms(trace.reconcile_target),
                        ms(trace.step_boundary),
                        ms(trace.publish_members),
                        ms(trace.finish_round),
                        ms(trace.step_idle),
                        ms(trace.publish_ready),
                        ms(trace.select),
                        ms(trace.plan_prompt),
                        ms(trace.provision),
                        trace.drive_exits,
                    );
                }
            } else {
                self.pre_submit = None;
            }
            match submit_group(
                &mut self.domain,
                bindings,
                &group_,
                max_group_places,
                self.wakes.completion(),
            ) {
                Ok(flight) => {
                    let mut prefix_uses = Vec::new();
                    let requests = group_
                        .operations()
                        .iter()
                        .map(Operation::request)
                        .collect::<BTreeSet<_>>();
                    for request in requests {
                        let source = round
                            .members
                            .get(&request)
                            .and_then(|member| member.record.prefix.as_ref()?.source);
                        if let Some(source) = source {
                            match self.prefix_cache.borrow_mut().begin_submitted_if_cached(source) {
                                Ok(true) => prefix_uses.push(source),
                                Ok(false) => {}
                                Err(error) => {
                                    return Err((Some(round.members), invariant("prefix cache")(error)));
                                }
                            }
                        }
                    }
                    return Ok(Pipeline::InFlight(
                        round,
                        ActiveGroup {
                            flight,
                            operations: group_.into_operations(),
                            prefix_uses,
                        },
                    ));
                }
                Err(SubmitFailure::Refused(error, returned)) => {
                    bindings = returned;
                    // On a device-memory capacity refusal, yield any resident
                    // runtime-yieldable optional drafter BEFORE stepping down
                    // a wide `IdleClass` or evicting KV prefix cache.
                    if let DomainError::Capacity(ref capacity) = error {
                        if matches!(capacity.resource, ResourceKind::DeviceMemory | ResourceKind::RequestState)
                            && self.domain.drafter_is_runtime_yieldable()
                            && submit_retries < MAX_SUBMIT_CAPACITY_RETRIES
                        {
                            match self
                                .domain
                                .yield_drafter_under_pressure(&mut bindings, "mid-submit capacity")
                            {
                                Ok(freed) if freed > 0 => {
                                    self.sync_drafter_yielded();
                                    self.sync_drafter_yielded_round(&round);
                                    self.advance_epoch();
                                    let _ = self.domain.close_unchained_group();
                                    if group_.lane() == crate::domain::DomainLane::Head
                                        || perchcore_executor::operations_require_head(group_.operations())
                                    {
                                        submit_retries = 0;
                                        submit_exhausted.clear();
                                        max_group_places = None;
                                        self.degrade_drafter(&mut round, group_, capacity);
                                        continue;
                                    }
                                    submit_retries += 1;
                                    round.groups.push_front(group_);
                                    continue;
                                }
                                Ok(_) => {}
                                Err(err) => {
                                    return Err((Some(round.members), classify_domain_error(err)));
                                }
                            }
                        }
                    }
                    // No chain started: close any unchained `GroupClass` opened
                    // by `provision()` before relief, parking, or refusal so it
                    // never leaks as permanent `CommittedKind::GroupClass`. On a
                    // byte capacity refusal while holding a wide multi-place
                    // class (`places > 1`), step down and release the wide
                    // `IdleClass` immediately so retry stays capped at 1 place
                    // instead of livelocking by re-allocating `places > 1`.
                    let stepped_down = matches!(
                        &error,
                        DomainError::Capacity(capacity)
                            if capacity.resource.measure() == perchcore_executor::ResourceMeasure::Bytes
                    ) && self.domain.step_down_unchained_group().unwrap_or(false);
                    if !stepped_down {
                        let _ = self.domain.close_unchained_group();
                    }
                    match error {
                        DomainError::Input(error) => {
                            submit_retries = 0;
                            submit_exhausted.clear();
                            max_group_places = None;
                            self.refuse(&mut round, &group_, RequestError::Input(error));
                        }
                        DomainError::Capacity(capacity) => {
                            if capacity.resource.measure()
                                == perchcore_executor::ResourceMeasure::Bytes
                            {
                                // Never let a mid-submit byte-capacity retry hold or widen
                                // into a multi-place `GroupClass` (`places > 1`) and consume
                                // the relief just reclaimed for `submit_group`.
                                max_group_places = Some(1);
                            }
                            if stepped_down && submit_retries < MAX_SUBMIT_CAPACITY_RETRIES {
                                submit_retries += 1;
                                tracing::warn!(
                                    resource = ?capacity.resource,
                                    lacks = capacity.lacks(),
                                    retry = submit_retries,
                                    "mid-submit capacity refusal stepped down wide group class to 1 place; retrying submission"
                                );
                                round.groups.push_front(group_);
                                continue;
                            }
                            let optional_head = self.head_optional_shortfall(&group_);
                            let block_unit = self.domain.relief_block_unit(capacity.resource);
                            if submit_retries < MAX_SUBMIT_CAPACITY_RETRIES {
                                let relief_ask =
                                    escalated_submit_capacity(&capacity, submit_retries, block_unit);
                                let step = match self.relieve_capacity_step(
                                    &mut bindings,
                                    &relief_ask,
                                    false,
                                    |this| group_provision_excluded(&this.domain, group_.operations()),
                                    &mut submit_exhausted,
                                ) {
                                    Ok(step) => step,
                                    Err(error) => return Err((Some(round.members), error)),
                                };
                                match step {
                                    ReliefStep::Retry => {
                                        submit_retries += 1;
                                        tracing::warn!(
                                            resource = ?capacity.resource,
                                            lacks = capacity.lacks(),
                                            relief_lacks = relief_ask.lacks(),
                                            retry = submit_retries,
                                            "mid-submit capacity refusal relieved; retrying submission"
                                        );
                                        round.groups.push_front(group_);
                                        continue;
                                    }
                                    ReliefStep::Pending => {
                                        submit_retries = 0;
                                        submit_exhausted.clear();
                                        max_group_places = None;
                                        self.park(&mut round, group_, Wait { at: self.epoch, on: WaitsOn::Memory });
                                        continue;
                                    }
                                    ReliefStep::Exhausted => {}
                                }
                            }
                            if optional_head {
                                submit_retries = 0;
                                submit_exhausted.clear();
                                max_group_places = None;
                                self.degrade_drafter(&mut round, group_, &capacity);
                                continue;
                            }
                            // Split a multi-request group before preempting,
                            // parking, or refusing so one tight submission
                            // never kills concurrent peers together and a
                            // smaller batch can fit on its own.
                            let group_ = match group_.split_last() {
                                Ok((leading, trailing)) => {
                                    submit_retries = 0;
                                    submit_exhausted.clear();
                                    max_group_places = None;
                                    round.groups.push_front(trailing);
                                    round.groups.push_front(leading);
                                    continue;
                                }
                                Err(whole) => whole,
                            };
                            // Single-request group still short after cache
                            // relief: withdraw other round members so they
                            // become evictable and attempt request preemption
                            // before parking or refusing.
                            if submit_retries < MAX_SUBMIT_CAPACITY_RETRIES {
                                let relief_ask =
                                    escalated_submit_capacity(&capacity, submit_retries, block_unit);
                                let own = group_
                                    .operations()
                                    .iter()
                                    .map(Operation::request)
                                    .collect::<BTreeSet<_>>();
                                let others = round
                                    .members
                                    .keys()
                                    .copied()
                                    .filter(|id| !own.contains(id))
                                    .collect::<BTreeSet<_>>();
                                if !others.is_empty() {
                                    self.withdraw(&mut round, &others);
                                }
                                let step = match self.relieve_capacity_step(
                                    &mut bindings,
                                    &relief_ask,
                                    true,
                                    |this| group_provision_excluded(&this.domain, group_.operations()),
                                    &mut submit_exhausted,
                                ) {
                                    Ok(step) => step,
                                    Err(error) => return Err((Some(round.members), error)),
                                };
                                match step {
                                    ReliefStep::Retry => {
                                        submit_retries += 1;
                                        tracing::warn!(
                                            resource = ?capacity.resource,
                                            lacks = capacity.lacks(),
                                            relief_lacks = relief_ask.lacks(),
                                            retry = submit_retries,
                                            "mid-submit capacity refusal relieved by preemption; retrying submission"
                                        );
                                        round.groups.push_front(group_);
                                        continue;
                                    }
                                    ReliefStep::Pending => {
                                        submit_retries = 0;
                                        submit_exhausted.clear();
                                        max_group_places = None;
                                        self.park(&mut round, group_, Wait { at: self.epoch, on: WaitsOn::Memory });
                                        continue;
                                    }
                                    ReliefStep::Exhausted => {}
                                }
                            }
                            submit_retries = 0;
                            submit_exhausted.clear();
                            max_group_places = None;
                            if self.others_stand(&group_) {
                                self.park(&mut round, group_, Wait { at: self.epoch, on: WaitsOn::Memory });
                                continue;
                            }
                            self.refuse(
                                &mut round,
                                &group_,
                                classify_domain_error(DomainError::Capacity(capacity)),
                            );
                        }
                        other => return Err((Some(round.members), classify_domain_error(other))),
                    }
                }
                Err(SubmitFailure::Failed(error)) => {
                    let _ = self.domain.close_unchained_group();
                    return Err((Some(round.members), classify_domain_error(error)));
                }
            }
        }
    }

    /// Provision a group's state and check its reservation. A requirement
    /// and a growth claim are one capacity question: recheck both after each
    /// release. Selection is provisional until every exact requirement is
    /// available: the sequences the device's ledger names for the group's
    /// rows are evicted (the ledger took every cheaper byte, cache worth
    /// least first, before it named them), the cache it took is freed where
    /// the device would not give the memory yet, then the group sheds its
    /// trailing operations, which loses no work. A request's state growing
    /// short takes the round's other members out of the round first, so
    /// they may be preempted for it rather than stand beside it. What is
    /// still short waits for a change of ours that frees memory (a request
    /// standing beside it ending, a named sequence leaving its round, the
    /// cache taken freeing off this thread); where none can come, its
    /// requests fail, a request's state alone past what the load can give
    /// it with [`RequestError::ContextExceedsMemory`].
    /// Whether a capacity shortfall while provisioning or submitting `group_`
    /// is caused by optional speculative drafting (`DomainLane::Head`, or a
    /// target group whose primed/chained operations failed to bind/restore the
    /// optional drafter head) rather than mandatory target or vision work.
    fn head_optional_shortfall(&self, group_: &OperationGroup) -> bool {
        group_.lane() == crate::domain::DomainLane::Head
            || (perchcore_executor::operations_require_head(group_.operations())
                && !self.domain.head_is_bound())
    }

    fn provision(
        &mut self,
        bindings: &mut StateBindings,
        round: &mut Round,
        group_: OperationGroup,
        max_group_places: Option<usize>,
    ) -> Result<Provisioned, RequestError> {
        let short = |current: &Result<(), DomainError>| matches!(current, Err(DomainError::Capacity(_)));
        let mut group_ = group_;
        let mut current = self.fits(bindings, round, &group_, max_group_places);
        // Retained prefixes never make the stores grow past the workload
        // state the plan charges: the group takes the rows and banks of the
        // least recently used ones instead. Once none is left to release,
        // `fits` sets no ceiling.
        if matches!(current, Err(DomainError::StateCeiling { .. })) {
            let held = self.held_entries(Some(&round.members));
            while matches!(current, Err(DomainError::StateCeiling { .. })) {
                let released = self.prefix_cache.borrow_mut().release_unspared(&held);
                current = self.fits(bindings, round, &group_, max_group_places);
                if !released {
                    assert!(
                        !matches!(current, Err(DomainError::StateCeiling { .. })),
                        "invariant violated: StateCeiling returned with no unspared prefix entry left to release"
                    );
                    break;
                }
            }
        }
        // If provisioning runtime-yielded the optional drafter under memory
        // pressure while this group still carries head work, skip cache relief
        // (which would evict `IdleClass`/`Prefix` trying to re-bind the drafter
        // we just yielded) and re-select plain work immediately.
        let group_requires_head = group_.lane() == crate::domain::DomainLane::Head
            || perchcore_executor::operations_require_head(group_.operations());
        if group_requires_head && self.domain.drafter_is_runtime_yielded() {
            if let Err(DomainError::Capacity(capacity)) = current {
                let _ = self.domain.close_unchained_group();
                return Ok(Provisioned::DegradeDrafter(group_, capacity));
            }
        }
        // Optional drafter binding/work relieves cache only — never preempt
        // another live request to restore a speculative accelerator.
        let optional_head = self.head_optional_shortfall(&group_);
        let mut exhausted: BTreeSet<perchcore_executor::memory::ledger::EntryId> = BTreeSet::new();
        let mut pending = false;
        loop {
            if group_requires_head && self.domain.drafter_is_runtime_yielded() {
                break;
            }
            let step = match &current {
                Err(DomainError::Capacity(capacity)) => self.relieve_capacity_step(
                    bindings,
                    capacity,
                    !optional_head,
                    |this| group_provision_excluded(&this.domain, group_.operations()),
                    &mut exhausted,
                )?,
                _ => ReliefStep::Exhausted,
            };
            match step {
                ReliefStep::Retry => {
                    if group_requires_head && self.domain.drafter_is_runtime_yielded() {
                        break;
                    }
                    current = self.fits(bindings, round, &group_, max_group_places);
                }
                ReliefStep::Pending => {
                    pending = true;
                    break;
                }
                ReliefStep::Exhausted => break,
            }
        }
        let optional_head = self.head_optional_shortfall(&group_);
        if optional_head {
            if let Err(DomainError::Capacity(capacity)) = current {
                let _ = self.domain.close_unchained_group();
                if pending {
                    return Ok(Provisioned::Short(group_, Wait { at: self.epoch, on: WaitsOn::Memory }));
                }
                if self.domain.head_is_bound() {
                    group_ = match group_.split_last() {
                        Ok((leading, trailing)) => return Ok(Provisioned::Split(leading, trailing)),
                        Err(whole) => whole,
                    };
                }
                return Ok(Provisioned::DegradeDrafter(group_, capacity));
            }
        }
        // A request's state growing short with nothing else to free: the
        // round's other members stand beside it only until they leave the
        // round. They leave it now, ready, so the relief may preempt them,
        // the lowest value first, and a growth never waits on requests that
        // may themselves be waiting on it.
        let growth = |current: &Result<(), DomainError>| {
            matches!(current, Err(DomainError::Capacity(capacity)) if capacity.resource == ResourceKind::RequestState)
        };
        let own = group_.operations().iter().map(Operation::request).collect::<BTreeSet<_>>();
        let others = round.members.keys().copied().filter(|id| !own.contains(id)).collect::<BTreeSet<_>>();
        if growth(&current) && !pending && !others.is_empty() {
            self.withdraw(round, &others);
            Relieved { current, pending } = self.relieve_excluding(
                bindings,
                current,
                true,
                |this| group_provision_excluded(&this.domain, group_.operations()),
                |this, bindings| Ok(this.fits(bindings, round, &group_, max_group_places)),
            )?;
        }
        if short(&current) {
            let _ = self.domain.close_unchained_group();
            group_ = match group_.split_last() {
                Ok((leading, trailing)) => return Ok(Provisioned::Split(leading, trailing)),
                Err(whole) => whole,
            };
        }
        if let Err(DomainError::Capacity(capacity)) = &current {
            if !pending && capacity.resource == ResourceKind::DeviceMemory {
                if let Some(smaller) = self
                    .domain
                    .smaller_prefill_rows(group_.operations(), capacity.available)
                {
                    let _ = self.domain.close_unchained_group();
                    return Ok(Provisioned::ShrinkPrefill(group_, smaller));
                }
            }
        }
        match current {
            Ok(()) => Ok(Provisioned::Fits(group_)),
            Err(DomainError::Capacity(_)) if pending || self.others_stand(&group_) => {
                let _ = self.domain.close_unchained_group();
                Ok(Provisioned::Short(group_, Wait { at: self.epoch, on: WaitsOn::Memory }))
            }
            Err(error @ (DomainError::Capacity(_) | DomainError::Input(_))) => {
                let _ = self.domain.close_unchained_group();
                Ok(Provisioned::Refused(group_, refused_alone(error)))
            }
            Err(error) => {
                let _ = self.domain.close_unchained_group();
                Err(classify_domain_error(error))
            }
        }
    }

    /// Whether the group fits now: provision it, then check the reservation
    /// its requirement, derived from the layout it was just provisioned
    /// into, would take. While a retained prefix could be released instead,
    /// state growth stops at the workload state the plan charges.
    fn fits(
        &mut self,
        bindings: &mut StateBindings,
        round: &Round,
        group_: &OperationGroup,
        max_group_places: Option<usize>,
    ) -> Result<(), DomainError> {
        let held = self.held_entries(Some(&round.members));
        self.pinned_prefixes.borrow_mut().held = held.clone();
        let ceiling = {
            let cache = self.prefix_cache.borrow();
            cache
                .holds_unspared(&held)
                .then(|| cache.workload_state_bytes())
        };
        self.domain
            .provision_capped(bindings, group_.operations(), ceiling, max_group_places)?;
        let checked = requirements(&self.domain, group_)
            .and_then(|requirement| self.domain.can_reserve(&requirement).map_err(DomainError::from));
        if checked.is_err() {
            let _ = self.domain.close_unchained_group();
        }
        checked
    }

    /// Gracefully degrade drafting requests in `group_` to target-only
    /// (`Plain`) decoding when binding/restoring the optional drafter head (or
    /// provisioning head work) hits a capacity shortfall. Plain operations
    /// sharing `group_` stay in `round.groups`, while degraded requests keep
    /// their accepted target state and immediately continue target-only
    /// decoding on the next selection without error.
    fn degrade_drafter(
        &mut self,
        round: &mut Round,
        group_: OperationGroup,
        capacity: &perchcore_executor::CapacityError,
    ) {
        let (head_ops, plain_ops): (Vec<_>, Vec<_>) = group_
            .into_operations()
            .into_iter()
            .partition(|op| perchcore_executor::operations_require_head(std::slice::from_ref(op)));
        let degraded: BTreeSet<RequestId> = head_ops.iter().map(Operation::request).collect();
        if degraded.is_empty() {
            return;
        }
        let runtime_yielded = self.domain.drafter_is_runtime_yielded();
        tracing::warn!(
            requests = ?degraded,
            resource = ?capacity.resource,
            required = capacity.required,
            available = capacity.available,
            head_parked = self.domain.head_is_parked(),
            runtime_yielded,
            "insufficient device memory for optional drafter; falling back to target-only decode"
        );
        for &request in &degraded {
            if let Some(Member { record, state }) = round.members.remove(&request) {
                let mut generation = match state {
                    Membership::Generation(generation) => generation,
                    Membership::Started(started) => started.abandon(),
                };
                if runtime_yielded && generation.is_adaptive_draft() {
                    generation.suspend_drafter_for_yield();
                } else {
                    generation.degrade_to_plain();
                }
                self.domain.clear_drafting_flags(request);
                round.members.insert(
                    request,
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                );
            }
        }
        if runtime_yielded {
            self.sync_drafter_yielded_round(round);
            self.sync_drafter_yielded();
        }
        let remaining_groups = std::mem::take(&mut round.groups);
        let mut kept = Vec::new();
        for queued in remaining_groups {
            kept.extend(
                queued
                    .into_operations()
                    .into_iter()
                    .filter(|op| !degraded.contains(&op.request())),
            );
        }
        round.groups = group(&self.domain, kept).into_iter().collect();
        for plain_group in group(&self.domain, plain_ops).into_iter().rev() {
            round.groups.push_front(plain_group);
        }
        self.epoch.advance();
    }

    /// Rebuild a single-operation prefill group at a smaller sealed row budget
    /// (`max_rows`) after mandatory 1-place `prefill_arena` admission refused
    /// its larger chunk under tight device VRAM.
    fn shrink_prefill(&mut self, round: &mut Round, group_: OperationGroup, max_rows: usize) {
        let [Operation::Forward { request, tokens, .. }] = group_.operations() else {
            return;
        };
        let request = *request;
        let from_rows = tokens.len();
        let Some(Member { record, state }) = round.members.remove(&request) else {
            return;
        };
        let generation = match state {
            Membership::Started(started) => started.abandon(),
            Membership::Generation(generation) => generation,
        };
        tracing::info!(
            request = ?request,
            from_rows,
            to_rows = max_rows,
            "stepping down prefill chunk rows to fit available device prefill arena"
        );
        match generation.start_round(request, max_rows, FrontGrant::UpTo(0)) {
            Ok(RoundStart::Target(started)) => {
                self.domain.publish_behind(request, started.publishes_behind());
                let position = started.generation().resident_position();
                match lower_round(&started, request, position, None) {
                    Ok(operation) => {
                        round.members.insert(
                            request,
                            Member {
                                record,
                                state: Membership::Started(started),
                            },
                        );
                        for rebuilt in group(&self.domain, vec![operation]).into_iter().rev() {
                            round.groups.push_front(rebuilt);
                        }
                    }
                    Err(detail) => {
                        round.members.insert(
                            request,
                            Member {
                                record,
                                state: Membership::Generation(started.fail()),
                            },
                        );
                        Self::fail_member(round, request, invariant("prefill shrink")(detail));
                    }
                }
            }
            Ok(RoundStart::Method(..)) => {
                unreachable!("invariant violated: shrinking a prefill round started a method round");
            }
            Err((generation, detail)) => {
                round.members.insert(
                    request,
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                );
                Self::fail_member(round, request, invariant("prefill shrink")(detail));
            }
        }
    }

    /// Fail every request of a group the domain refused with `error`: what
    /// it held frees as each retires.
    fn refuse(&mut self, round: &mut Round, group_: &OperationGroup, error: RequestError) {
        let requests = group_.operations().iter().map(Operation::request).collect::<BTreeSet<_>>();
        for request in requests {
            Self::fail_member(round, request, error.clone());
        }
        self.epoch.advance();
    }

    /// Take `requests` out of `round`, preserving any work queued for them in
    /// its later groups (without a memory wait) so a peer that is not evicted
    /// resumes that work on the next round, while one that is evicted drops it
    /// with its state.
    fn withdraw(&mut self, round: &mut Round, requests: &BTreeSet<RequestId>) {
        let mut withdrawn = Vec::new();
        let mut kept = Vec::new();
        for queued in std::mem::take(&mut round.groups) {
            let (theirs, others): (Vec<_>, Vec<_>) = queued
                .into_operations()
                .into_iter()
                .partition(|operation| requests.contains(&operation.request()));
            withdrawn.extend(theirs);
            kept.extend(others);
        }
        round.groups = group(&self.domain, kept).into_iter().collect();
        for &request in requests {
            let Some(Member { record, state }) = round.members.remove(&request) else { continue };
            let theirs = withdrawn
                .iter()
                .filter(|operation| operation.request() == request)
                .cloned()
                .collect::<Vec<_>>();
            let state = match Work::new(theirs) {
                Some(work) => match state {
                    Membership::Started(started) => State::Parked(started, work, None),
                    Membership::Generation(generation) => {
                        State::Between(generation, Stage::Pending(work, None))
                    }
                },
                None => {
                    let generation = match state {
                        Membership::Started(started) => started.abandon(),
                        Membership::Generation(generation) => generation,
                    };
                    let stage = match generation.is_resident() {
                        true => Stage::Ready,
                        false => Stage::NonResident(None),
                    };
                    State::Between(generation, stage)
                }
            };
            self.requests.insert(request, Request { record, state });
        }
    }

    fn park(&mut self, round: &mut Round, group_: OperationGroup, wait: Wait) {
        let requests = group_
            .operations()
            .iter()
            .map(Operation::request)
            .collect::<BTreeSet<_>>();
        tracing::info!(
            requests = ?requests,
            rows = group_.operations().iter().map(Operation::row_count).sum::<usize>(),
            "a group waits on memory"
        );
        let mut operations = group_.into_operations();
        let groups = std::mem::take(&mut round.groups);
        let mut kept = Vec::new();
        for queued in groups {
            let (theirs, others): (Vec<_>, Vec<_>) = queued
                .into_operations()
                .into_iter()
                .partition(|operation| requests.contains(&operation.request()));
            operations.extend(theirs);
            kept.extend(others);
        }
        round.groups = group(&self.domain, kept).into_iter().collect();
        for request in requests {
            let Some(Member { record, state }) = round.members.remove(&request) else {
                continue;
            };
            let theirs = operations
                .iter()
                .filter(|operation| operation.request() == request)
                .cloned()
                .collect::<Vec<_>>();
            let work = Work::new(theirs).expect("a parked request has work in the group");
            let state = match state {
                Membership::Started(started) => State::Parked(started, work, Some(wait)),
                Membership::Generation(generation) => {
                    State::Between(generation, Stage::Pending(work, Some(wait)))
                }
            };
            self.requests.insert(request, Request { record, state });
        }
    }

    /// Reconcile the completed group and take back the bindings.
    fn reconcile(
        &mut self,
        mut round: Round,
        active: ActiveGroup<F>,
        deferred_boundary: &mut bool,
    ) -> Result<Pipeline<F>, Fatal> {
        let ActiveGroup {
            flight,
            operations,
            prefix_uses,
        } = active;
        for source in prefix_uses {
            if let Err(error) = self.prefix_cache.borrow_mut().end_submitted(source) {
                return Err((Some(round.members), invariant("prefix cache")(error)));
            }
        }
        let (outcomes, continuation) = match finish(&mut self.domain, flight, closes_prompt(&round, &operations)) {
            Ok(finished) => finished,
            Err(error) => return Err((Some(round.members), classify_domain_error(error))),
        };
        if trace_flights_enabled()
            && matches!(outcomes, FlightOutcomes::Target(_) | FlightOutcomes::Priming(_))
        {
            self.pre_submit = Some(PreSubmitTrace::new(Instant::now()));
        } else {
            self.pre_submit = None;
        }
        let is_head = matches!(outcomes, FlightOutcomes::Head(_));
        let t_reconcile = self.pre_submit.is_some().then(Instant::now);
        let reconciled = match outcomes {
            FlightOutcomes::Target(pending) => self.reconcile_target(&mut round, pending, &operations),
            FlightOutcomes::Head(pending) => self.reconcile_method(&mut round, pending, &operations),
            FlightOutcomes::Vision(item) => self.reconcile_vision(&mut round, item, &operations),
            FlightOutcomes::Priming(_) => Ok(()),
        };
        if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_reconcile) {
            trace.reconcile_target += t.elapsed();
        }
        if let Err(error) = reconciled {
            return Err((Some(round.members), error));
        }
        let mut bindings = match continuation {
            perchcore_executor::TargetContinuation::Ready(bindings) => bindings,
            perchcore_executor::TargetContinuation::Priming(priming) => {
                // Detached priming still owns the device; drop pre_submit so
                // trace telemetry starts fresh at `FlightOutcomes::Priming(_)`.
                self.pre_submit = None;
                // Publish the accepted target token while the entry still owns
                // the binding right. Its own completion wakes the event pump;
                // controls remain responsive and no checkpoint can observe a
                // half-resolved pair of numerical lanes.
                self.publish_members(&mut round);
                let mut flight = DomainFlight::Priming(priming);
                flight.completion().notify(self.wakes.completion());
                return Ok(Pipeline::InFlight(round, ActiveGroup {
                    flight, operations: Vec::new(), prefix_uses: Vec::new(),
                }));
            }
        };
        self.epoch.advance();
        // The flight's boundary: run cheap in-memory bookkeeping (and any
        // urgent read from pressure, completed resizes, or owed readings)
        // before launching the next flight, and defer routine OS/driver probes
        // (`boundary_read_due`) until the next flight is in flight on the GPU
        // (or the scheduler parks idle).
        let holdings = self.domain().byte_holdings_generation();
        let boundary = self.memory().boundary_read_due(holdings, !is_head);
        let t_step = self.pre_submit.is_some().then(Instant::now);
        if let Err(error) = self.step(Some(&mut bindings), false) {
            return Err((Some(round.members), error));
        }
        self.sync_drafter_yielded_round(&round);
        if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_step) {
            trace.step_boundary += t.elapsed();
        }
        if boundary && self.memory().boundary_read_due(holdings, !is_head) {
            *deferred_boundary = true;
        }
        if self.unloaded {
            // The unload terminated every request outside the round; the
            // round's members end with them, and the round with its flight.
            let error = RequestError::ModelUnloaded { cause: ModelUnloadCause::MemoryPressure };
            self.terminalize_all(error, Some(&mut round.members));
            self.finish_round(round).map_err(|error| (None, error))?;
            return Ok(Pipeline::Idle(bindings));
        }
        let t_pub = self.pre_submit.is_some().then(Instant::now);
        self.publish_members(&mut round);
        if let (Some(trace), Some(t)) = (&mut self.pre_submit, t_pub) {
            trace.publish_members += t.elapsed();
        }
        self.advance(round, bindings)
    }

    fn reconcile_target(
        &mut self,
        round: &mut Round,
        pending: Vec<PendingOperationOutcome>,
        operations: &[Operation],
    ) -> Result<(), RequestError> {
        let expected = operations
            .iter()
            .map(|operation| (operation.request(), operation))
            .collect::<BTreeMap<_, _>>();
        let actual = pending
            .iter()
            .map(PendingOperationOutcome::request)
            .collect::<BTreeSet<_>>();
        if pending.len() != operations.len()
            || actual.len() != pending.len()
            || actual != expected.keys().copied().collect()
        {
            return Err(invariant("service target flight")(
                "executor outcomes do not match submitted request identities".into(),
            ));
        }
        let mut followups = Vec::new();
        let sequences = pending.len();
        let rows = operations.iter().map(Operation::row_count).sum::<usize>();
        for item in pending {
            let request = item.request();
            if !matches!(expected[&request], Operation::Forward { .. }) {
                return Err(invariant("service target flight")(
                    "target flight contains a non-forward operation".into(),
                ));
            }
            let Some(Member { mut record, state }) = round.members.remove(&request) else {
                self.domain.abort(item).map_err(classify_domain_error)?;
                continue;
            };
            // The member returns to the round before any fatal error is
            // returned: the owner terminates the round's members with it, and
            // a member held here would be dropped without its outcome.
            let (state, fatal) = match state {
                Membership::Started(mut started) if !ended(started.generation()) => {
                    let dur = item.launch_duration();
                    if rows == sequences && sequences > 0 {
                        if let Some(d) = dur {
                            self.last_plain_step_seconds = Some(d.duration.as_secs_f64());
                        }
                    }
                    started.timed(TimedLaunch::Target, dur, sequences, rows);
                    let output = started.generation().generated().len();
                    match reconcile_forward(started, &mut self.domain, request, item) {
                        Ok((generation, effects)) => {
                            if generation.generated().len() > output {
                                record.clock.accepted(Instant::now());
                            }
                            followups.extend(effects.operations);
                            (Membership::Generation(generation), None)
                        }
                        // Interrupted: the generation runs the round again
                        // (or re-prefills), unfailed.
                        Err((generation, RoundError::Interrupted(_))) => (Membership::Generation(generation), None),
                        Err((mut generation, RoundError::Logical(detail))) => {
                            fail_generation(
                                &mut record,
                                &mut generation,
                                invariant("generation round")(detail),
                            );
                            (Membership::Generation(generation), None)
                        }
                        Err((generation, RoundError::Physical(error))) if is_fatal(&error) => {
                            (Membership::Generation(generation), Some(classify_domain_error(error)))
                        }
                        Err((mut generation, RoundError::Physical(error))) => {
                            fail_generation(
                                &mut record,
                                &mut generation,
                                classify_domain_error(error),
                            );
                            (Membership::Generation(generation), None)
                        }
                    }
                }
                state => {
                    let fatal = self.domain.abort(item).map_err(classify_domain_error).err();
                    (state, fatal)
                }
            };
            round.members.insert(request, Member { record, state });
            if let Some(error) = fatal {
                return Err(error);
            }
        }
        if !followups.is_empty() {
            round
                .groups
                .extend(group(&self.domain, followups));
        }
        Ok(())
    }

    fn reconcile_method(
        &mut self,
        round: &mut Round,
        pending: Vec<PendingOperationOutcome>,
        operations: &[Operation],
    ) -> Result<(), RequestError> {
        let expected = operations
            .iter()
            .map(|operation| (operation.request(), operation))
            .collect::<BTreeMap<_, _>>();
        let actual = pending
            .iter()
            .map(PendingOperationOutcome::request)
            .collect::<BTreeSet<_>>();
        if pending.len() != operations.len()
            || actual.len() != pending.len()
            || actual != expected.keys().copied().collect()
        {
            return Err(invariant("service method flight")(
                "method outcomes do not match submitted requests".into(),
            ));
        }
        let sequences = pending.len();
        let rows = operations.iter().map(Operation::row_count).sum::<usize>();
        for item in pending {
            let request = item.request();
            let operation = expected[&request];
            let correct = matches!(operation, Operation::Head { .. })
                && matches!(item.outcome(), Outcome::Head { .. });
            let Some(member) = round.members.get_mut(&request) else {
                self.domain.abort(item).map_err(classify_domain_error)?;
                continue;
            };
            let Membership::Generation(generation) = &mut member.state else {
                return Err(invariant("service method flight")(
                    "drafter work reached a request with a started target round".into(),
                ));
            };
            if ended(generation) {
                self.domain.abort(item).map_err(classify_domain_error)?;
                continue;
            }
            if !correct {
                self.domain.abort(item).map_err(classify_domain_error)?;
                fail_generation(
                    &mut member.record,
                    generation,
                    invariant("service method flight")(
                        "method outcome differs from submitted operation".into(),
                    ),
                );
                continue;
            }
            if let Operation::Head {
                phase, proposals, ..
            } = operation
            {
                if let Some(launch) = head_timed_launch(*phase, proposals.is_empty()) {
                    generation.timed(launch, item.launch_duration(), sequences, rows);
                }
            }
            let transition = match generation.prepare_method_transition(operation, item.outcome()) {
                Ok(transition) => transition,
                Err(detail) => {
                    self.domain.abort(item).map_err(classify_domain_error)?;
                    fail_generation(
                        &mut member.record,
                        generation,
                        invariant("generation method transition")(detail),
                    );
                    continue;
                }
            };
            match self.domain.reconcile(
                item,
                transition.decision(),
            ) {
                Ok(()) => generation.commit_method_transition(transition),
                Err(error) if is_fatal(&error) => return Err(classify_domain_error(error)),
                Err(error) => fail_generation(
                    &mut member.record,
                    generation,
                    classify_domain_error(error),
                ),
            }
        }
        Ok(())
    }

    fn reconcile_vision(
        &mut self,
        round: &mut Round,
        item: PendingOperationOutcome,
        operations: &[Operation],
    ) -> Result<(), RequestError> {
        let request = item.request();
        let valid = matches!(operations,
            [Operation::Encode { request: expected, .. }] if *expected == request)
            && matches!(item.outcome(), Outcome::Encode { .. });
        if !valid {
            return Err(invariant("service vision flight")(
                "vision outcome differs from submitted request".into(),
            ));
        }
        let Some(member) = round.members.get_mut(&request) else {
            return self.domain.abort(item).map_err(classify_domain_error);
        };
        if ended(member.state.generation()) {
            return self.domain.abort(item).map_err(classify_domain_error);
        }
        match self.domain.reconcile(item, PhysicalDecision::rows(0)) {
            Ok(()) => Ok(()),
            Err(error) if is_fatal(&error) => Err(classify_domain_error(error)),
            Err(error) => {
                Self::fail_member(round, request, classify_domain_error(error));
                Ok(())
            }
        }
    }

    /// Fail a round member with `error`; its started round, if any, ends.
    fn fail_member(round: &mut Round, request: RequestId, error: RequestError) {
        if let Some(Member { mut record, state }) = round.members.remove(&request) {
            let mut generation = state.terminate(false);
            fail_generation(&mut record, &mut generation, error);
            round.members.insert(
                request,
                Member {
                    record,
                    state: Membership::Generation(generation),
                },
            );
        }
    }

    /// The round is exhausted: charge its service and return its members.
    fn finish_round(&mut self, round: Round) -> Result<(), RequestError> {
        let Round {
            selection,
            started,
            members,
            ..
        } = round;
        let elapsed = self.now.saturating_sub(started);
        self.domain.served_round(selection.phase() == Phase::Decode);
        let count = selection.requests().len() as u64;
        let base = elapsed / count;
        let remainder = elapsed % count;
        let mut members = members;
        for (index, request) in selection.requests().iter().enumerate() {
            let share = base + u64::from((index as u64) < remainder);
            let record = match members.get_mut(request) {
                Some(member) => &mut member.record,
                None => match self.requests.get_mut(request) {
                    Some(request) => &mut request.record,
                    None => continue,
                },
            };
            record.service_ns = record.service_ns.saturating_add(share);
            record.waiting_since = self.now;
        }
        self.scheduler.completed(selection, elapsed);
        let ids = members.keys().copied().collect::<Vec<_>>();
        for (id, Member { mut record, state }) in members {
            let generation = match state {
                Membership::Generation(generation) => generation,
                // Every submitted target operation reconciled and every
                // unsubmitted one parked or ended, so a started round left
                // here lost its work: it fails.
                Membership::Started(started) => {
                    let mut generation = started.fail();
                    fail_generation(
                        &mut record,
                        &mut generation,
                        invariant("service round")(
                            "a started round ended without its operation".into(),
                        ),
                    );
                    generation
                }
            };
            let stage = if generation.is_resident() {
                Stage::Ready
            } else {
                Stage::NonResident(None)
            };
            self.requests.insert(
                id,
                Request {
                    record,
                    state: State::Between(generation, stage),
                },
            );
        }
        for id in ids {
            if self
                .requests
                .get(&id)
                .is_some_and(|request| request.record.error.is_some())
            {
                self.invalidate_failed_prefixes(id);
                continue;
            }
            self.retain_branch_point(id)?;
            self.retain_prefill_boundary(id)?;
            self.retain_terminal(id)?;
        }
        self.publish_ready()
    }

    /// Evict (or taint while in flight) every prefix cache entry a failed
    /// request resumed from or retained (`source`, `Branch`, `UserBranch`,
    /// `PromptBoundary`), preventing corrupt KV/recurrent state from poisoning
    /// repeat prompts after non-finite sampling or execution failures (#395).
    fn invalidate_failed_prefixes(&mut self, id: RequestId) {
        let Some(prefix) = self
            .requests
            .get_mut(&id)
            .and_then(|request| request.record.prefix.as_mut())
        else {
            return;
        };
        let source = prefix.source.take();
        let retained = std::mem::take(&mut prefix.retained);
        prefix.last_retained = None;
        prefix.branches.clear();
        for entry_id in source.into_iter().chain(retained) {
            self.prefix_cache.borrow_mut().invalidate(entry_id);
        }
    }

    /// A request whose composed work is complete: its record and generation.
    /// Retention must wait for pending method work even after target replay
    /// reaches the accepted boundary.
    fn between(&self, id: RequestId) -> Option<(&Record, &Generation)> {
        let request = self.requests.get(&id)?;
        Some((&request.record, request.state.settled()?))
    }

    /// Retain the request's reconciled state at a planned branch point it
    /// has reached: the recurrent bank and method state there, sharing every
    /// history row before it with the request itself. Points it has passed
    /// (it resumed beyond them) or can no longer reach are dropped.
    fn retain_branch_point(&mut self, id: RequestId) -> Result<(), RequestError> {
        let Some((record, generation)) = self.between(id) else {
            return Ok(());
        };
        let Some(prefix) = record.prefix.as_ref() else {
            return Ok(());
        };
        if prefix.branches.is_empty() {
            return Ok(());
        }
        let resident = generation.resident_position();
        let live = generation.finish_reason().is_none() && generation.is_resident();
        let reached = live && prefix.branches.contains(&resident);
        let is_user_branch = prefix.user_branch == Some(resident);
        let branches = &mut self.requests.get_mut(&id).unwrap().record.prefix.as_mut().unwrap().branches;
        if live {
            branches.retain(|&branch| branch > resident);
        } else {
            branches.clear();
        }
        if reached {
            let point = if is_user_branch {
                CachePoint::UserBranch
            } else {
                CachePoint::Branch
            };
            self.cache_prefix(id, point)?;
        }
        Ok(())
    }

    /// Cache the request's reconciled state as the prefix of its path ending
    /// where that state does: a chain it holds concludes first, its state
    /// the one its reconciled chunks reached, and the prefix's position is
    /// read from the state then. The generation's resident position, which
    /// advanced as those chunks reconciled, is the same.
    fn cache_prefix(&mut self, id: RequestId, point: CachePoint) -> Result<(), RequestError> {
        if self.domain.chain_holder() == Some(id) {
            self.domain.conclude_chain().map_err(classify_domain_error)?;
        }
        let state = self
            .domain
            .resume_state(id)
            .map_err(invariant("prefix retention"))?;
        let position = state.position();
        let Some(Request {
            state: State::Between(generation, _),
            ..
        }) = self.requests.get(&id)
        else {
            return Ok(());
        };
        if generation.resident_position() != position {
            return Err(invariant("prefix retention")(
                "cached prefix state differs from its path position".into(),
            ));
        }
        let method = generation
            .method_checkpoint()
            .map_err(invariant("prefix retention"))?;
        let outcome = self
            .prefix_cache
            .borrow_mut()
            .retain(PrefixPath::of(generation), position, point, std::rc::Rc::new(state), method)
            .map_err(invariant("prefix retention"))?;
        if let Some(retained_id) = outcome.id() {
            if let Some(prefix) = self
                .requests
                .get_mut(&id)
                .and_then(|request| request.record.prefix.as_mut())
            {
                prefix.last_retained = Some(retained_id);
                if !prefix.retained.contains(&retained_id) {
                    prefix.retained.push(retained_id);
                }
            }
        }
        if outcome.inserted() {
            let held = self.held_entries(None);
            let domain = &self.domain;
            // The state every holder occupies, the cached prefixes included,
            // read from the stores as each release drops its entry.
            self.prefix_cache
                .borrow_mut()
                .release_beyond_workload(&held, || domain.state_bytes().occupied());
            // On elastic-banked loads (including high-context `512K` rungs whose
            // static `workload_state_bytes` exceeds free headroom beside the
            // bank), settle state and trim unspared older/periodic checkpoints
            // whenever retaining this entry pushed holdings past the bank hold
            // ceiling so retained prefixes never force live experts to SSD.
            if self.domain.expert_residency().is_ok_and(|r| r.is_some()) {
                self.domain.settle_state();
                while self.domain.prefix_exceeds_bank_headroom()
                    && self.prefix_cache.borrow_mut().release_unspared(&held)
                {
                    self.domain.settle_state();
                }
            }
        }
        Ok(())
    }

    /// Retain the request's prompt one row before its end (see
    /// [`prompt_boundary`]): the deepest point a request with the same prompt
    /// can resume from, since it must compute the row it samples from.
    fn retain_prefill_boundary(&mut self, id: RequestId) -> Result<(), RequestError> {
        let Some((record, generation)) = self.between(id) else {
            return Ok(());
        };
        let Some(boundary) = prompt_boundary(record, generation) else {
            return Ok(());
        };
        if ended(generation)
            || generation.resident_position() != boundary
            || !generation.is_resident()
        {
            return Ok(());
        }
        self.cache_prefix(id, CachePoint::PromptBoundary)?;
        self.requests.get_mut(&id).unwrap().record.prefix.as_mut().unwrap().prefill_retained = true;
        Ok(())
    }

    /// Cache a finished request's whole path, prompt and reply, or a stopped
    /// one's as far as its state reached: the next turn of a conversation
    /// extends it, and a client that stops a request and sends the
    /// conversation again resumes where it stopped.
    fn retain_terminal(&mut self, id: RequestId) -> Result<(), RequestError> {
        let Some((record, generation)) = self.between(id) else {
            return Ok(());
        };
        if !record
            .prefix
            .as_ref()
            .is_some_and(|prefix| prefix.terminal_retention == TerminalRetention::Pending)
            || !generation.is_resident()
        {
            return Ok(());
        }
        match generation.finish_reason() {
            // A completed request's whole path, once its state is reconciled
            // to it (`owes_reconciliation`).
            Some(FinishReason::Stop | FinishReason::Length | FinishReason::Context) => {
                if generation.resident_position() != generation.reconciled_position() {
                    if generation.pending_reconciliation().is_some() {
                        return Ok(());
                    }
                    return Err(invariant("prefix retention")(
                        "terminal numerical state is not reconciled at the accepted boundary".into(),
                    ));
                }
            }
            // A stopped request's work is the rows its state holds, cached
            // where it reached without computing more, where a request can
            // resume from it (`resumes_from_stop`).
            Some(FinishReason::Cancelled) => {
                let position = generation.resident_position();
                let resumable = generation
                    .method_checkpoint()
                    .is_ok_and(|method| resumes_from_stop(generation.layout(), position, &method));
                if !resumable {
                    return Ok(());
                }
            }
            _ => return Ok(()),
        }
        self.cache_prefix(id, CachePoint::Terminal)?;
        self.requests.get_mut(&id).unwrap().record.prefix.as_mut().unwrap().terminal_retention =
            TerminalRetention::Retained;
        Ok(())
    }

    /// Drain round members' accepted output into their reserved permits, so
    /// publication overlaps the next submission.
    fn publish_members(&mut self, round: &mut Round) {
        let mut closed = Vec::new();
        for (&id, member) in round.members.iter_mut() {
            if let Member {
                record,
                state: Membership::Generation(generation),
            } = member
            {
                if Self::drain(record, generation) {
                    closed.push(id);
                }
            }
        }
        // A closed receiver releases its request.
        for id in closed {
            if let Some(Member { mut record, state }) = round.members.remove(&id) {
                let mut generation = state.terminate(true);
                generation.discard_output();
                record.release_publication();
                round.members.insert(
                    id,
                    Member {
                        record,
                        state: Membership::Generation(generation),
                    },
                );
            }
        }
    }

    /// Drain accepted output into reserved permits. Returns whether the
    /// receiver has closed.
    fn drain(record: &mut Record, generation: &mut Generation) -> bool {
        record
            .publication
            .as_mut()
            .is_some_and(|publication| publication.drain(generation))
    }

    /// Publish every request outside the pipeline, and retire the ones with
    /// nothing left for their host.
    fn publish_ready(&mut self) -> Result<(), RequestError> {
        let ids = self.requests.keys().copied().collect::<Vec<_>>();
        for id in ids {
            let request = self.requests.get_mut(&id).expect("listed request");
            let State::Between(generation, _) = &mut request.state else {
                continue;
            };
            if Self::drain(&mut request.record, generation) {
                self.terminate_request(id, true);
            }
            let request = &self.requests[&id];
            let Some(generation) = request.state.settled() else {
                continue;
            };
            let record = &request.record;
            let finished = generation.finish_reason().is_some()
                && record.publication.as_ref().is_none_or(|publication| !publication.has_pending())
                && generation.output_len() == 0
                && !owes_reconciliation(record, generation);
            if !finished {
                continue;
            }
            self.retain_terminal(id)?;
            let request = self.requests.get_mut(&id).expect("listed request");
            let State::Between(generation, _) = &request.state else {
                continue;
            };
            let record = &mut request.record;
            if let Some(publication) = record.publication.take() {
                match generation.finish_reason().expect("terminal generation") {
                    FinishReason::Failed => publication.sender.fail(record.error.clone().unwrap_or_else(|| {
                        RequestError::Invariant(InvariantError {
                            context: "service request",
                            detail: "failed without a classified cause".into(),
                        })
                    })),
                    finish => publication.sender.complete(
                        finish,
                        generation.detailed_usage(),
                        generation.method_identity().to_owned(),
                        record.clock.timings(Instant::now()),
                    ),
                }
            }
            self.retire(id)?;
        }
        Ok(())
    }

    /// Close a terminal request's executor state and forget it.
    fn retire(&mut self, id: RequestId) -> Result<(), RequestError> {
        if let Some(request) = self.requests.get(&id) {
            let gen = request.state.generation();
            if gen.is_adaptive_draft() {
                if let Some(stats) = gen.draft_runtime_stats() {
                    self.last_adaptive_yield_signal = Some(perchcore_executor::DrafterYieldSignal {
                        plain_streak: stats.plain_streak,
                        draft_streak: stats.neural_streak,
                        draft_tps: stats.draft_tps,
                        plain_seconds: stats.plain_seconds,
                    });
                }
            }
            gen.log_draft_summary(id, self.domain.drafter_is_runtime_yielded());
            if request.record.error.is_some() {
                self.invalidate_failed_prefixes(id);
            }
        }
        self.domain.close(id).map_err(invariant("request retirement"))?;
        let request = self.requests.remove(&id).expect("retiring a terminal request");
        request.record.retirement.retire();
        self.epoch.advance();
        Ok(())
    }

    /// Whether `request` can be evicted now: live and resident outside a
    /// round, its state no flight's: between rounds, its pending work
    /// unsubmitted, or its round parked on memory, which eviction discards
    /// for it to replay (`StartedRound::evicted`). A round's members are
    /// out of the map, and a finished request keeps its state until it
    /// retires. Without the parked, two requests each parked on the
    /// other's memory would wait on each other.
    fn can_evict(request: &Request) -> bool {
        let live = |generation: &Generation| generation.is_resident() && generation.finish_reason().is_none();
        match &request.state {
            State::Between(generation, Stage::Ready | Stage::AwaitingCredit | Stage::Pending(..)) => live(generation),
            // Parked on memory: its round's next operation is unsubmitted,
            // so its state is no flight's.
            State::Parked(started, ..) => live(started.generation()),
            State::Between(_, Stage::AwaitingPrefix { .. } | Stage::NonResident(_)) => false,
        }
    }

    /// The one eviction: `sequences`, each evictable now, have their state
    /// released and wait non-resident, a preemption owed.
    fn evict(&mut self, sequences: &[RequestId]) -> Result<(), DomainError> {
        self.domain.release_state(sequences).map_err(release_invariant("preemption"))?;
        self.evicted(sequences)
    }

    fn solo_memory_wait_expired(&self, since: u64) -> bool {
        let timeout_ns = u64::try_from(SOLO_MEMORY_WAIT_TIMEOUT.as_nanos()).unwrap_or(u64::MAX);
        self.now.saturating_sub(since) >= timeout_ns
    }

    /// Remaining duration until the earliest unexpired solo `WaitsOn::Memory`
    /// wait times out, if any request is waiting without a progressing peer.
    fn solo_memory_wait_remaining(&self) -> Option<Duration> {
        let timeout_ns = u64::try_from(SOLO_MEMORY_WAIT_TIMEOUT.as_nanos()).unwrap_or(u64::MAX);
        self.requests
            .values()
            .filter_map(|request| {
                let since = request.record.solo_memory_wait_since?;
                matches!(
                    request.state.wait(),
                    Some(Wait { at, on: WaitsOn::Memory }) if !self.epoch.changed_since(at)
                )
                .then(|| Duration::from_nanos(timeout_ns.saturating_sub(self.now.saturating_sub(since))))
            })
            .min()
    }

    /// Bound `WaitsOn::Memory` parking when no other progressing request holds
    /// state to free memory:
    /// - If another request is progressing (`progressing_state_beside`), clear
    ///   `solo_memory_wait_since` (legitimate queueing behind active work).
    /// - Otherwise, track `solo_memory_wait_since` from the first solo wait and
    ///   once [`SOLO_MEMORY_WAIT_TIMEOUT`] elapses while the wait still stands
    ///   unexpired, fail the request cleanly with retryable
    ///   [`memory_pressure_timeout_error`] so `publish_ready` delivers HTTP 503
    ///   `insufficient_memory` instead of hanging silently forever (#698).
    fn expire_solo_memory_waits(&mut self) {
        let waiting_ids: Vec<RequestId> = self
            .requests
            .iter()
            .filter_map(|(&id, request)| {
                matches!(
                    request.state.wait(),
                    Some(Wait { at, on: WaitsOn::Memory }) if !self.epoch.changed_since(at)
                )
                .then_some(id)
            })
            .collect();
        let now = self.now;
        let timeout_ns = u64::try_from(SOLO_MEMORY_WAIT_TIMEOUT.as_nanos()).unwrap_or(u64::MAX);
        for id in waiting_ids {
            let has_peer = self.progressing_state_beside(&BTreeSet::from([id]));
            let (since, expired) = {
                let Some(request) = self.requests.get_mut(&id) else {
                    continue;
                };
                if has_peer {
                    request.record.solo_memory_wait_since = None;
                    continue;
                }
                let since = *request.record.solo_memory_wait_since.get_or_insert(now);
                (since, now.saturating_sub(since) >= timeout_ns)
            };
            if !expired {
                continue;
            }
            let Request { mut record, state } = self.requests.remove(&id).expect("waiting request");
            record.solo_memory_wait_since = None;
            let mut generation = match state {
                State::Between(generation, _) => generation,
                State::Parked(round, ..) => round.fail(),
            };
            tracing::warn!(
                request = ?id,
                waited_ms = now.saturating_sub(since) / 1_000_000,
                admission_waits = self.memory.admission_waits,
                "solo memory wait timed out without progressing peers; returning retryable insufficient_memory"
            );
            fail_generation(&mut record, &mut generation, memory_pressure_timeout_error());
            self.requests.insert(
                id,
                Request {
                    record,
                    state: State::Between(generation, Stage::Ready),
                },
            );
        }
    }

    /// An idle owner never holds a request waiting on memory nothing can
    /// free: with no other progressing request holding state, no reading owed
    /// and no change under way (a bank resize begun, graph slots releasing),
    /// no epoch advance can come, so a wait on memory standing then is an
    /// invariant violation, never a silent park.
    fn check_no_unwakeable_wait(&self) {
        let under_way = self.memory.worker_rereading
            || self.memory.tiers.iter().any(|tier| tier.began.is_some())
            || self.domain.releasing_slots();
        if under_way {
            return;
        }
        for (id, request) in &self.requests {
            if let Some(Wait { at, on: WaitsOn::Memory }) = request.state.wait() {
                assert!(
                    self.epoch.changed_since(at)
                        || self.progressing_state_beside(&BTreeSet::from([*id])),
                    "invariant violated: an idle owner holds {id:?} waiting on memory that nothing under way can free"
                );
            }
        }
    }

    /// Whether a request other than `own` holds state on the device's ledger
    /// and is not parked on an unexpired memory wait: one in a flight, in
    /// the current round, or outside it and still able to run, drain, or
    /// retire to advance `self.epoch` and free memory.
    fn progressing_state_beside(&self, own: &BTreeSet<RequestId>) -> bool {
        let mut excluded = own.clone();
        for (&id, request) in &self.requests {
            if matches!(
                request.state.wait(),
                Some(Wait { at, on: WaitsOn::Memory }) if !self.epoch.changed_since(at)
            ) {
                excluded.insert(id);
            }
        }
        self.domain.holds_state_beside(&excluded)
    }

    /// Whether a request outside `group_` holds memory whose release would
    /// let it in: one holding state that is still progressing, between
    /// rounds, in this round or in a flight
    /// ([`Self::progressing_state_beside`]). A claim short beside one waits
    /// for it to end; with none, nothing of ours can free memory for it, and
    /// it fails.
    fn others_stand(&self, group_: &OperationGroup) -> bool {
        let own = group_.operations().iter().map(Operation::request).collect::<BTreeSet<_>>();
        self.progressing_state_beside(&own)
    }

    /// Mark `set`, whose state was just released, evicted: each waits
    /// non-resident, a preemption owed.
    fn evicted(&mut self, set: &[RequestId]) -> Result<(), DomainError> {
        for &id in set {
            let Request { mut record, state } = self.requests.remove(&id).expect("an evicted request");
            record.preemption_debt = record.preemption_debt.saturating_add(1);
            if let Some(prefix) = record.prefix.as_mut() {
                prefix.last_retained = None;
            }
            // A round parked on memory is discarded with its state: the
            // request replays from its committed history.
            let generation = match state {
                State::Between(mut generation, _) => {
                    generation.evicted().map_err(release_invariant("preemption"))?;
                    generation
                }
                State::Parked(started, ..) => started.evicted().map_err(release_invariant("preemption"))?,
            };
            self.requests.insert(
                id,
                Request {
                    record,
                    state: State::Between(generation, Stage::NonResident(None)),
                },
            );
        }
        self.epoch.advance();
        Ok(())
    }
}

impl<F: ProgramFamily> MemoryHost for Service<F> {
    type Family = F;

    fn domain(&mut self) -> &mut ExecutorDomain<F> {
        &mut self.domain
    }

    fn memory(&mut self) -> &mut BetweenFlights {
        &mut self.memory
    }

    fn now(&self) -> u64 {
        self.now
    }

    fn completion(&self) -> perchcore_executor::CompletionWake {
        self.wakes.completion()
    }

    fn advance_epoch(&mut self) {
        self.epoch.advance();
    }

    fn unload(&mut self) {
        tracing::error!(requests = self.requests.len(), "unloading the model: a real memory shortage persists with nothing of ours pending");
        self.unloaded = true;
        self.terminalize_all(
            RequestError::ModelUnloaded {
                cause: ModelUnloadCause::MemoryPressure,
            },
            None,
        );
    }

    fn sync_pinned_prefixes(&self) {
        Service::sync_pinned_prefixes(self, None);
    }

    fn evict_owed_prefixes(&mut self) -> bool {
        let held = self.held_entries(None);
        let mut evicted = false;
        while self.domain.prefix_owed() > 0 && self.prefix_cache.borrow_mut().evict_one(&held) {
            self.domain.settle_state();
            evicted = true;
        }
        evicted
    }

    fn evict_one_prefix(&mut self) -> bool {
        let held = self.held_entries(None);
        if self.prefix_cache.borrow_mut().evict_one(&held) {
            self.domain.settle_state();
            true
        } else {
            false
        }
    }

    fn prefix_value(&self) -> Option<perchcore_executor::PrefixValuation> {
        self.prefix_cache.borrow().valuation()
    }

    /// Those that can be evicted now ([`Self::can_evict`]); a chain's
    /// holder between its chunks is kept: its eviction would conclude the
    /// chain (`ExecutorDomain::release_state`), dropping the chunks it has
    /// already launched.
    fn evictable(&self) -> BTreeSet<RequestId> {
        let holder = self.domain.chain_holder();
        self.requests.iter().filter(|(id, request)| Some(**id) != holder && Self::can_evict(request)).map(|(id, _)| *id).collect()
    }

    fn preempt(&mut self, sequences: &[RequestId]) -> Result<(), RequestError> {
        let evictable = self.evictable();
        assert!(sequences.iter().all(|id| evictable.contains(id)), "invariant violated: a relief names a request that cannot be evicted: {sequences:?}");
        self.evict(sequences).map_err(classify_domain_error)
    }

    fn evaluate_runtime_drafter_yield(&mut self, bindings: &mut StateBindings) -> Result<(), RequestError> {
        let plain_step = self.last_plain_step_seconds.take();
        let mut any_adaptive = false;
        let mut external_signal = None;
        for req in self.requests.values() {
            let gen = req.state.generation();
            if gen.is_adaptive_draft() {
                any_adaptive = true;
                if external_signal.is_none() {
                    if let Some(stats) = gen.draft_runtime_stats() {
                        let sig = perchcore_executor::DrafterYieldSignal {
                            plain_streak: stats.plain_streak,
                            draft_streak: stats.neural_streak,
                            draft_tps: stats.draft_tps,
                            plain_seconds: stats.plain_seconds,
                        };
                        self.last_adaptive_yield_signal = Some(sig);
                        external_signal = Some(sig);
                    }
                }
            }
        }
        // At a clean idle boundary (`self.requests.is_empty()`), consume the
        // last adaptive signal captured before request retirement so Trigger A
        // can yield unprofitable drafters without mid-request stalls.
        if external_signal.is_none() && self.requests.is_empty() {
            if let Some(sig) = self.last_adaptive_yield_signal.take() {
                any_adaptive = true;
                external_signal = Some(sig);
            }
        }
        if !any_adaptive && !self.domain.drafter_is_runtime_yielded() {
            return Ok(());
        }
        let yielded = self
            .domain
            .evaluate_drafter_yield(bindings, external_signal, plain_step)
            .map_err(classify_domain_error)?;
        for req in self.requests.values() {
            req.state.generation().observe_drafter_yielded(yielded);
        }
        Ok(())
    }

    fn sync_drafter_yielded(&self) {
        let yielded = self.domain.drafter_is_runtime_yielded();
        for req in self.requests.values() {
            req.state.generation().observe_drafter_yielded(yielded);
        }
    }
}

impl<F: ProgramFamily> Service<F> {
    fn sync_drafter_yielded_round(&self, round: &Round) {
        let yielded = self.domain.drafter_is_runtime_yielded();
        for member in round.members.values() {
            member.state.generation().observe_drafter_yielded(yielded);
        }
    }
}

enum Selected {
    Round(Round),
    /// Selection started no work but changed some request's state.
    Retry,
    Empty,
}

enum Residency {
    Resident(Generation, Vec<Operation>),
    Waiting(Generation, Wait),
    Failed(Generation),
}

/// Outcome of one capacity-relief pass ([`MemoryStep::relieve_capacity_step`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReliefStep {
    /// Relief freed memory synchronously (or evicted prefixes / emptied cache);
    /// retry the refused operation.
    Retry,
    /// Relief started an asynchronous release (e.g. idle graph slots or fenced
    /// state-pool blocks); wait on memory for completion.
    Pending,
    /// Nothing eligible remains to relieve the deficit.
    Exhausted,
}

/// Bounded retry cap for mid-submit capacity refusals relieved via
/// [`MemoryStep::relieve_capacity_step`] in [`Owner::advance`].
const MAX_SUBMIT_CAPACITY_RETRIES: usize = 5;

/// Minimum byte floor for escalated or unsized mid-submit capacity relief
/// (64 MiB): on multi-heap APUs and discrete GPUs where a single bank/table
/// block is tens of MiB and a cross-heap or driver `ENOMEM` deficit spans
/// hundreds of MiB, chipping away at 1 byte (unsized) or 97–256 KiB cannot
/// clear the deficit within [`MAX_SUBMIT_CAPACITY_RETRIES`].
const MIN_SUBMIT_RELIEF_FLOOR: u64 = 64 << 20;

/// Scale the reclaim ask on mid-submit byte refusals so a driver whose real
/// overcommit or cross-heap deficit is much larger than a single refused
/// allocation (for example a 256 KiB argument chunk, a 256 MiB Vulkan granule,
/// or an unsized `vkQueueSubmit2` `ENOMEM` under a multi-hundred-MiB GTT/WDDM
/// deficit) clears the deficit within [`MAX_SUBMIT_CAPACITY_RETRIES`] instead
/// of chipping away at 1 byte or 97–256 KiB until retries exhaust:
/// - non-byte resources (`StateRows`, `Workspace`, `Output`, `RecurrentBanks`)
///   stay unscaled;
/// - unsized byte refusals (`is_unspecified()`) escalate on ALL retries
///   (`retry >= 0`) from `floor << retry.min(4)` where `floor = block_unit.max(64 MiB)`;
/// - sized byte refusals try the exact deficit on `retry == 0`, then escalate
///   from `lacks.max(floor) << retry.min(4)` on `retry >= 1`.
fn escalated_submit_capacity(
    capacity: &perchcore_executor::CapacityError,
    retry: usize,
    block_unit: u64,
) -> perchcore_executor::CapacityError {
    if capacity.resource.measure() != perchcore_executor::ResourceMeasure::Bytes {
        return capacity.clone();
    }
    let floor = block_unit.max(MIN_SUBMIT_RELIEF_FLOOR);
    let scale = 1u64 << retry.min(4);
    if capacity.is_unspecified() {
        return perchcore_executor::CapacityError::new(
            capacity.resource,
            floor.saturating_mul(scale),
            0,
        );
    }
    if retry == 0 {
        return capacity.clone();
    }
    let base = capacity.lacks().max(floor);
    perchcore_executor::CapacityError::new(
        capacity.resource,
        base.saturating_mul(scale),
        0,
    )
}

/// What relieving a claim short of memory came to ([`relieve`]): its last
/// try, and whether a change of ours under way will free memory for it.
pub struct Relieved<T> {
    pub current: Result<T, DomainError>,
    pub pending: bool,
}

/// Combine prefix eviction with the domain's `release_yielded` outcome:
/// `Yielded::Pending` is preserved unconditionally so an async pool or slot
/// release is never overwritten with `Yielded::Released`.
fn combine_yielded(evicted_prefixes: bool, yielded: Yielded) -> Yielded {
    match (evicted_prefixes, yielded) {
        (true, Yielded::Nothing) => Yielded::Released { released: 0, returned: 0 },
        (_, yielded) => yielded,
    }
}
