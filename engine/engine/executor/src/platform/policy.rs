//! The engine's sole fit policy over the topology's stores, grants and
//! placements ([`Fit`]).
//!
//! Seismic's topology reports stores, their capacities, the access paths
//! executors place storage along and the grants on them, and a status sample
//! reads each store's headroom and what is left of each grant. No store
//! keeps a reserve here: the speed guarantee of the store's ledger is the
//! only reserve (`memory::ledger::Estimate::guarantee`), and this module
//! applies the topology to every store a load reaches:
//!
//! - Stable fit compares a workload with each store's capacity, bounded by
//!   the applicable process limits for host RAM and by the grants of the
//!   paths it is placed along. It uses no current free memory. An
//!   executor's stable fit for a storage kind is the sum along its
//!   placement of each grant within its store's fit, a store reached by
//!   several paths or executors counted once.
//! - A live claim takes at most each store's observed headroom, and along
//!   a placement each grant's remaining reading bounds it too.
//!
//! Host RAM is read as the OS gives it ([`seismic::HostSample`]): where a
//! cgroup or job limits the process, its total and supply are the limit's.
//! No figure here counts what the process holds: that is the memory
//! ledger's alone.

use seismic::{
    AccessPathId, DeviceTopology, Executor, ExecutorId, Contract, HostSample, ObservationError, Status,
    Store, StoreId, StoreKind,
};
use std::{
    collections::BTreeMap,
    fmt,
    time::{Duration, Instant},
};

/// Host RAM's fit as `host` reads it: its capacity within the binding
/// scope's total and any configured `user_cap`, and the OS's supply
/// ([`seismic::Supply`]) bounded by `user_cap` as headroom.
fn host_ram_fit(store: &Store, host: &HostSample) -> StoreFit {
    let os_total = host
        .total
        .saturating_add(host.user_reserve)
        .min(store.capacity().value);
    let physical_free = ((host.supply.signed_total() + i128::from(host.user_reserve))
        .max(0) as u64)
        .min(os_total);
    let mut capacity = store.capacity().value.min(host.total);
    let mut headroom = host.supply.total();
    if let Some(cap) = host.user_cap {
        capacity = capacity.min(cap);
        headroom = headroom.min(cap);
    }
    store_fit(store, capacity, headroom, physical_free, MemoryConstraint::HostRam)
}

/// `store`'s fit from its capacity within process limits and its headroom.
fn store_fit(
    store: &Store,
    capacity_bytes: u64,
    headroom_bytes: u64,
    physical_free_bytes: u64,
    constraint: MemoryConstraint,
) -> StoreFit {
    StoreFit {
        store: store.id(),
        capacity_bytes,
        headroom_bytes,
        physical_free_bytes,
        constraint,
    }
}

/// The bytes one round of the page-release probe takes and frees, at most
/// ([`page_release`]).
const PAGE_RELEASE_ROUND_BYTES: usize = 256 << 20;

/// The page-release probe's rounds a sample times back to back, and its
/// samples: one round alone varies twofold between runs on an idle
/// machine, the median over five samples of four does not
/// ([`page_release`]).
const PAGE_RELEASE_ROUNDS_PER_SAMPLE: usize = 4;
const PAGE_RELEASE_SAMPLES: usize = 5;

/// The rate a load releases memory at, measured and positive: a finished
/// release's bytes over the span they took to release (its wait for queued
/// steps apart, `ResizeTimes::releasing`), the slowest
/// measured; before any, the machine's page-release rate
/// ([`Self::of_machine`]).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct ReleaseRate(f64);

/// A release rate is finite by construction ([`ReleaseRate::new`]).
impl Eq for ReleaseRate {}

impl TryFrom<f64> for ReleaseRate {
    type Error = String;

    fn try_from(rate: f64) -> Result<Self, String> {
        match rate.is_finite() && rate > 0.0 {
            true => Ok(Self(rate)),
            false => Err(format!("a release rate is measured and positive, not {rate}")),
        }
    }
}

impl From<ReleaseRate> for f64 {
    fn from(rate: ReleaseRate) -> f64 {
        rate.0
    }
}

impl ReleaseRate {
    /// # Panics
    /// Where `bytes_per_second` is not a positive finite rate.
    pub fn new(bytes_per_second: f64) -> Self {
        Self::try_from(bytes_per_second).unwrap_or_else(|error| panic!("{error}"))
    }

    /// The rate the machine returns pages to the OS at, as a release is
    /// counted on to ([`page_release`]): a generic figure of the machine,
    /// measured once and kept ([`machine_rate`]).
    pub fn of_machine(machine: Option<(&std::path::Path, &DeviceTopology)>) -> Self {
        Self::new(page_release_rate(machine))
    }

    pub fn bytes_per_second(&self) -> f64 {
        self.0
    }
}

/// A rate the machine's figures keep: host RAM's page-release rate, a
/// volume's sequential write rate.
#[derive(serde::Serialize, serde::Deserialize)]
struct MachineRate {
    bytes_per_second: f64,
}

impl seismic::measure::Stored for MachineRate {
    const SCHEMA: &'static str = "machine-rate-v1";
}

/// The most bytes a stored [`MachineRate`] is read as.
const MACHINE_RATE_RECORD_BYTES: u64 = 4096;

/// A generic figure of the machine, measured once: where `figure` names a
/// kernel cache and the figure's key there, the rate its machine figures
/// (`KernelCache::machine_figures`) keep under that key, `measure`d and
/// stored there when they keep none, the key's lock held from the read to
/// the store, so a process asking meanwhile waits and takes this one's
/// figure, never measuring it again; elsewhere, `measure`d. A figure that
/// cannot be read is reported, and the rate `measure`d and stored over it;
/// one that cannot be stored, or a lock that cannot be taken, is reported.
/// `measure` reaches no machine figure: it would wait for itself.
pub(super) fn machine_rate<E>(
    figure: Option<(&std::path::Path, String)>,
    measure: impl FnOnce() -> Result<f64, E>,
) -> Result<f64, E> {
    let Some((cache, key)) = figure else { return measure() };
    let figures = crate::kernel_cache::KernelCache::machine_figures(cache);
    let mut measure = Some(measure);
    let mut found = None;
    let kept = figures.update(&key, MACHINE_RATE_RECORD_BYTES, |held: Option<MachineRate>| {
        if let Some(MachineRate { bytes_per_second }) = held.filter(|held| held.bytes_per_second.is_finite() && held.bytes_per_second > 0.0) {
            found = Some(Ok(bytes_per_second));
            return Err(());
        }
        let measured = measure.take().expect("an update runs its change once")();
        let stored = measured.as_ref().ok().map(|&bytes_per_second| MachineRate { bytes_per_second });
        found = Some(measured);
        stored.map(Some).ok_or(())
    });
    if let Err(error) = kept {
        tracing::warn!("machine figures: the {key} rate cannot be kept: {error}");
    }
    let measure = match (found, measure) {
        (Some(found), _) => return found,
        (None, Some(measure)) => measure,
        (None, None) => unreachable!("a change that ran found its rate"),
    };
    // The update ended before its change ran: the figure kept does not
    // read, and is stored over, unless its lock cannot be taken either.
    let bytes_per_second = measure()?;
    if let Err(error) = figures.store(&key, &MachineRate { bytes_per_second }, MACHINE_RATE_RECORD_BYTES) {
        tracing::warn!("machine figures: the {key} rate could not be stored: {error}");
    }
    Ok(bytes_per_second)
}

/// The host's identity in `topology` (`PhysicalIdentity::Host`): its CPU
/// as the OS reports it and its RAM, what a machine's figures are keyed by.
fn host_identity(topology: &DeviceTopology) -> Option<String> {
    topology.physical_devices().iter().find_map(|device| match device.identity() {
        seismic::PhysicalIdentity::Host { machine } => Some(machine.clone()),
        _ => None,
    })
}

/// The machine's page-release rate, kept under
/// `page-release-median:{host}` (named by its method, so a figure another
/// method stored is never read as its; [`machine_rate`]); the probe runs at most once
/// per process, bounded by half of host RAM's supply
/// (`seismic::host_sample`), so it never causes the pressure a release
/// relieves.
fn page_release_rate(machine: Option<(&std::path::Path, &DeviceTopology)>) -> f64 {
    static PROBED: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let key = machine.and_then(|(cache, topology)| Some((cache, format!("page-release-median:{}", host_identity(topology)?))));
    let probe = || {
        let room = seismic::host_sample().supply.total();
        let bound = usize::try_from(room / 2).unwrap_or(usize::MAX).max(4096);
        page_release(bound.min(PAGE_RELEASE_ROUND_BYTES))
    };
    machine_rate(key, || Ok::<_, std::convert::Infallible>(*PROBED.get_or_init(probe))).unwrap_or_else(|never| match never {})
}

/// The rate the machine returns pages to the OS at, as a release is
/// counted on to: one round discarded, then [`PAGE_RELEASE_SAMPLES`]
/// samples of [`PAGE_RELEASE_ROUNDS_PER_SAMPLE`] rounds back to back of
/// `bytes` each ([`page_round`]), the median sample's rate. A release is
/// help counted on, so a smaller rate is the safe side: the median, never
/// the fastest.
fn page_release(bytes: usize) -> f64 {
    page_round(bytes);
    let mut samples = (0..PAGE_RELEASE_SAMPLES)
        .map(|_| {
            let released = (0..PAGE_RELEASE_ROUNDS_PER_SAMPLE).map(|_| page_round(bytes)).sum::<Duration>();
            (PAGE_RELEASE_ROUNDS_PER_SAMPLE * bytes) as f64 / released.as_secs_f64().max(f64::MIN_POSITIVE)
        })
        .collect::<Vec<_>>();
    samples.sort_by(f64::total_cmp);
    samples[PAGE_RELEASE_SAMPLES / 2]
}

/// One round of the page-release probe: a byte written to every page of
/// `bytes` of new memory, then the memory freed, the free timed.
fn page_round(bytes: usize) -> Duration {
    let page = 4096;
    let layout = std::alloc::Layout::from_size_align(bytes, page).expect("the probe's layout");
    // SAFETY: a non-zero layout; every write lies within it, and it is
    // freed with the same layout.
    unsafe {
        let memory = std::alloc::alloc(layout);
        assert!(!memory.is_null(), "the page-release probe could not take {bytes} bytes");
        for offset in (0..bytes).step_by(page) {
            std::ptr::write_volatile(memory.add(offset), 1);
        }
        let started = Instant::now();
        std::alloc::dealloc(memory, layout);
        started.elapsed()
    }
}

/// Why fit could not answer: never a verdict that a demand does not fit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryPolicyError {
    /// A required observation is unavailable; missing observations never
    /// authorize allocation.
    Observation(ObservationError),
    /// The fit subject belongs to another topology revision.
    ForeignIdentifier,
    /// Storage demanded of an executor that places none of that kind: an
    /// unavailable executor.
    Unplaced {
        executor: ExecutorId,
        kind: Contract,
    },
}

impl fmt::Display for MemoryPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Observation(error) => error.fmt(f),
            Self::ForeignIdentifier => {
                f.write_str("fit subject belongs to another topology revision")
            }
            Self::Unplaced { executor, kind } => {
                write!(f, "executor {executor:?} places no {kind:?} storage")
            }
        }
    }
}

impl std::error::Error for MemoryPolicyError {}

/// True iff `executor`'s physical device shares host memory
/// ([`seismic::DeviceMemory::Host`]): CPU, Apple Silicon unified Metal, and
/// integrated CUDA/Vulkan APUs — even when an OS-unmanaged BIOS carve-out
/// (`dedicated >= raw_total`) omits a separate `HostRam` placement path (#492).
pub fn is_unified_host(topology: &DeviceTopology, executor: &Executor) -> bool {
    topology
        .physical_device(executor.physical())
        .is_some_and(|physical| physical.memory() == seismic::DeviceMemory::Host)
}

/// What a store holds for an executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainRole {
    /// The executor's device storage is placed on it.
    Allocation,
    /// Host-side work (staging, host tables) and nothing of device storage.
    Staging,
}

impl DomainRole {
    /// A store `executor`'s device storage is placed on holds its
    /// allocations; any other store it charges holds host-side work.
    pub fn of(topology: &DeviceTopology, executor: &Executor, store: StoreId) -> Self {
        let allocates = executor.paths(Contract::DeviceOnly).iter().any(|id| {
            topology
                .access_path(*id)
                .expect("placement belongs to its topology")
                .store()
                == store
        });
        if allocates {
            Self::Allocation
        } else {
            Self::Staging
        }
    }
}

/// What bounds a fit: a store's own room or an access path's grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryConstraint {
    /// Host RAM and its applicable process limits.
    HostRam,
    /// A device memory store: memory the OS does not manage.
    DeviceLocal,
    /// What the executor's driver lets this process place along an access
    /// path (CUDA's usable memory, a Vulkan heap's budget, Metal's working
    /// set), as reported and, where a reading exists, what is left of it.
    Grant,
    /// A volume's space available to this process.
    Volume,
}

impl fmt::Display for MemoryConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::HostRam => "host RAM",
            Self::DeviceLocal => "device memory",
            Self::Grant => "executor placement grant",
            Self::Volume => "volume space",
        })
    }
}

/// One store's fit: its capacity within process limits, what
/// metadata-only fit plans on, and its live headroom, what a live claim
/// may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreFit {
    pub store: StoreId,
    /// The store's capacity, host RAM's within its binding scope.
    pub capacity_bytes: u64,
    /// What a live claim may take: host RAM's supply, a volume's space, a
    /// device memory's capacity, each within what is left of its grants.
    pub headroom_bytes: u64,
    /// Observed free bytes of the store before user-configured `max_bytes` /
    /// `reserve_bytes` caps, for accurate physical memory attribution (`used = total - free`).
    pub physical_free_bytes: u64,
    /// What bounds the store's room.
    pub constraint: MemoryConstraint,
}

/// What an executor's placement of one storage kind holds, stable and live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacementFit {
    /// Along the placement, each grant within its store's stable fit.
    pub stable_bytes: u64,
    /// Along the placement, what is left of each grant within its store's
    /// live ceiling: what a live claim may take.
    pub ceiling_bytes: u64,
}

/// Whether fit plans on stable capacity or on live headroom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitMode {
    /// Capacity within process limits and grants: no current free memory.
    Stable,
    /// Observed headroom and what is left of each grant.
    Live,
}

/// Bytes of one storage kind on one executor. Demands are placed in order,
/// sharing store and path budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageDemand {
    /// The executor whose placement the bytes go along.
    pub executor: ExecutorId,
    /// The storage kind, whose placement it is.
    pub kind: Contract,
    pub bytes: u64,
}

/// A demand that does not fit, by the store where it ran out of room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitRefusal {
    /// The last store the demand reached.
    pub store: StoreId,
    /// The demand's bytes.
    pub required_bytes: u64,
    /// Its bytes no store or grant had room for.
    pub missing_bytes: u64,
    /// What ran out: the store's room or a grant.
    pub constraint: MemoryConstraint,
}

/// Where a demand's bytes landed, and what of it did not fit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DemandFit {
    /// The bytes placed in each store, in store order.
    pub placed: Vec<(StoreId, u64)>,
    /// Each demand some of whose bytes did not fit.
    pub refused: Vec<FitRefusal>,
}

impl DemandFit {
    /// Whether every byte of the demand was placed.
    pub fn fits(&self) -> bool {
        self.refused.is_empty()
    }
}


/// The sole interpretation of stores and grants for engine fit questions.
pub struct Fit<'a> {
    topology: &'a DeviceTopology,
    status: &'a Status,
    /// The reserves of the volumes this process writes, where it reads them.
    volumes: Option<&'a super::VolumeReserves>,
}

impl<'a> Fit<'a> {
    /// Fit over `topology`'s stores and grants as `status` reads them.
    pub fn new(topology: &'a DeviceTopology, status: &'a Status) -> Self {
        Self { topology, status, volumes: None }
    }

    /// This fit, reading volumes against `volumes`' reserves: a volume
    /// this process does not write keeps nothing free for it.
    pub fn with_volumes(self, volumes: &'a super::VolumeReserves) -> Self {
        Self { volumes: Some(volumes), ..self }
    }

    /// Store `id`'s fit: its capacity, host RAM's within its binding scope,
    /// and its headroom within what is left of every grant on it: host
    /// RAM's supply, a volume's space less the margin its writer keeps, a
    /// device memory's capacity (what the process holds there is its
    /// ledger's).
    pub fn store(&self, id: StoreId) -> Result<StoreFit, MemoryPolicyError> {
        let store = self
            .topology
            .store(id)
            .ok_or(MemoryPolicyError::ForeignIdentifier)?;
        let (constraint, margin, headroom_bytes, user_cap) = match store.kind() {
            StoreKind::HostRam => return Ok(host_ram_fit(store, &self.status.sample.host)),
            StoreKind::DeviceMemory(physical_id) => {
                let is_own = self
                    .topology
                    .physical_device(*physical_id)
                    .is_some_and(|p| p.memory() == seismic::DeviceMemory::Own);
                let limit = self.status.sample.memory_limits.for_store(self.topology, id);
                let reserve = if is_own {
                    limit.reserve_bytes.unwrap_or(0)
                } else {
                    0
                };
                (
                    MemoryConstraint::DeviceLocal,
                    reserve,
                    store.capacity().value,
                    limit.max_bytes,
                )
            }
            // A volume keeps the margin its writes need (`super::volume`),
            // and none where this process writes nothing.
            StoreKind::Volume(volume) => (
                MemoryConstraint::Volume,
                self.volumes.and_then(|volumes| volumes.margin(volume)).unwrap_or(0),
                self.status.volume_space(id).map_err(MemoryPolicyError::Observation)?,
                None,
            ),
        };
        // A store's own figure knows only this process; what is left of a
        // grant on it is the driver's, which other processes' memory lowers.
        let headroom_bytes = self
            .topology
            .access_paths()
            .iter()
            .filter(|path| path.store() == id && self.status.sample.executors.contains(&path.executor()))
            .filter_map(|path| self.status.grant_left(path))
            .try_fold(headroom_bytes, |least, left| match left {
                Ok(left) => Ok(least.min(left.value)),
                Err(error) => Err(MemoryPolicyError::Observation(error.clone())),
            })?;
        let physical_free = match store.kind() {
            StoreKind::DeviceMemory(_) => headroom_bytes,
            StoreKind::Volume(_) => headroom_bytes.saturating_sub(margin),
            StoreKind::HostRam => unreachable!("handled above"),
        };
        let mut capacity = store.capacity().value.saturating_sub(margin);
        let mut headroom = headroom_bytes.saturating_sub(margin);
        if let Some(cap) = user_cap {
            capacity = capacity.min(cap);
            headroom = headroom.min(cap);
        }
        Ok(store_fit(store, capacity, headroom, physical_free, constraint))
    }

    /// Host RAM's fit from a host sample alone, as [`Fit::store`] gives it
    /// from a whole status: for a reader that opens no executor, which has
    /// only `host`.
    pub fn host_ram(topology: &DeviceTopology, host: &HostSample) -> StoreFit {
        host_ram_fit(topology.host_ram(), host)
    }

    /// What access path `id`'s grant leaves a claim: the reported grant,
    /// within what a live reading says is left of it. An ungranted path is
    /// bounded by its store alone.
    fn grant(&self, id: AccessPathId, mode: FitMode) -> Result<u64, MemoryPolicyError> {
        let path = self
            .topology
            .access_path(id)
            .ok_or(MemoryPolicyError::ForeignIdentifier)?;
        let Some(grant) = path.grant() else {
            return Ok(u64::MAX);
        };
        let left = match mode {
            FitMode::Stable => grant.bytes.value,
            FitMode::Live => match self.status.grant_left(path) {
                Some(Ok(left)) => grant.bytes.value.min(left.value),
                Some(Err(error)) => return Err(MemoryPolicyError::Observation(error.clone())),
                // An unopened executor has only its reported stable grant.
                None => grant.bytes.value,
            },
        };
        Ok(left)
    }

    /// What `executor`'s placement of `kind` storage holds: the sum along
    /// its paths of each grant within its store's fit.
    pub fn placement(
        &self,
        executor: &Executor,
        kind: Contract,
    ) -> Result<PlacementFit, MemoryPolicyError> {
        self.storage_beside(executor, &[kind], &[])
    }

    /// What `executor`'s placements of `kinds` hold together beside the
    /// direct demands `direct`, which take their stores' room first. A
    /// store or grant several kinds reach is counted once.
    pub fn storage_beside(
        &self,
        executor: &Executor,
        kinds: &[Contract],
        direct: &[(StoreId, u64)],
    ) -> Result<PlacementFit, MemoryPolicyError> {
        let demands: Vec<_> = kinds
            .iter()
            .map(|&kind| StorageDemand {
                executor: executor.id(),
                kind,
                bytes: u64::MAX,
            })
            .collect();
        let available = |mode| -> Result<u64, MemoryPolicyError> {
            let (_, storage) = self.place(&demands, direct, mode)?;
            Ok(storage.into_iter().sum())
        };
        Ok(PlacementFit {
            stable_bytes: available(FitMode::Stable)?,
            ceiling_bytes: available(FitMode::Live)?,
        })
    }

    /// The host RAM demand of `staged` bytes that `executor`'s backend
    /// stages while it fills device storage. Transfer staging is in host
    /// RAM on every backend (§2.3), and every claim's staged bytes are part
    /// of its device storage demand. Where host RAM is a store of the
    /// executor's device placement ([`DomainRole::Allocation`]), that demand
    /// already holds them in host RAM; only where host RAM is the
    /// executor's staging store are they a host demand of their own.
    pub fn host_staging(&self, executor: &Executor, staged: u64) -> u64 {
        if is_unified_host(self.topology, executor) {
            0
        } else {
            staged
        }
    }

    /// Direct demands (host heap, staging, volume downloads) and executor
    /// storage share one budget per store and one budget per access grant.
    pub fn demand(
        &self,
        storage: &[StorageDemand],
        direct: &[(StoreId, u64)],
        mode: FitMode,
    ) -> Result<DemandFit, MemoryPolicyError> {
        self.place(storage, direct, mode).map(|(fit, _)| fit)
    }

    /// [`Self::demand`], with the bytes placed of each storage demand in
    /// order.
    fn place(
        &self,
        storage: &[StorageDemand],
        direct: &[(StoreId, u64)],
        mode: FitMode,
    ) -> Result<(DemandFit, Vec<u64>), MemoryPolicyError> {
        let room_of = |fit: &StoreFit| match mode {
            FitMode::Stable => fit.capacity_bytes,
            FitMode::Live => fit.headroom_bytes,
        };
        let is_unified_host_store = |store_id: StoreId| -> bool {
            self.topology.store(store_id).is_some_and(|s| match s.kind() {
                StoreKind::HostRam => true,
                StoreKind::DeviceMemory(phys) => self
                    .topology
                    .physical_device(*phys)
                    .is_some_and(|p| p.memory() == seismic::DeviceMemory::Host),
                StoreKind::Volume(_) => false,
            })
        };
        let mut unified_host_cap = self.status.sample.host.user_cap;
        let mut stores = BTreeMap::<StoreId, u64>::new();
        let mut grants = BTreeMap::<AccessPathId, u64>::new();
        let mut placed = BTreeMap::<StoreId, u64>::new();
        let mut placed_storage = Vec::with_capacity(storage.len());
        let mut refused = Vec::new();
        for &(store, bytes) in direct {
            let fit = self.store(store)?;
            let room = stores.entry(store).or_insert(room_of(&fit));
            let unified_bound = if is_unified_host_store(store) {
                unified_host_cap.unwrap_or(u64::MAX)
            } else {
                u64::MAX
            };
            let take = bytes.min(*room).min(unified_bound);
            *room -= take;
            if is_unified_host_store(store) {
                if let Some(cap) = unified_host_cap.as_mut() {
                    *cap = cap.saturating_sub(take);
                }
            }
            *placed.entry(store).or_default() += take;
            if take < bytes {
                refused.push(FitRefusal {
                    store,
                    required_bytes: bytes,
                    missing_bytes: bytes - take,
                    constraint: fit.constraint,
                });
            }
        }
        for demand in storage {
            let executor = self
                .topology
                .executor(demand.executor)
                .ok_or(MemoryPolicyError::ForeignIdentifier)?;
            let mut left = demand.bytes;
            let mut last = None;
            for &id in executor.paths(demand.kind) {
                let path = self
                    .topology
                    .access_path(id)
                    .expect("placement belongs to its topology");
                let fit = self.store(path.store())?;
                let room = stores.entry(path.store()).or_insert(room_of(&fit));
                let grant = grants.entry(id).or_insert(self.grant(id, mode)?);
                let unified_store = is_unified_host_store(path.store());
                let effective_room = if unified_store {
                    (*room).min(unified_host_cap.unwrap_or(u64::MAX))
                } else {
                    *room
                };
                let constraint = if effective_room <= *grant {
                    fit.constraint
                } else {
                    MemoryConstraint::Grant
                };
                let take = left.min(effective_room).min(*grant);
                *room -= take;
                *grant -= take;
                if unified_store {
                    if let Some(cap) = unified_host_cap.as_mut() {
                        *cap = cap.saturating_sub(take);
                    }
                }
                left -= take;
                *placed.entry(path.store()).or_default() += take;
                last = Some((path.store(), constraint));
                if left == 0 {
                    break;
                }
            }
            placed_storage.push(demand.bytes - left);
            if left != 0 {
                let (store, constraint) = last.ok_or(MemoryPolicyError::Unplaced {
                    executor: demand.executor,
                    kind: demand.kind,
                })?;
                refused.push(FitRefusal {
                    store,
                    required_bytes: demand.bytes,
                    missing_bytes: left,
                    constraint,
                });
            }
        }
        let fit = DemandFit {
            placed: placed.into_iter().collect(),
            refused,
        };
        Ok((fit, placed_storage))
    }
}

/// One fresh observation of a store an opened executor uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainReading {
    /// What the store holds for the executor.
    pub role: DomainRole,
    pub domain: StoreId,
    /// What a live claim may take: host RAM's supply, a volume's space, a
    /// device memory's capacity, each within what is left of its grants.
    pub headroom_bytes: u64,
    /// Observed free bytes before user-configured memory caps (`max_bytes` / `reserve_bytes`).
    pub physical_free_bytes: u64,
    /// The store across revisions, as other processes name it.
    pub identity: seismic::StoreIdentity,
    /// What bounds `headroom_bytes`.
    pub constraint: MemoryConstraint,
}

impl fmt::Display for DomainReading {
    /// The reading a claim's room was judged on.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} headroom {} bytes", self.constraint, self.headroom_bytes)
    }
}

/// Fresh store readings for the executor's placements and host-side work.
/// Allocation roles identify stores reached by device storage, not a
/// promise that device storage occupies only one store.
pub fn observe_domains(devices: &seismic::Devices, device: &seismic::Device) -> Result<Vec<DomainReading>, MemoryPolicyError> {
    let status = devices.device_status(device);
    domain_readings(device, &status)
}

/// Like [`observe_domains`], reconciling `HostRam`'s `physical_free_bytes`
/// against `host_estimate` so unwired/lapsed process pages in OS inactive
/// queues are never double-counted as free RAM (#614).
pub fn observe_domains_reconciled(
    devices: &seismic::Devices,
    device: &seismic::Device,
    host_estimate: &crate::memory::ledger::Estimate,
) -> Result<Vec<DomainReading>, MemoryPolicyError> {
    let status = devices.device_status(device);
    domain_readings_reconciled(device, &status, Some(host_estimate))
}

/// The readings of every store `device` places storage on, and host RAM.
pub(crate) fn domain_readings(device: &seismic::Device, status: &Status) -> Result<Vec<DomainReading>, MemoryPolicyError> {
    domain_readings_reconciled(device, status, None)
}

/// The readings of every store `device` places storage on and host RAM,
/// optionally reconciling `HostRam`'s `physical_free_bytes` against the host
/// ledger's resident memory (#614).
pub(crate) fn domain_readings_reconciled(
    device: &seismic::Device,
    status: &Status,
    host_estimate: Option<&crate::memory::ledger::Estimate>,
) -> Result<Vec<DomainReading>, MemoryPolicyError> {
    let topology = device.topology();
    let fit = Fit::new(topology, status);
    let reconciled_host_free = host_estimate.map(|est| {
        est.reconcile_host_physical_free(&status.sample.host, topology.host_ram().capacity().value)
    });
    let stores: std::collections::BTreeSet<_> = crate::memory::CLAIMED
        .iter()
        .flat_map(|kind| device.info().paths(*kind))
        .map(|id| {
            topology
                .access_path(*id)
                .expect("placement belongs to its topology")
                .store()
        })
        .chain(std::iter::once(topology.host_ram().id()))
        .collect();
    let readings: Result<Vec<_>, MemoryPolicyError> = stores
        .into_iter()
        .map(|store| {
            let reading = fit.store(store)?;
            let identity = topology
                .store_identity(store)
                .expect("observed store belongs to topology");
            let physical_free_bytes = match (&identity, reconciled_host_free) {
                (seismic::StoreIdentity::HostRam, Some(free)) => free,
                _ => reading.physical_free_bytes,
            };
            Ok(DomainReading {
                role: DomainRole::of(topology, device.info(), store),
                domain: store,
                headroom_bytes: reading.headroom_bytes,
                physical_free_bytes,
                identity,
                constraint: reading.constraint,
            })
        })
        .collect();
    // Opt-in investigation trace: the exact sample and readings that decide
    // the ceiling, rather than a sample taken again after a failed worker
    // has exited.
    if std::env::var_os("PERCHCORE_TRACE_MEMORY_BUDGET").is_some() {
        eprintln!(
            "perchcore-engine: memory budget pid={} device={} status={status:?} readings={readings:?}",
            std::process::id(),
            device.info().selector(),
        );
    }
    readings
}
