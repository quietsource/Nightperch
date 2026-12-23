//! Unified Copy-Engine-First `ExpertTransport`: the single owner of physical
//! Host-Tier <-> VRAM expert transfers across:
//!
//! 1. **Speculative decode lookahead (`LinkMover` staging into `MAP_STAGE`)**
//! 2. **On-demand decode DMA landing (`DecodeFront -> DMA -> DecodeBack`)**
//! 3. **Producer-enqueued prefill `HostTier -> Scratch` (+ seeded `Scratch -> Bank`) DMA**
//!
//! Placement (`Directory` / `Residency`) owns *where* experts live and when
//! slots are allocated or evicted; execution scheduling (`native_target.rs`)
//! owns graph submission order; `ExpertTransport` owns in-flight transfer
//! reservations, demand-joins-hint coalescing, slot lifetime pinning, fault
//! quarantine, and physical H2D/D2D copy execution.
//!
//! ## Progress & Lifetime Invariants
//!
//! - **Lock order:** `ExpertTransport` uses a short leaf mutex for metadata
//!   only. It NEVER acquires `Residency` and NEVER holds any lock across a
//!   CUDA driver call or wait. Zero `cuStreamWaitValue32`.
//! - **Demand joins in-flight hint:** When decode demand requests an expert
//!   whose `(group, layer, tier_record, source_generation)` is already in
//!   flight on the copy stream (or already landed in a pinned staging slot),
//!   demand attaches a [`ConsumerLease`] and reuses that transfer's
//!   `TransferSync` event and destination slot instead of issuing a duplicate
//!   PCIe copy.
//! - **Pinned lifetimes & safe cancellation:** Every active transfer pins
//!   `(source_generation, dest_slot)` through BOTH DMA completion AND release
//!   of the last attached consumer. Cancelling one consumer detaches only its
//!   own demand without recycling a pending DMA or freeing a slot another
//!   consumer still needs.
//! - **Partial enqueue fault quarantine:** If a hardware copy enqueue fails
//!   after reserving destination slots, every touched slot is quarantined so
//!   corrupt/partial bytes can never be joined or silently reused.

use super::Words;
use super::bank::Stores;
use crate::planning::{ExpertBankPlan, RecordTensors};
use seismic::{Device, Tensor, Transfer, TransferItem, TransferRun, TransferSync};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Identifies the logical expert payload being transferred.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ExpertKey {
    pub group: usize,
    pub layer: usize,
    pub expert: usize,
}

/// Identifies a specific host-tier source slot and its generation.
/// When a host-tier record is overwritten with a different expert, its
/// generation advances so stale transfers can never be joined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SourceRef {
    pub tier_record: usize,
    pub generation: u64,
}

/// Identifies a VRAM destination slot (`MAP_STAGE` ring or `DmaLanding`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DestSlot {
    pub group: usize,
    pub slot: usize,
}

/// Unique identifier for a tracked transfer in [`ExpertTransport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TransferId(pub u64);

/// A demand consumer's RAII lease pinning a transfer's `(source_generation, dest_slot)`.
///
/// Calling [`Self::cancel`], [`Self::release`], or dropping the lease detaches
/// ONLY this consumer's demand. The destination slot remains pinned until DMA
/// completes AND every attached consumer has detached.
#[derive(Debug)]
pub(crate) struct ConsumerLease {
    transport: Arc<ExpertTransport>,
    transfer_id: TransferId,
    consumer_id: u64,
    active: bool,
}

/// Cycle-free consumer pin token detached from a [`ConsumerLease`] so
/// [`DeferredD2h`] inside `ExpertTransport::registry` can retain a source
/// slot pin without holding `Arc<ExpertTransport>`.
#[derive(Clone, Copy, Debug)]
struct ConsumerPin {
    transfer_id: TransferId,
    consumer_id: u64,
}

impl ConsumerLease {

    /// Release this consumer's pin after it has finished reading the
    /// destination slot.
    pub(crate) fn release(mut self) {
        if self.active {
            self.active = false;
            self.transport.detach_consumer(self.transfer_id, self.consumer_id);
        }
    }

    /// Disarm this lease without detaching its consumer pin in `Registry`.
    /// Used when handing uncertain work to `ExpertTransport`'s retirement
    /// quarantine so the destination slot remains permanently pinned without
    /// creating an `Arc<ExpertTransport>` reference cycle.
    fn disarm(mut self) {
        self.active = false;
    }

    /// Convert this lease into a cycle-free [`ConsumerPin`] without releasing
    /// the underlying pin in `Registry`.
    fn into_pin(mut self) -> Option<ConsumerPin> {
        if self.active {
            self.active = false;
            Some(ConsumerPin {
                transfer_id: self.transfer_id,
                consumer_id: self.consumer_id,
            })
        } else {
            None
        }
    }
}

impl Drop for ConsumerLease {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.transport.detach_consumer(self.transfer_id, self.consumer_id);
        }
    }
}

/// Result of joining an existing in-flight or landed transfer.
pub(crate) struct JoinedTransfer {
    pub dest: DestSlot,
    /// `Some(sync)` while the transfer is still in flight on the copy engine;
    /// `None` once DMA has already completed (`Landed`).
    pub sync: Option<TransferSync>,
    pub lease: ConsumerLease,
}

/// A unified VRAM slot freshly landed by `DecodeDma` (`Record::DemandLanding`)
/// eligible for O(1) zero-recopy promotion (`DemandLanding -> Held`) once its
/// `DecodeBack` completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DemandSlot {
    pub group: usize,
    pub slot: usize,
    pub staged: Option<(usize, usize)>,
}

/// RAII guard tracking an active `land_decode_misses` flight in
/// `ExpertTransport::demand_in_flight`. Increments on entry and decrements
/// unconditionally on release or drop so `demand_active()` can never leak.
pub(crate) struct DemandFlightGuard {
    transport: Arc<ExpertTransport>,
}

impl DemandFlightGuard {
    fn new(transport: Arc<ExpertTransport>) -> Self {
        transport.demand_in_flight.fetch_add(1, Ordering::AcqRel);
        Self { transport }
    }
}

impl Drop for DemandFlightGuard {
    fn drop(&mut self) {
        self.transport.demand_in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Explicit lifecycle state of one batch inside an [`IssuedDemandBatch`]
/// transaction.
///
/// Enforces that only proven-unissued or proven-completed batches (before
/// `DecodeBack` submission) can return slots to `Directory`, while any
/// `PartiallyIssued` (mid-batch failure / unknown hardware state) or
/// timed-out/errored batch is unconditionally quarantined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DemandBatchState {
    /// Own-write slots claimed from `Directory`; no hardware copy call has
    /// started yet. Safe to abort immediately back to `Directory` without
    /// waiting on the copy stream.
    Unissued,
    /// Own-write hardware copy/record call was attempted and failed (or was
    /// interrupted mid-issue). Accepted copies may exist beyond the last
    /// recorded timeline value; these slots MUST be quarantined and NEVER
    /// freed early.
    PartiallyIssued,
    /// Own-write batch accepted by the copy stream at timeline `value`.
    /// Ordered prefix on this producer: waiting for `value` (`Ok(true)`)
    /// proves this batch and all earlier `Submitted` batches have finished
    /// writing, provided `DecodeBack` has not been submitted.
    Submitted { value: u64 },
    /// Joined an existing in-flight or landed transfer owned by another
    /// producer (`LinkMover` or another demand flight). Holds only reader
    /// pins (`ConsumerLease`); never owns the destination write or slot
    /// lifecycle.
    JoinedExisting,
    /// Terminal state: all leases detached or handed to retirement, and safe
    /// slots returned.
    Retired,
}

/// Soft ring-size cap on concurrent host-gated (`WAIT_VALUE_32`) decode flights
/// in the `DecodeReactor` ring.
///
/// `DirectBatch::replay` releases `HostGatedFlightGuard` via pooled
/// `cuEventQuery` instead of enqueueing per-flight `cuLaunchHostFunc` callbacks,
/// removing the 8-slot CUDA callback queue limit so a full decoder depth (e.g.
/// 48-64 streamed layers per step) never stalls mid-step in `wait_slot_reusable`.
pub(crate) const MAX_HOST_GATED_DECODE_SLOTS: usize = 64;

/// Compute the number of independent per-flight source-table slots
/// (`front_sources` + `back_sources` + `ready_slot`) owned by [`DecodeDmaState`]
/// from the model's streamed routed layer count and maximum concurrent in-flight
/// decode flights, bounded by `[1, MAX_HOST_GATED_DECODE_SLOTS]`.
///
/// When `streamed_layers <= MAX_HOST_GATED_DECODE_SLOTS`, rounds down to a
/// whole multiple of `streamed_layers` (at least `1x`, e.g. `40` for a
/// 40-layer model rather than `64`) so every layer hits the exact same
/// `DecodeSourceSlot` across consecutive tokens instead of rotating through
/// slots (`40 % 64 != 0`) and invalidating `DirectGraph` pointer bindings on
/// every token.
///
/// Generation-scoped leasing ensures a new flight never overwrites a slot while
/// an earlier flight's `DecodeHits` or `DecodeBack` is still reading it.
pub(crate) fn decode_source_slots_for(streamed_layers: usize, max_in_flight_flights: usize) -> usize {
    let layers = streamed_layers.max(1);
    let flights = max_in_flight_flights.max(1);
    let max_flights = (MAX_HOST_GATED_DECODE_SLOTS / layers).max(1);
    layers
        .saturating_mul(flights.min(max_flights))
        .clamp(1, MAX_HOST_GATED_DECODE_SLOTS)
}

/// One flight's pair of pinned host-mapped source tables:
/// - `front_sources`: write-once by `DecodeFront`, read-only by `DecodeHits` and host.
/// - `back_sources`: write-once by host in [`ExpertTransport::land_decode_misses`],
///   read-only by `DecodeBack`.
pub(in crate::experts) struct DecodeSourceSlot {
    pub front_sources: Tensor,
    pub front_sources_words: Words,
    /// Optional device-VRAM mirror of `front_sources` (`Some` on CUDA) so
    /// `routed_route_streamed`, `DecodeHits`, and `routed_down_project` read
    /// and write `front_sources` in GPU L2/VRAM; `routed_stage_host` mirrors
    /// it to host `front_sources` only when waking `DecodeReactor`.
    pub front_sources_dev: Option<Tensor>,
    pub back_sources: Tensor,
    pub back_sources_words: Words,
    /// Optional device-VRAM mirror of `back_sources` (`Some` on CUDA) so
    /// `DecodeBack` (`routed_gate_up_part`, `routed_down_project`,
    /// `routed_down_sited`) reads `back_sources` from GPU L2/VRAM instead of
    /// issuing ~150k uncached 4-byte PCIe reads per layer against host RAM.
    pub back_sources_dev: Option<Tensor>,
    /// Second-stage source table for Phase-B NVMe misses (Two-Stage Chunked
    /// `DecodeBack`): disjoint from `back_sources` (Phase-A HostTier misses)
    /// so `DecodeBack_Host` overlaps 100% with Phase-B NVMe + PCIe H2D.
    pub file_sources: Tensor,
    pub file_sources_words: Words,
    pub file_sources_dev: Option<Tensor>,
    pub ready_slot: Tensor,
    pub ready_slot_words: Words,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceSlotState {
    Free,
    Leased { generation: u64 },
    Quarantined { generation: u64 },
}

struct DecodeSourcePool {
    states: Vec<SourceSlotState>,
    next_slot: usize,
    next_generation: u64,
}

impl DecodeSourcePool {
    fn new(count: usize) -> Self {
        Self {
            states: vec![SourceSlotState::Free; count],
            next_slot: 0,
            next_generation: 0,
        }
    }

    fn acquire(&mut self) -> Option<(usize, u64)> {
        let len = self.states.len();
        for offset in 0..len {
            let slot = (self.next_slot + offset) % len;
            if self.states[slot] == SourceSlotState::Free {
                self.next_generation += 1;
                let generation = self.next_generation;
                self.states[slot] = SourceSlotState::Leased { generation };
                self.next_slot = (slot + 1) % len;
                return Some((slot, generation));
            }
        }
        None
    }

    fn is_leased(&self, slot: usize, generation: u64) -> bool {
        self.states.get(slot) == Some(&SourceSlotState::Leased { generation })
    }

    fn release(&mut self, slot: usize, generation: u64) {
        if self.states.get(slot) == Some(&SourceSlotState::Leased { generation }) {
            self.states[slot] = SourceSlotState::Free;
        }
    }

    fn quarantine(&mut self, slot: usize, generation: u64) {
        if self.states.get(slot) == Some(&SourceSlotState::Leased { generation }) {
            self.states[slot] = SourceSlotState::Quarantined { generation };
        }
    }

    /// Whether at least one slot is currently `Leased` (and thus expected to
    /// be released once its GPU flight retires) rather than permanently
    /// `Quarantined`.
    fn has_leased(&self) -> bool {
        self.states
            .iter()
            .any(|s| matches!(s, SourceSlotState::Leased { .. }))
    }
}

/// Generation-scoped RAII lease on one [`DecodeSourceSlot`] (`front_sources` +
/// `back_sources`). Prevents any subsequent flight from overwriting the slot
/// until its last reader (`DecodeHits` / `DecodeBack`) retires. Dropping an
/// active lease without explicit [`Self::release`] quarantines the slot so no
/// live GPU reader can ever race with a new flight.
pub(crate) struct DecodeSourceLease {
    transport: Arc<ExpertTransport>,
    slot: usize,
    generation: u64,
    active: bool,
}

/// Copyable `(slot, generation)` token derived from an active
/// [`DecodeSourceLease`], validated against `DecodeSourcePool::is_leased` on
/// every view lookup so a stale or released token can never access a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodeSourceToken {
    pub(crate) slot: usize,
    pub(crate) generation: u64,
}

impl DecodeSourceLease {
    pub(crate) fn slot(&self) -> usize {
        self.slot
    }

    pub(crate) fn token(&self) -> DecodeSourceToken {
        DecodeSourceToken { slot: self.slot, generation: self.generation }
    }

    /// Explicitly release this slot back to the pool once all GPU readers have
    /// retired.
    pub(crate) fn release(mut self) {
        if self.active {
            self.active = false;
            if let Some(dma) = &self.transport.decode {
                dma.pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .release(self.slot, self.generation);
                dma.pool_freed.notify_all();
            }
        }
    }

    /// Quarantine this slot permanently (non-blocking, panic-free) when a GPU
    /// reader's completion is unproven.
    pub(crate) fn quarantine(mut self) {
        if self.active {
            self.active = false;
            if let Some(dma) = &self.transport.decode {
                dma.pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .quarantine(self.slot, self.generation);
                dma.pool_freed.notify_all();
            }
        }
    }
}

impl Drop for DecodeSourceLease {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            if let Some(dma) = &self.transport.decode {
                dma.pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .quarantine(self.slot, self.generation);
                dma.pool_freed.notify_all();
            }
        }
    }
}

/// RAII pin keeping a resident VRAM hit record (`DestSlot`) protected against
/// eviction/reuse (`ExpertTransport::can_reuse_slot == false`) while
/// `DecodeHits` or `DecodeBack` is reading it. Dropping without explicit
/// [`Self::release`] quarantines the slot.
pub(crate) struct HitRecordLease {
    transport: Arc<ExpertTransport>,
    dest: DestSlot,
    pin_id: u64,
    active: bool,
}

impl HitRecordLease {
    pub(crate) fn release(mut self) {
        if self.active {
            self.active = false;
            let wake = {
                let mut reg = self.transport.registry.lock().unwrap_or_else(|e| e.into_inner());
                let unpinned = reg.release_hit_pin(self.dest, self.pin_id);
                unpinned && std::mem::take(&mut reg.unpin_waiter)
            };
            if wake {
                self.transport.notify_unpin();
            }
        }
    }

    pub(crate) fn quarantine(mut self) {
        if self.active {
            self.active = false;
            let mut reg = self.transport.registry.lock().unwrap_or_else(|e| e.into_inner());
            reg.quarantined.insert(self.dest);
        }
    }

    /// Release all active hit leases in a single `transport.registry` lock
    /// acquisition instead of locking once per distinct VRAM hit.
    pub(crate) fn release_all(transport: &ExpertTransport, leases: &mut Vec<Self>) {
        if leases.is_empty() {
            return;
        }
        let wake = {
            let mut reg = transport.registry.lock().unwrap_or_else(|e| e.into_inner());
            let mut any_unpinned = false;
            for mut lease in leases.drain(..) {
                if lease.active {
                    lease.active = false;
                    any_unpinned |= reg.release_hit_pin(lease.dest, lease.pin_id);
                }
            }
            any_unpinned && std::mem::take(&mut reg.unpin_waiter)
        };
        if wake {
            transport.notify_unpin();
        }
    }

    /// Quarantine all active hit leases in a single `transport.registry` lock
    /// acquisition.
    pub(crate) fn quarantine_all(transport: &ExpertTransport, leases: &mut Vec<Self>) {
        if leases.is_empty() {
            return;
        }
        let mut reg = transport.registry.lock().unwrap_or_else(|e| e.into_inner());
        for mut lease in leases.drain(..) {
            if lease.active {
                lease.active = false;
                reg.quarantined.insert(lease.dest);
            }
        }
    }
}

impl Drop for HitRecordLease {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let mut reg = self.transport.registry.lock().unwrap_or_else(|e| e.into_inner());
            reg.quarantined.insert(self.dest);
        }
    }
}

/// Whether `DecodeHits` and/or `DecodeBack` compute has been submitted to read
/// an [`IssuedDemandBatch`]'s source table, VRAM hit records, or landed/joined
/// slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ComputeUse {
    /// Neither `DecodeHits` nor `DecodeBack` has been submitted on the compute
    /// stream yet.
    BeforeBack,
    /// `DecodeHits` has been submitted on the compute stream (reading
    /// `front_sources` and VRAM hit records), while `DecodeBack` has not yet
    /// been submitted.
    HitsSubmitted,
    /// `DecodeBack` has been submitted on the compute stream to read these
    /// slots. Copy completion alone is insufficient until compute completes.
    BackSubmitted,
}

enum DemandBatchPayload {
    /// Own H2D write batch: owns the `DemandLanding` slots, `TransferId`s,
    /// owner leases, and source/destination tensor backing.
    OwnWrite {
        slots: Vec<DemandSlot>,
        transfer_ids: Vec<TransferId>,
        owner_leases: Vec<ConsumerLease>,
        backing: Vec<Tensor>,
        /// Set when a full-duplex D2H `copy_after` for this batch failed after
        /// possible issue (`!refused_before_issue()`), so source `owner_leases`
        /// stay quarantined across `abort()` and `retire_completed()`.
        d2h_uncertain: bool,
    },
    /// Joined existing transfer(s): holds only reader pins (`ConsumerLease`).
    Joined {
        reader_leases: Vec<ConsumerLease>,
    },
}

struct DemandBatch {
    state: DemandBatchState,
    payload: DemandBatchPayload,
}

/// Single-owner RAII transaction for one layer's on-demand decode DMA landing,
/// from first slot claim through `DecodeLanding` and final retirement.
///
/// - Tracks explicit per-batch states (`Unissued`, `PartiallyIssued`,
///   `Submitted`, `JoinedExisting`, `Retired`) and distinguishes own writes
///   from joined consumers.
/// - Retains source pins, destination backing, and reader pins until last use.
/// - Explicit `abort(...)` runs outside residency/queue locks and only returns
///   proven-safe slots to `Directory`.
/// - `Drop` hands any unretired/uncertain work to `ExpertTransport`'s
///   retirement quarantine without blocking or panicking.
/// - Happy path transfers ownership into [`DecodeLanding`] with zero extra
///   descriptor allocations and zero per-expert synchronization.
pub(crate) struct IssuedDemandBatch {
    transport: Arc<ExpertTransport>,
    layer: usize,
    sequence: u64,
    compute_use: ComputeUse,
    source_lease: Option<DecodeSourceLease>,
    hit_leases: Vec<HitRecordLease>,
    joined_syncs: Vec<TransferSync>,
    latest_dma_sync: Option<TransferSync>,
    io_flights: Vec<super::copies::DemandFlightGuard>,
    raw_holds: Vec<Arc<super::landing::RawH2dHold>>,
    pending_raw_h2d: Vec<PendingRawH2d>,
    pending_d2h: Vec<PendingD2hWarm>,
    batches: Vec<DemandBatch>,
    _flight: Option<DemandFlightGuard>,
}

impl IssuedDemandBatch {
    /// Start a new owning demand transaction for `(layer, sequence)`.
    pub(crate) fn new(transport: Arc<ExpertTransport>, layer: usize, sequence: u64) -> Self {
        let flight = DemandFlightGuard::new(Arc::clone(&transport));
        Self {
            transport,
            layer,
            sequence,
            compute_use: ComputeUse::BeforeBack,
            source_lease: None,
            hit_leases: Vec::new(),
            joined_syncs: Vec::new(),
            latest_dma_sync: None,
            io_flights: Vec::new(),
            raw_holds: Vec::new(),
            pending_raw_h2d: Vec::new(),
            pending_d2h: Vec::new(),
            batches: Vec::new(),
            _flight: Some(flight),
        }
    }

    /// Start a new owning demand transaction carrying a generation-leased
    /// [`DecodeSourceLease`] and recording whether `DecodeHits` was already
    /// submitted on the compute stream.
    pub(crate) fn with_source_lease(
        transport: Arc<ExpertTransport>,
        layer: usize,
        sequence: u64,
        source_lease: DecodeSourceLease,
        hits_submitted: bool,
    ) -> Self {
        let flight = DemandFlightGuard::new(Arc::clone(&transport));
        Self {
            transport,
            layer,
            sequence,
            compute_use: if hits_submitted {
                ComputeUse::HitsSubmitted
            } else {
                ComputeUse::BeforeBack
            },
            source_lease: Some(source_lease),
            hit_leases: Vec::new(),
            joined_syncs: Vec::new(),
            latest_dma_sync: None,
            io_flights: Vec::new(),
            raw_holds: Vec::new(),
            pending_raw_h2d: Vec::new(),
            pending_d2h: Vec::new(),
            batches: Vec::new(),
            _flight: Some(flight),
        }
    }

    /// Pin a resident VRAM hit record through `DecodeHits` / `DecodeBack`
    /// retirement.
    pub(crate) fn record_hit_lease(&mut self, lease: HitRecordLease) {
        self.hit_leases.push(lease);
    }

    /// Record a joined consumer lease (and optional cross-stream sync) for an
    /// existing transfer owned by another producer (`JoinedExisting`).
    pub(crate) fn record_joined(&mut self, lease: ConsumerLease, sync: Option<TransferSync>) {
        if let Some(sync) = sync {
            if !self.joined_syncs.iter().any(|seen| seen.same_batch(&sync)) {
                self.joined_syncs.push(sync);
            }
        }
        if let Some(DemandBatch {
            state: DemandBatchState::JoinedExisting,
            payload: DemandBatchPayload::Joined { reader_leases },
        }) = self.batches.iter_mut().find(|b| b.state == DemandBatchState::JoinedExisting)
        {
            reader_leases.push(lease);
        } else {
            self.batches.push(DemandBatch {
                state: DemandBatchState::JoinedExisting,
                payload: DemandBatchPayload::Joined { reader_leases: vec![lease] },
            });
        }
    }

    /// Claim an own-write batch in state `Unissued`, before any hardware copy
    /// call has started. Returns its batch index.
    pub(crate) fn claim_own_batch(
        &mut self,
        slots: Vec<DemandSlot>,
        transfer_ids: Vec<TransferId>,
        owner_leases: Vec<ConsumerLease>,
        backing: Vec<Tensor>,
    ) -> usize {
        let idx = self.batches.len();
        self.batches.push(DemandBatch {
            state: DemandBatchState::Unissued,
            payload: DemandBatchPayload::OwnWrite {
                slots,
                transfer_ids,
                owner_leases,
                backing,
                d2h_uncertain: false,
            },
        });
        idx
    }

    pub(crate) fn mark_d2h_uncertain(&mut self, idx: usize) {
        if let DemandBatchPayload::OwnWrite { d2h_uncertain, .. } = &mut self.batches[idx].payload {
            *d2h_uncertain = true;
        }
    }

    /// Take cycle-free source slot pins for batch `idx` when handing an
    /// unfinished D2H submission to `DeferredD2h`. Intentionally preserves
    /// `slots` so `abort()` / `retire_completed()` still hand those slots to
    /// `Directory`'s pin-aware `defer_demand_release` / `drain_demand_landings`
    /// path instead of stranding `Record::DemandLanding`.
    fn take_batch_source_pins(&mut self, idx: usize) -> Vec<ConsumerPin> {
        if let Some(batch) = self.batches.get_mut(idx) {
            if let DemandBatchPayload::OwnWrite { owner_leases, .. } = &mut batch.payload {
                return owner_leases
                    .drain(..)
                    .filter_map(ConsumerLease::into_pin)
                    .collect();
            }
        }
        Vec::new()
    }

    /// Transition an `Unissued` own-write batch to `PartiallyIssued` right
    /// before attempting the hardware copy/record call.
    pub(crate) fn begin_issue(&mut self, idx: usize) {
        let batch = &mut self.batches[idx];
        assert_eq!(batch.state, DemandBatchState::Unissued, "begin_issue requires Unissued batch");
        batch.state = DemandBatchState::PartiallyIssued;
    }

    /// Revert a `PartiallyIssued` own-write batch back to `Unissued` when
    /// `copy_synced` returned a pre-issue refusal (`TransferError::refused_before_issue`),
    /// proving zero copies of this batch reached the device stream so `abort`
    /// unwinds it through pin-aware release without quarantining it.
    pub(crate) fn mark_refused_before_issue(&mut self, idx: usize) {
        let batch = &mut self.batches[idx];
        assert_eq!(
            batch.state,
            DemandBatchState::PartiallyIssued,
            "mark_refused_before_issue requires PartiallyIssued batch"
        );
        batch.state = DemandBatchState::Unissued;
    }

    /// Borrow the source/destination backing tensors of an own-write batch
    /// (`[src0, dst0, src1, dst1, ...]`) to construct `TransferItem` runs
    /// without cloning.
    fn own_backing(&self, idx: usize) -> &[Tensor] {
        match &self.batches[idx].payload {
            DemandBatchPayload::OwnWrite { backing, .. } => backing,
            DemandBatchPayload::Joined { .. } => unreachable!("own_backing called on Joined batch"),
        }
    }

    /// Transition a `PartiallyIssued` own-write batch to `Submitted { value }`
    /// after the hardware copy stream accepted all copies and recorded `sync`.
    pub(crate) fn mark_submitted(&mut self, idx: usize, value: u64, sync: Option<TransferSync>) {
        let batch = &mut self.batches[idx];
        assert_eq!(batch.state, DemandBatchState::PartiallyIssued, "mark_submitted requires PartiallyIssued batch");
        if let Some(sync) = sync {
            if let DemandBatchPayload::OwnWrite { transfer_ids, .. } = &batch.payload {
                for &id in transfer_ids {
                    self.transport.attach_sync(id, sync.clone());
                }
            }
            self.latest_dma_sync = Some(sync);
        }
        batch.state = DemandBatchState::Submitted { value };
    }

    pub(crate) fn record_io_flight(&mut self, guard: super::copies::DemandFlightGuard) {
        self.io_flights.push(guard);
    }

    /// Track raw H2D staging holds and any unissued D2H tickets that must stay
    /// pinned until `sync` proves the raw H2D copy out of `StagingPool` has
    /// completed on `dma.transfer`.
    fn record_raw_h2d(
        &mut self,
        sync: D2hSync,
        holds: Vec<Arc<super::landing::RawH2dHold>>,
        unissued_d2h: Vec<super::landing::D2hWarmTicket>,
    ) {
        if holds.is_empty() && unissued_d2h.is_empty() {
            return;
        }
        self.pending_raw_h2d.push(PendingRawH2d {
            sync,
            holds,
            unissued_d2h,
        });
    }

    /// Whether any raw H2D or D2H warm submission still pins `StagingPool` /
    /// `HostTier` landing records that can retire before `DecodeBack`.
    fn has_pending_staging_release(&self) -> bool {
        !self.pending_raw_h2d.is_empty() || !self.pending_d2h.is_empty()
    }

    /// Non-blocking poll and immediate retirement of completed raw H2D holds
    /// and full-duplex D2H warm batches inside Phase B of `land_decode_misses`.
    ///
    /// Both `dma.transfer` (raw H2D + GPU repack) and `d2h_transfer` (VRAM ->
    /// HostTier) are independent transfer streams that complete without waiting
    /// on `FILE_ANSWER`, `land_gate`, `file_gate`, or `DecodeBack`. Retiring
    /// them as soon as their fences are reached releases `StagingPool` and
    /// `HostTier` landing records mid-step so requests whose cold misses exceed
    /// `StagingPool` (or `HostTier`) capacity never deadlock waiting for
    /// `FILE_ANSWER`.
    fn drain_completed_raw_and_d2h(&mut self) -> Result<bool, String> {
        if self.pending_raw_h2d.is_empty() && self.pending_d2h.is_empty() {
            return Ok(false);
        }
        let mut garbage = DecodeDropGarbage::default();
        let mut progressed = false;
        let mut fence_err: Option<String> = None;

        let mut remaining_raw = Vec::with_capacity(self.pending_raw_h2d.len());
        for entry in std::mem::take(&mut self.pending_raw_h2d) {
            if fence_err.is_some() {
                remaining_raw.push(entry);
                continue;
            }
            match entry.sync.is_reached() {
                Ok(true) => {
                    for hold in entry.holds {
                        garbage.landing_tensors.extend(hold.finish_unlanded_tensors());
                        garbage.raw_holds.push(hold);
                    }
                    for ticket in entry.unissued_d2h {
                        ticket.finish(false);
                    }
                    progressed = true;
                }
                Ok(false) => remaining_raw.push(entry),
                Err(err) => {
                    fence_err = Some(format!("decode raw H2D fence query failed: {err}"));
                    remaining_raw.push(entry);
                }
            }
        }
        self.pending_raw_h2d = remaining_raw;

        let mut remaining_d2h = Vec::with_capacity(self.pending_d2h.len());
        for warm in std::mem::take(&mut self.pending_d2h) {
            if fence_err.is_some() {
                remaining_d2h.push(warm);
                continue;
            }
            match warm.sync.is_reached() {
                Ok(true) => {
                    garbage.tensors.extend(warm._backing);
                    for ticket in warm.tickets {
                        ticket.finish(true);
                    }
                    progressed = true;
                }
                Ok(false) => remaining_d2h.push(warm),
                Err(err) => {
                    fence_err = Some(format!("decode D2H warm fence query failed: {err}"));
                    remaining_d2h.push(warm);
                }
            }
        }
        self.pending_d2h = remaining_d2h;

        if !garbage.is_empty() {
            self.transport.defer_drop(garbage);
        }
        if let Some(err) = fence_err {
            return Err(err);
        }
        Ok(progressed)
    }

    /// Record that `DecodeBack` has been submitted on the compute stream to
    /// read this transaction's slots. Copy completion alone is no longer
    /// sufficient to retire or free storage.
    pub(crate) fn mark_back_submitted(&mut self) {
        self.compute_use = ComputeUse::BackSubmitted;
    }

    pub(crate) fn compute_use(&self) -> ComputeUse {
        self.compute_use
    }

    /// Highest timeline value among all `Submitted` own-write batches on this
    /// producer. Proves only an ordered prefix of `Submitted` batches; never
    /// proves a `PartiallyIssued` batch that errored mid-issue.
    pub(crate) fn highest_submitted(&self) -> Option<u64> {
        self.batches
            .iter()
            .filter_map(|b| match b.state {
                DemandBatchState::Submitted { value } => Some(value),
                _ => None,
            })
            .max()
    }

    /// Explicitly abort this transaction outside all residency/queue locks.
    ///
    /// - If `DecodeBack` has already been submitted (`ComputeUse::BackSubmitted`),
    ///   copy completion alone is insufficient: all own writes and reader pins
    ///   are quarantined and zero slots are returned to `Directory`.
    /// - Otherwise (`ComputeUse::BeforeBack`):
    ///   - Waits once on [`Self::highest_submitted`] outside locks.
    ///   - `Unissued` batches return their slots to `abort_slots` immediately.
    ///   - `Submitted` batches return their slots ONLY if `wait_dma` returned
    ///     `Ok(true)`; on timeout (`Ok(false)`) or `Err(_)`, they are
    ///     quarantined with their backing/pins retained.
    ///   - `PartiallyIssued` batches are ALWAYS quarantined with their
    ///     backing/pins retained (never returned to `abort_slots`), even if
    ///     earlier `Submitted` batches completed.
    ///   - `JoinedExisting` batches release ONLY our own reader pins without
    ///     disturbing the writer or other readers.
    pub(crate) fn abort(
        &mut self,
        reason: &str,
        wait_dma: impl FnOnce(u64) -> Result<bool, String>,
        abort_slots: &mut impl FnMut(&[(usize, usize)]),
    ) {
        self.abort_with_hits_retired(reason, false, wait_dma, abort_slots);
    }

    /// Abort this transaction, additionally releasing `source_lease` and
    /// `hit_leases` when `compute_use == ComputeUse::HitsSubmitted` and the
    /// caller has proven `DecodeHits` completed on GPU (`hits_retired == true`).
    pub(crate) fn abort_with_hits_retired(
        &mut self,
        reason: &str,
        hits_retired: bool,
        wait_dma: impl FnOnce(u64) -> Result<bool, String>,
        abort_slots: &mut impl FnMut(&[(usize, usize)]),
    ) {
        let all_batches_retired = self.batches.iter().all(|b| b.state == DemandBatchState::Retired);
        if all_batches_retired
            && self.hit_leases.is_empty()
            && self.source_lease.is_none()
            && self.pending_raw_h2d.is_empty()
            && self.pending_d2h.is_empty()
            && self.raw_holds.is_empty()
        {
            self._flight.take();
            return;
        }
        if self.compute_use == ComputeUse::BackSubmitted {
            self.quarantine(reason);
            self.transport.drain_deferred_syncs();
            return;
        }

        let highest = self.highest_submitted();
        let prefix_proven = match highest {
            Some(value) => matches!(wait_dma(value), Ok(true)),
            None => true,
        };

        // Reconcile per-submission D2H warm transfers BEFORE releasing any
        // batch's `owner_leases` or returning its `slots` to `abort_slots`:
        // - If `prefix_proven` and a submission's D2H fence completes within the
        //   wait window, finish its destination tickets and let its batch below
        //   release its own source leases and return its slots.
        // - Otherwise (timeout, error, or `!prefix_proven`), transfer ONLY that
        //   submission's source pins + tail-slot flight pin into its own
        //   `DeferredD2h` entry (so completing fence A never releases fence B's
        //   source slots, and zero `Arc<ExpertTransport>` cycle is formed).
        let mut unfinished_d2h: Vec<DeferredD2h> = Vec::new();
        let mut garbage = DecodeDropGarbage::default();
        for entry in std::mem::take(&mut self.pending_raw_h2d) {
            if prefix_proven && matches!(entry.sync.wait(std::time::Duration::from_secs(5)), Ok(true)) {
                for hold in entry.holds {
                    garbage.landing_tensors.extend(hold.finish_unlanded_tensors());
                    garbage.raw_holds.push(hold);
                }
                for ticket in entry.unissued_d2h {
                    ticket.finish(false);
                }
            } else {
                self.transport.quarantine_raw_holds(entry.holds);
                if !entry.unissued_d2h.is_empty() {
                    self.transport
                        .quarantine_d2h_uncertain(Vec::new(), entry.unissued_d2h);
                }
            }
        }
        for warm in std::mem::take(&mut self.pending_d2h) {
            if prefix_proven && matches!(warm.sync.wait(std::time::Duration::from_secs(5)), Ok(true)) {
                garbage.tensors.extend(warm._backing);
                for ticket in warm.tickets {
                    ticket.finish(false);
                }
            } else {
                let source_pins = self.take_batch_source_pins(warm.batch_idx);
                unfinished_d2h.push(DeferredD2h {
                    sync: warm.sync,
                    _backing: warm._backing,
                    tickets: warm.tickets,
                    source_pins,
                });
            }
        }
        if !unfinished_d2h.is_empty() {
            self.transport.defer_d2h(unfinished_d2h);
        }

        let mut slots_to_abort: Vec<(usize, usize)> = Vec::new();
        let mut any_quarantined = false;

        for batch in &mut self.batches {
            match batch.state {
                DemandBatchState::Retired => {}
                DemandBatchState::Unissued => {
                    if let DemandBatchPayload::OwnWrite {
                        slots,
                        transfer_ids,
                        owner_leases,
                        backing,
                        ..
                    } = &mut batch.payload
                    {
                        self.transport.cancel_unissued_dma(transfer_ids, owner_leases);
                        slots_to_abort.extend(slots.drain(..).map(|s| (s.group, s.slot)));
                        garbage.tensors.append(backing);
                    }
                    batch.state = DemandBatchState::Retired;
                }
                DemandBatchState::Submitted { .. } => {
                    if let DemandBatchPayload::OwnWrite {
                        slots,
                        transfer_ids,
                        owner_leases,
                        backing,
                        d2h_uncertain,
                        ..
                    } = &mut batch.payload
                    {
                        if prefix_proven && !*d2h_uncertain {
                            for id in transfer_ids.drain(..) {
                                self.transport.complete_dma(id);
                            }
                            for lease in owner_leases.drain(..) {
                                lease.release();
                            }
                            slots_to_abort.extend(slots.drain(..).map(|s| (s.group, s.slot)));
                            garbage.tensors.append(backing);
                        } else {
                            let msg = if *d2h_uncertain {
                                format!("{reason}; uncertain D2H warm copy retains source slots")
                            } else {
                                format!("{reason}; prior H2D wait did not confirm completion")
                            };
                            self.transport.quarantine_uncertain_own(
                                transfer_ids,
                                owner_leases,
                                backing,
                                &msg,
                            );
                            slots.clear();
                            any_quarantined = true;
                        }
                    }
                    batch.state = DemandBatchState::Retired;
                }
                DemandBatchState::PartiallyIssued => {
                    if let DemandBatchPayload::OwnWrite {
                        slots,
                        transfer_ids,
                        owner_leases,
                        backing,
                        ..
                    } = &mut batch.payload
                    {
                        self.transport.quarantine_uncertain_own(
                            transfer_ids,
                            owner_leases,
                            backing,
                            reason,
                        );
                        slots.clear();
                        any_quarantined = true;
                    }
                    batch.state = DemandBatchState::Retired;
                }
                DemandBatchState::JoinedExisting => {
                    if let DemandBatchPayload::Joined { reader_leases } = &mut batch.payload {
                        for lease in reader_leases.drain(..) {
                            lease.release();
                        }
                    }
                    batch.state = DemandBatchState::Retired;
                }
            }
        }

        // Release `hit_leases` and `source_lease` ONLY if `DecodeHits` was not
        // submitted OR has been proven retired on GPU; otherwise quarantine
        // them so no subsequent flight can overwrite `front_sources` or evict
        // a VRAM hit record while `DecodeHits` may still be reading it.
        let can_release_hits = self.compute_use == ComputeUse::BeforeBack || hits_retired;
        if can_release_hits {
            HitRecordLease::release_all(&self.transport, &mut self.hit_leases);
            if let Some(source) = self.source_lease.take() {
                source.release();
            }
        } else {
            HitRecordLease::quarantine_all(&self.transport, &mut self.hit_leases);
            if let Some(source) = self.source_lease.take() {
                source.quarantine();
            }
        }

        if any_quarantined {
            for guard in self.io_flights.drain(..) {
                guard.quarantine(reason);
            }
            let mut syncs = std::mem::take(&mut self.joined_syncs);
            if let Some(sync) = self.latest_dma_sync.take() {
                syncs.push(sync);
            }
            self.transport.quarantine_raw_holds(std::mem::take(&mut self.raw_holds));
            self.transport.defer_syncs(syncs);
        } else {
            for guard in self.io_flights.drain(..) {
                guard.retire();
            }
            self.joined_syncs.clear();
            let _ = self.latest_dma_sync.take();
            garbage.raw_holds.append(&mut self.raw_holds);
        }
        self._flight.take();
        self.transport.defer_drop(garbage);
        self.transport.drain_deferred_syncs();

        if !slots_to_abort.is_empty() {
            abort_slots(&slots_to_abort);
        }
    }

    /// Hand all unretired work to `ExpertTransport`'s retirement quarantine
    /// without blocking, waiting, or panicking. Safe to call from `Drop` or
    /// callback threads.
    pub(crate) fn quarantine(&mut self, reason: &str) {
        for guard in self.io_flights.drain(..) {
            guard.quarantine(reason);
        }
        let all_batches_retired = self.batches.iter().all(|b| b.state == DemandBatchState::Retired);
        if all_batches_retired
            && self.hit_leases.is_empty()
            && self.source_lease.is_none()
            && self.pending_raw_h2d.is_empty()
            && self.pending_d2h.is_empty()
            && self.raw_holds.is_empty()
        {
            self._flight.take();
            return;
        }
        for entry in std::mem::take(&mut self.pending_raw_h2d) {
            self.transport.quarantine_raw_holds(entry.holds);
            if !entry.unissued_d2h.is_empty() {
                self.transport
                    .quarantine_d2h_uncertain(Vec::new(), entry.unissued_d2h);
            }
        }
        let mut d2h_deferred: Vec<DeferredD2h> = Vec::new();
        for warm in std::mem::take(&mut self.pending_d2h) {
            let source_pins = self.take_batch_source_pins(warm.batch_idx);
            d2h_deferred.push(DeferredD2h {
                sync: warm.sync,
                _backing: warm._backing,
                tickets: warm.tickets,
                source_pins,
            });
        }
        self.transport.defer_d2h(d2h_deferred);
        for batch in &mut self.batches {
            if batch.state == DemandBatchState::Retired {
                continue;
            }
            match &mut batch.payload {
                DemandBatchPayload::OwnWrite {
                    slots,
                    transfer_ids,
                    owner_leases,
                    backing,
                    ..
                } => {
                    self.transport.quarantine_uncertain_own(
                        transfer_ids,
                        owner_leases,
                        backing,
                        reason,
                    );
                    slots.clear();
                }
                DemandBatchPayload::Joined { reader_leases } => {
                    match self.compute_use {
                        ComputeUse::BeforeBack | ComputeUse::HitsSubmitted => {
                            for lease in reader_leases.drain(..) {
                                lease.release();
                            }
                        }
                        ComputeUse::BackSubmitted => {
                            // `DecodeBack` may still be reading these joined
                            // slots on the GPU: retain our reader pins in
                            // `Registry` without forming an `Arc` cycle.
                            for lease in reader_leases.drain(..) {
                                lease.disarm();
                            }
                        }
                    }
                }
            }
            batch.state = DemandBatchState::Retired;
        }
        HitRecordLease::quarantine_all(&self.transport, &mut self.hit_leases);
        if let Some(source) = self.source_lease.take() {
            source.quarantine();
        }
        let mut syncs = std::mem::take(&mut self.joined_syncs);
        if let Some(sync) = self.latest_dma_sync.take() {
            syncs.push(sync);
        }
        self.transport.quarantine_raw_holds(std::mem::take(&mut self.raw_holds));
        self.transport.defer_syncs(syncs);
        self._flight.take();
    }

    /// Happy-path retirement once `DecodeBack` is proven complete on the GPU:
    /// completes own transfers, releases all own, joined, hit, and source-slot
    /// leases, drops backing, drains deferred syncs outside all residency locks,
    /// and returns `(layer, sequence, demand_slots)` for O(1) promotion or
    /// release in `Directory`.
    pub(crate) fn retire_completed(mut self) -> (usize, u64, Vec<DemandSlot>) {
        // Finish each full-duplex D2H HostTier warm submission before releasing
        // its owning batch's `owner_leases`. Any submission whose sync is not
        // proven complete within the wait window moves ONLY its own batch's
        // cycle-free `source_pins` + tail-slot flight pin into its own
        // `DeferredD2h` entry (so completing fence A never releases fence B's
        // source slots).
        let mut deferred_d2h: Vec<DeferredD2h> = Vec::new();
        let mut garbage = DecodeDropGarbage::default();
        for entry in std::mem::take(&mut self.pending_raw_h2d) {
            if matches!(entry.sync.wait(std::time::Duration::from_secs(5)), Ok(true)) {
                for hold in entry.holds {
                    garbage.landing_tensors.extend(hold.finish_unlanded_tensors());
                    garbage.raw_holds.push(hold);
                }
                for ticket in entry.unissued_d2h {
                    ticket.finish(false);
                }
            } else {
                self.transport.quarantine_raw_holds(entry.holds);
                if !entry.unissued_d2h.is_empty() {
                    self.transport
                        .quarantine_d2h_uncertain(Vec::new(), entry.unissued_d2h);
                }
            }
        }
        for warm in std::mem::take(&mut self.pending_d2h) {
            if matches!(warm.sync.wait(std::time::Duration::from_secs(5)), Ok(true)) {
                garbage.tensors.extend(warm._backing);
                for ticket in warm.tickets {
                    ticket.finish(true);
                }
            } else {
                let source_pins = self.take_batch_source_pins(warm.batch_idx);
                deferred_d2h.push(DeferredD2h {
                    sync: warm.sync,
                    _backing: warm._backing,
                    tickets: warm.tickets,
                    source_pins,
                });
            }
        }
        if !deferred_d2h.is_empty() {
            self.transport.defer_d2h(deferred_d2h);
        }
        let mut demand_slots = Vec::new();
        for batch in &mut self.batches {
            if batch.state == DemandBatchState::Retired {
                continue;
            }
            match &mut batch.payload {
                DemandBatchPayload::OwnWrite {
                    slots,
                    transfer_ids,
                    owner_leases,
                    backing,
                    d2h_uncertain,
                    ..
                } => {
                    if *d2h_uncertain {
                        self.transport.quarantine_uncertain_own(
                            transfer_ids,
                            owner_leases,
                            backing,
                            "uncertain D2H warm copy retains source slots on retire",
                        );
                        slots.clear();
                    } else {
                        for id in transfer_ids.drain(..) {
                            self.transport.complete_dma(id);
                        }
                        for lease in owner_leases.drain(..) {
                            lease.release();
                        }
                        demand_slots.append(slots);
                        garbage.tensors.append(backing);
                    }
                }
                DemandBatchPayload::Joined { reader_leases } => {
                    for lease in reader_leases.drain(..) {
                        lease.release();
                    }
                }
            }
            batch.state = DemandBatchState::Retired;
        }
        HitRecordLease::release_all(&self.transport, &mut self.hit_leases);
        if let Some(source) = self.source_lease.take() {
            source.release();
        }
        for guard in self.io_flights.drain(..) {
            guard.retire();
        }
        self.joined_syncs.clear();
        let _ = self.latest_dma_sync.take();
        garbage.raw_holds.append(&mut self.raw_holds);
        self._flight.take();
        self.transport.defer_drop(garbage);
        self.transport.drain_deferred_syncs();
        (self.layer, self.sequence, demand_slots)
    }

    /// Retire only the completed Wave 1 batches (`self.batches[..batch_end]`)
    /// after `host_done` proves `DecodeBack_Host` has finished reading their
    /// VRAM slots, returning their `DemandSlot`s for immediate Directory
    /// release and reuse by Wave 2 (`DecodeBack_File`).
    pub(crate) fn retire_wave1_batches(&mut self, batch_end: usize, io_flight_end: usize) -> Vec<DemandSlot> {
        let end = batch_end.min(self.batches.len());
        let mut demand_slots = Vec::new();
        let mut garbage = DecodeDropGarbage::default();
        for batch in &mut self.batches[..end] {
            if batch.state == DemandBatchState::Retired {
                continue;
            }
            match &mut batch.payload {
                DemandBatchPayload::OwnWrite {
                    slots,
                    transfer_ids,
                    owner_leases,
                    backing,
                    d2h_uncertain,
                    ..
                } => {
                    if *d2h_uncertain {
                        self.transport.quarantine_uncertain_own(
                            transfer_ids,
                            owner_leases,
                            backing,
                            "uncertain D2H warm copy retains source slots on wave1 retire",
                        );
                        slots.clear();
                    } else {
                        for id in transfer_ids.drain(..) {
                            self.transport.complete_dma(id);
                        }
                        for lease in owner_leases.drain(..) {
                            lease.release();
                        }
                        demand_slots.append(slots);
                        garbage.tensors.append(backing);
                    }
                }
                DemandBatchPayload::Joined { reader_leases } => {
                    for lease in reader_leases.drain(..) {
                        lease.release();
                    }
                }
            }
            batch.state = DemandBatchState::Retired;
        }
        let io_end = io_flight_end.min(self.io_flights.len());
        for guard in self.io_flights.drain(..io_end) {
            guard.retire();
        }
        if end == self.batches.len() {
            self.joined_syncs.clear();
            let _ = self.latest_dma_sync.take();
        }
        self.transport.defer_drop(garbage);
        self.transport.drain_deferred_syncs();
        demand_slots
    }

    /// Transfer ownership into [`DecodeLanding`] on the happy path with zero
    /// extra descriptor allocations and zero per-expert synchronization.
    pub(crate) fn into_landing(mut self, census: DecodeLayerCensus) -> DecodeLanding {
        let mut syncs = std::mem::take(&mut self.joined_syncs);
        let joined_sync_count = syncs.len();
        if let Some(sync) = self.latest_dma_sync.take() {
            syncs.push(sync);
        }
        DecodeLanding {
            layer: self.layer,
            sequence: self.sequence,
            syncs,
            joined_sync_count,
            census,
            phases_ns: [0; 4],
            batch: self,
        }
    }
}

impl Drop for IssuedDemandBatch {
    fn drop(&mut self) {
        if self.batches.iter().any(|b| b.state != DemandBatchState::Retired)
            || !self.hit_leases.is_empty()
            || self.source_lease.is_some()
            || !self.pending_raw_h2d.is_empty()
            || !self.pending_d2h.is_empty()
            || !self.raw_holds.is_empty()
        {
            self.quarantine("IssuedDemandBatch dropped without explicit retirement");
        }
    }
}

/// Outcome of [`ExpertTransport::land_decode_misses`]: all cross-stream sync
/// events `DecodeBack` must wait on (`cuStreamWaitEvent`), the single
/// deduplicated [`DecodeLayerCensus`] for `(sequence, layer)`, plus the single
/// owning [`IssuedDemandBatch`] transaction holding all own writes, joined
/// reader pins, VRAM hit record pins, per-flight source-table lease, backing
/// tensors, and flight guard until `DecodeBack` retires.
pub(crate) struct DecodeLanding {
    pub layer: usize,
    pub sequence: u64,
    pub syncs: Vec<TransferSync>,
    joined_sync_count: usize,
    pub census: DecodeLayerCensus,
    pub(crate) phases_ns: [u64; 4],
    batch: IssuedDemandBatch,
}

impl DecodeLanding {
    /// Whether this landing issued at least one fresh demand H2D copy on the
    /// dedicated decode demand transfer stream.
    pub(crate) fn has_own_dma(&self) -> bool {
        self.syncs.len() > self.joined_sync_count
    }

    /// Cross-stream sync fences for joined in-flight transfers (e.g. background
    /// `LinkMover` `Promote`/`Stage` copies on another copy stream) that must
    /// complete before `land_gate` opens for this layer.
    pub(crate) fn joined_syncs(&self) -> &[TransferSync] {
        &self.syncs[..self.joined_sync_count]
    }
    /// Borrow the flight's generation-leased [`DecodeSourceLease`] (used to
    /// bind `DecodeBack` to the exact `back_sources` slot populated by
    /// `land_decode_misses`).
    pub(crate) fn source_lease(&self) -> Option<&DecodeSourceLease> {
        self.batch.source_lease.as_ref()
    }

    /// Record that `DecodeBack` has been submitted on the compute stream.
    pub(crate) fn mark_back_submitted(&mut self) {
        self.batch.mark_back_submitted();
    }

    pub(crate) fn compute_use(&self) -> ComputeUse {
        self.batch.compute_use()
    }

    /// Release all transport consumer leases, mark freshly issued demand
    /// transfers complete, drain deferred syncs outside all residency locks,
    /// and return `(layer, sequence, demand_slots)` for O(1) promotion or
    /// release in `Directory`.
    pub(crate) fn release_transport(self, _transport: &ExpertTransport) -> (usize, u64, Vec<DemandSlot>) {
        let Self { batch, .. } = self;
        batch.retire_completed()
    }

    /// Explicitly abort this landing before `DecodeBack` was submitted.
    pub(crate) fn abort(
        mut self,
        reason: &str,
        hits_retired: bool,
        wait_dma: impl FnOnce(u64) -> Result<bool, String>,
        abort_slots: &mut impl FnMut(&[(usize, usize)]),
    ) {
        self.batch.joined_syncs.append(&mut self.syncs);
        self.batch.abort_with_hits_retired(reason, hits_retired, wait_dma, abort_slots);
    }

    /// Quarantine this landing without freeing uncertain slots (e.g. when
    /// `DecodeBack` compute wait failed during refusal).
    pub(crate) fn quarantine(mut self, reason: &str) {
        self.batch.joined_syncs.append(&mut self.syncs);
        self.batch.quarantine(reason);
    }

}

/// Host-tier prefill copy plan published by `Watcher` (`Scratch::fix_rounds`)
/// directly on the host — consumed by `StepSubmitter` right before `Pass` with
/// zero `cuEventSynchronize` drains.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PrefillPlan {
    /// `(tier_record, scratch_slot)` pairs to copy `HostTier -> Scratch`.
    pub listed: Vec<(i32, i32)>,
    /// All `(scratch_slot, seed_offset)` pairs from `SeedList` (non-empty only
    /// on a prompt group's last step). Filtered against the union of `listed`
    /// across the entire merge set in [`merge_set_seeded_tiered`] so experts
    /// filled from the host tier by an earlier chunk and seeded by the last
    /// chunk are always propagated `Scratch -> Bank` in stream order after H2D.
    pub seeds: Vec<(i32, i32)>,
}

/// Filter all `SeedList` pairs across a merge set's [`PrefillPlan`]s to those
/// whose `scratch_slot` is populated from the host tier by ANY chunk in the
/// merge set (not just the last chunk that owns `SeedList`).
pub(crate) fn merge_set_seeded_tiered(plans: &[PrefillPlan]) -> Vec<(i32, i32)> {
    let tiered_slots: HashSet<i32> = plans
        .iter()
        .flat_map(|plan| plan.listed.iter().map(|&(_, slot)| slot))
        .collect();
    if tiered_slots.is_empty() {
        return Vec::new();
    }
    plans
        .iter()
        .flat_map(|plan| plan.seeds.iter().copied())
        .filter(|(slot, _)| tiered_slots.contains(slot))
        .collect()
}

/// Single-authority route census for one `(step, layer)` decode execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DecodeLayerCensus {
    /// Actual physical row count dispatched for this layer (including front rows).
    pub rows: u64,
    /// Unique post-site GPU-bound host-tier miss experts (excludes CPU-sited
    /// experts; includes both Phase A host-RAM and Phase B newly-landed experts).
    pub gpu_host_misses: u64,
    /// Unique experts served by the CPU site for this `(step, layer)`.
    pub cpu_sited: u64,
    /// Unique experts moved via fresh H2D DMA.
    pub dma_landed: u64,
    /// Unique experts that joined an existing transfer.
    pub dma_joined: u64,
    /// Unique experts that overflowed VRAM slots.
    pub dma_overflow: u64,
    /// Bytes per expert record for this layer.
    pub expert_bytes: u64,
}

impl DecodeLayerCensus {
    /// Total GPU-bound host-tier miss bytes that cross PCIe: `gpu_host_misses * expert_bytes`.
    pub(crate) fn gpu_host_miss_bytes(&self) -> u64 {
        self.gpu_host_misses.saturating_mul(self.expert_bytes)
    }
}

/// Compiled per-region GPU repack specification for direct raw-GGUF H2D +
/// `repack_weight` on the CUDA demand transfer stream (`Placer::Tier`).
pub(in crate::experts) struct GpuRepackRegion {
    pub source: seismic::Element,
    pub matrix: [u64; 2],
    pub stored_bytes: u64,
    /// Pre-cached `logical_region(r)` for zero-allocation `slice_leading(slot, slot+1)`.
    pub dst_logical: Tensor,
    /// Pre-cached tail stage views `stage_base + 0..stage_slots` for batched H2D.
    pub stage_views: Vec<Tensor>,
    /// Pre-cached `carried_records` views over `stage_views` for batched `repack_weight`.
    pub stage_raw_views: Vec<Tensor>,
    /// `None` when `source == resident` (identity layout: raw H2D copies
    /// directly into the destination VRAM bank slot with zero repack kernel).
    pub kernel: Option<seismic::NativeKernel<perchcore_kernels::repack_weight::Entry>>,
}

/// Fence for an in-flight D2H HostTier warm submission.
enum D2hSync {
    Transfer(TransferSync),
}

impl D2hSync {
    fn wait(&self, timeout: std::time::Duration) -> Result<bool, seismic::FenceError> {
        match self {
            Self::Transfer(sync) => sync.wait(timeout),
        }
    }

    fn is_reached(&self) -> Result<bool, seismic::FenceError> {
        match self {
            Self::Transfer(sync) => sync.is_reached(),
        }
    }
}

/// Pending raw H2D staging holds and any unissued D2H warm tickets waiting
/// solely on the `dma.transfer` H2D completion fence (`sync`) before releasing
/// `StagingPool` and unused `HostTier` records mid-step.
struct PendingRawH2d {
    sync: D2hSync,
    holds: Vec<Arc<super::landing::RawH2dHold>>,
    unissued_d2h: Vec<super::landing::D2hWarmTicket>,
}

/// Pending full-duplex D2H HostTier warm batch enqueued after GPU
/// `repack_weight` lands into VRAM: `retire_completed` / `abort` waits on
/// `sync` before releasing `owner_leases` (pinning `dst_slot`) and then maps
/// `HostTier` via each [`super::landing::D2hWarmTicket`].
struct PendingD2hWarm {
    batch_idx: usize,
    sync: D2hSync,
    _backing: Vec<Tensor>,
    tickets: Vec<super::landing::D2hWarmTicket>,
}

/// Unfinished D2H warm transfer quarantined with its fence, backing tensors,
/// destination `HostTier` write tickets, and cycle-free source VRAM
/// [`ConsumerPin`]s kept together until `sync.is_reached() == Ok(true)`.
/// Holds NO `Arc<ExpertTransport>` so a permanently pending/error fence can
/// never leak the transport on teardown.
struct DeferredD2h {
    sync: D2hSync,
    _backing: Vec<Tensor>,
    tickets: Vec<super::landing::D2hWarmTicket>,
    source_pins: Vec<ConsumerPin>,
}

/// Backing tensors and raw H2D staging holds offloaded from
/// `decode-dma-reactor` onto the `"decode-dma-release"` worker thread so
/// `decode-dma-reactor` never executes synchronous CUDA `Allocation::drop`
/// (`Context::changing_memory()`) while main holds `active_host_gated > 0`.
#[derive(Default)]
pub(in crate::experts) struct DecodeDropGarbage {
    tensors: Vec<Tensor>,
    raw_holds: Vec<Arc<super::landing::RawH2dHold>>,
    landing_tensors: Vec<super::landing::LandingTensor>,
}

impl DecodeDropGarbage {
    fn is_empty(&self) -> bool {
        self.tensors.is_empty() && self.raw_holds.is_empty() && self.landing_tensors.is_empty()
    }

    fn push_raw(&mut self, raw: super::landing::RawFileEntry) {
        for reg in raw.regions {
            self.tensors.push(reg.tensor);
        }
        if let Some(hold) = raw.hold {
            self.raw_holds.push(hold);
        }
    }
}

struct DeferredRawMap<'a> {
    transport: &'a ExpertTransport,
    map: HashMap<usize, super::landing::RawFileEntry>,
}

impl<'a> DeferredRawMap<'a> {
    fn new(transport: &'a ExpertTransport) -> Self {
        Self {
            transport,
            map: HashMap::new(),
        }
    }
}

impl Drop for DeferredRawMap<'_> {
    fn drop(&mut self) {
        if self.map.is_empty() {
            return;
        }
        let mut garbage = DecodeDropGarbage::default();
        for (_, raw) in self.map.drain() {
            garbage.push_raw(raw);
        }
        self.transport.defer_drop(garbage);
    }
}

struct DeferredRawLanded<'a> {
    transport: &'a ExpertTransport,
    items: Vec<(usize, super::landing::RawFileEntry, bool)>,
}

impl<'a> DeferredRawLanded<'a> {
    fn new(transport: &'a ExpertTransport) -> Self {
        Self {
            transport,
            items: Vec::new(),
        }
    }
}

impl Drop for DeferredRawLanded<'_> {
    fn drop(&mut self) {
        if self.items.is_empty() {
            return;
        }
        let mut garbage = DecodeDropGarbage::default();
        for (_, raw, _) in self.items.drain(..) {
            garbage.push_raw(raw);
        }
        self.transport.defer_drop(garbage);
    }
}

struct DeferredTensors<'a> {
    transport: &'a ExpertTransport,
    vec: Vec<Tensor>,
}

impl<'a> DeferredTensors<'a> {
    fn with_capacity(transport: &'a ExpertTransport, cap: usize) -> Self {
        Self {
            transport,
            vec: Vec::with_capacity(cap),
        }
    }

    fn take(&mut self) -> Vec<Tensor> {
        std::mem::take(&mut self.vec)
    }

    fn truncate_deferred(&mut self, len: usize) {
        if self.vec.len() <= len {
            return;
        }
        self.transport.defer_drop(DecodeDropGarbage {
            tensors: self.vec.drain(len..).collect(),
            raw_holds: Vec::new(),
            landing_tensors: Vec::new(),
        });
    }
}

impl Drop for DeferredTensors<'_> {
    fn drop(&mut self) {
        if self.vec.is_empty() {
            return;
        }
        self.transport.defer_drop(DecodeDropGarbage {
            tensors: std::mem::take(&mut self.vec),
            raw_holds: Vec::new(),
            landing_tensors: Vec::new(),
        });
    }
}

/// Per-group compiled GPU repack kernels attached to [`DecodeDmaState`].
pub(in crate::experts) struct GpuRepackPlan {
    pub groups: Vec<Option<Vec<GpuRepackRegion>>>,
    /// Dedicated CUDA transfer stream for full-duplex D2H (`dst_slot -> HostTier`)
    /// warming ordered after GPU `repack_weight` via `copy_after`.
    pub d2h_transfer: Transfer,
}

/// One ring slot of incremental Phase B landings for a layer, matching the
/// layer's `ExchangeTable` flight ring (`sequence % slots`).
#[derive(Clone, Default)]
struct FileReadySlot {
    sequence: u64,
    /// Step sequence for which `DecodeReactor::prepare_flight` prepared a
    /// unified decode flight on this layer (`0` when no unified decode flight
    /// owns this slot). Gates `has_gpu_repack` so non-unified `StepRoute::Decode`
    /// steps (e.g. multi-GPU prefill) never stash unconsumed `RawFileEntry`
    /// holds in `file_ready` and always repack into `HostTier`.
    unified_sequence: u64,
    /// Permanently closed by `revoke_all_unified_decode_sequences` on reactor
    /// terminal fault or teardown, serialized under the slot lock so a paused
    /// `prepare_flight` can never reauthorize raw staging on a dead reactor.
    closed: bool,
    ready: Vec<(usize, i32, Option<super::landing::RawFileEntry>)>,
}

/// On-demand decode DMA resources owned by [`ExpertTransport`].
pub(in crate::experts) struct DecodeDmaState {
    pub transfer: Transfer,
    /// Unified `Copies` (`IoPlane`) instance shared with `LinkMover`/`Scratch`
    /// when attached via `ExpertTransport::attach_copies`, falling back to
    /// `local_copies` in standalone unit tests.
    shared_copies: std::sync::OnceLock<super::copies::Copies>,
    local_copies: super::copies::Copies,
    pub host_stores: Arc<Stores>,
    pub bank_stores: Arc<Stores>,
    pub slots: Vec<DecodeSourceSlot>,
    /// Per-group tail VRAM scratch base (`plan.records(group)`) written into
    /// `ready_ring[slot][READY_RING_STAGE_BASE]` for `routed_stage_host`.
    pub stage_bases: Vec<u64>,
    /// Per-layer runtime tail VRAM scratch slot count (`plan.decode_stage_slots(group)`)
    /// matching `SEISMIC_DIM_E` bound to `routed_stage_host`.
    stage_slots_per_layer: Vec<u32>,
    /// Optional compiled GPU `repack_weight` plan for direct raw-GGUF H2D +
    /// GPU repack on discrete CUDA (`Placer::Tier`), bypassing host CPU
    /// `RowConversion` on the `file_gate` critical path.
    pub gpu_repack: Option<GpuRepackPlan>,
    pool: Mutex<DecodeSourcePool>,
    pool_freed: std::sync::Condvar,
    pub selected: usize,
    layer_selected: Vec<usize>,
    /// Map from `visit_layer` (`0..V`) to `physical_stack` (`0..P`) so
    /// `ExpertKey` in the shared transfer registry is always keyed by physical
    /// stack, matching `LinkMover` and `Directory`.
    stack_of: Vec<usize>,
    draft_layers: Vec<bool>,
    /// Per-layer 3-tier service prices providing `N_ce_min` (`POLICY_CE_MIN_EXPERTS`)
    /// to the device-side 3-way classifier in `routed_stage_host`.
    tier_prices: Mutex<Vec<perchcore_cost_model::TierServicePrices>>,
    /// Per-layer file exchange tables (`routed_route_streamed` -> `Watcher`),
    /// awaited host-side in Phase B of `land_decode_misses` concurrently with
    /// Phase A PCIe DMA of already-in-RAM misses.
    pub files: Vec<super::ExchangeTable>,
    /// Per-layer ring of newly landed Phase B `(choice, source)` pairs posted
    /// by `Answer::publish` as each absent expert finishes NVMe read + host
    /// conversion, drained incrementally by Phase B of `land_decode_misses`.
    file_ready: Vec<Mutex<Vec<FileReadySlot>>>,
    /// Shared watcher event channel notified when `land_decode_misses` sees a
    /// pending file request or finishes signalling `land_gate`.
    pub events: Arc<super::events::Events>,
    /// Dedicated event channel woken solely by `publish_decode_file_ready` /
    /// `notify_decode_file_ready` / `end_serving` for Phase B of
    /// `land_decode_misses`, isolating `DecodeReactor` wakeups from
    /// `Requests::serve` and `Residency::keep` on `shared.events()`.
    pub file_ready_events: Arc<super::events::Events>,
}

impl DecodeDmaState {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::experts) fn new(
        transfer: Transfer,
        host_stores: Arc<Stores>,
        bank_stores: Arc<Stores>,
        slots: Vec<DecodeSourceSlot>,
        stage_bases: Vec<u64>,
        stage_slots_per_layer: Vec<u32>,
        layer_selected: &[usize],
        draft_layers: &[bool],
        files: Vec<super::ExchangeTable>,
        events: Arc<super::events::Events>,
    ) -> Self {
        assert!(!slots.is_empty(), "DecodeDmaState requires at least one DecodeSourceSlot");
        let selected = layer_selected.iter().copied().max().unwrap_or(1);
        let pool = Mutex::new(DecodeSourcePool::new(slots.len()));
        let file_ready = files
            .iter()
            .map(|file| {
                let slots = usize::try_from(file.table().slots()).expect("file table slots fit usize");
                Mutex::new(vec![FileReadySlot::default(); slots])
            })
            .collect();
        let local_copies = super::copies::Copies::new(transfer.clone(), Arc::clone(&events));
        let tier_prices = Mutex::new(
            (0..draft_layers.len())
                .map(|layer| {
                    let stage_slots = stage_slots_per_layer
                        .get(layer)
                        .copied()
                        .unwrap_or(perchcore_cost_model::DECODE_STAGE_SLOTS_MAX);
                    perchcore_cost_model::TierServicePrices {
                        stage_slots,
                        ..perchcore_cost_model::TierServicePrices::default()
                    }
                })
                .collect(),
        );
        Self {
            transfer,
            shared_copies: std::sync::OnceLock::new(),
            local_copies,
            host_stores,
            bank_stores,
            slots,
            stage_bases,
            stage_slots_per_layer,
            gpu_repack: None,
            pool,
            pool_freed: std::sync::Condvar::new(),
            selected,
            layer_selected: layer_selected.to_vec(),
            stack_of: (0..draft_layers.len()).collect(),
            draft_layers: draft_layers.to_vec(),
            tier_prices,
            files,
            file_ready,
            events,
            file_ready_events: Arc::new(super::events::Events::default()),
        }
    }

    /// Per-layer top-K selected expert count (differs between target and
    /// banked draft layers, e.g. DS4 K=6 vs DSpark K=3).
    pub(in crate::experts) fn layer_selected(&self, layer: usize) -> usize {
        self.layer_selected.get(layer).copied().unwrap_or(self.selected)
    }

    /// Attach compiled GPU `repack_weight` kernels for direct raw-GGUF H2D +
    /// GPU repack on discrete CUDA (`Placer::Tier`).
    pub(in crate::experts) fn with_gpu_repack(mut self, plan: GpuRepackPlan) -> Self {
        self.gpu_repack = Some(plan);
        self
    }

    /// Set the `visit_layer -> physical_stack` map for looped architectures
    /// whose multiple visit layers share distinct physical expert stacks.
    pub(in crate::experts) fn with_stacks(mut self, stack_of: Vec<usize>) -> Self {
        assert_eq!(stack_of.len(), self.draft_layers.len(), "each visit layer has a physical stack");
        self.stack_of = stack_of;
        self
    }

    /// Unified `Copies` (`IoPlane`) instance governing `CopyEngineH2D` for
    /// this device.
    pub(in crate::experts) fn copies(&self) -> &super::copies::Copies {
        self.shared_copies.get().unwrap_or(&self.local_copies)
    }

    pub(in crate::experts) fn attach_copies(&self, copies: super::copies::Copies) {
        let _ = self.shared_copies.set(copies);
    }

    fn drain_file_ready(
        &self,
        layer: usize,
        sequence: u64,
    ) -> Vec<(usize, i32, Option<super::landing::RawFileEntry>)> {
        let Some(layer_slots) = self.file_ready.get(layer) else {
            return Vec::new();
        };
        let mut slots = layer_slots.lock().expect("decode file_ready");
        let slot_idx = (sequence as usize) % slots.len();
        let slot = &mut slots[slot_idx];
        if slot.sequence != sequence || slot.ready.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut slot.ready)
    }
}

#[derive(Clone)]
enum TransferState {
    /// Registered by `LinkMover` before `Copies::issue` has popped it.
    Queued,
    /// Enqueued on the copy engine with a cross-stream completion handle.
    InFlight { sync: Option<TransferSync> },
    /// Copy completed on the copy engine; destination bytes are valid.
    Landed,
    /// Enqueue or execution faulted; destination slot is quarantined.
    Faulted,
}

struct TransferEntry {
    key: ExpertKey,
    source: SourceRef,
    dest: DestSlot,
    hint_owner_active: bool,
    consumers: HashSet<u64>,
    state: TransferState,
}

impl TransferEntry {
    fn dma_pending(&self) -> bool {
        matches!(self.state, TransferState::Queued | TransferState::InFlight { .. })
    }

    fn is_joinable(&self) -> bool {
        matches!(
            self.state,
            TransferState::InFlight { sync: Some(_) } | TransferState::Landed
        )
    }

    fn can_retire(&self) -> bool {
        !self.hint_owner_active
            && self.consumers.is_empty()
            && matches!(self.state, TransferState::Landed)
    }
}

#[derive(Default)]
struct Registry {
    next_transfer: u64,
    next_consumer: u64,
    entries: HashMap<TransferId, TransferEntry>,
    /// Active transfer currently occupying `DestSlot`.
    by_dest: HashMap<DestSlot, TransferId>,
    /// Active joinable/tracked transfers indexed by `(group, tier_record)`.
    by_tier: HashMap<(usize, usize), Vec<TransferId>>,
    /// Per `(group, tier_record)` monotonic generation counter.
    generations: HashMap<(usize, usize), u64>,
    /// Destination slots quarantined after a partial enqueue or transfer fault.
    quarantined: HashSet<DestSlot>,
    /// Active resident VRAM hit record pins (`DestSlot -> set of pin_ids`)
    /// protecting VRAM hits while `DecodeHits` or `DecodeBack` is reading them.
    hit_pins: HashMap<DestSlot, HashSet<u64>>,
    /// Source/destination backing tensors retained for quarantined transfers
    /// whose hardware completion is unproven, kept alive until `ExpertTransport`
    /// drops at device teardown.
    quarantined_backing: Vec<Tensor>,
    /// Replaced/retired `TransferSync` (`Arc<seismic_cuda::Event>`) handles
    /// deferred to drop OUTSIDE both `self.registry` mutex and `Residency` /
    /// `NoBlockingAllocationGuard` (dropping a final `Event` calls
    /// `cuEventDestroy_v2`, which on CUDA driver 580 can block behind a
    /// GPU-spinning `routed_land` kernel and deadlock if `self.registry` or
    /// `Residency` is held).
    deferred_syncs: Vec<TransferSync>,
    /// Unfinished D2H warm transfers whose fence, destination tickets, and
    /// source VRAM owner leases are retained together until proven complete.
    deferred_d2h: Vec<DeferredD2h>,
    /// Raw H2D staging holds retained for quarantined batches whose GPU repack
    /// prefix completion is unproven.
    quarantined_raw_holds: Vec<Arc<super::landing::RawH2dHold>>,
    /// Destination `HostTier` write tickets retained when `d2h_transfer.copy_after`
    /// fails after possible issue (`!refused_before_issue()`), kept pinned until
    /// device teardown so no host tier record is reused while D2H may still write it.
    quarantined_d2h_tickets: Vec<super::landing::D2hWarmTicket>,
    /// Set under `self.registry` lock when a lease, release drain, or demand
    /// drain observes `SlotReuse::Pinned`; cleared and notified on `events`
    /// when a `HitRecordLease` or `ConsumerLease` subsequently unpins a slot.
    unpin_waiter: bool,
}

impl Registry {
    fn alloc_transfer_id(&mut self) -> TransferId {
        self.next_transfer += 1;
        TransferId(self.next_transfer)
    }

    fn alloc_consumer_id(&mut self) -> u64 {
        self.next_consumer += 1;
        self.next_consumer
    }

    fn source_generation(&self, group: usize, tier_record: usize) -> u64 {
        self.generations.get(&(group, tier_record)).copied().unwrap_or(0)
    }

    fn bump_source_generation(&mut self, group: usize, tier_record: usize) -> u64 {
        let entry = self.generations.entry((group, tier_record)).or_insert(0);
        *entry += 1;
        *entry
    }

    fn defer_state_sync(&mut self, state: TransferState) {
        if let TransferState::InFlight { sync: Some(sync) } = state {
            self.deferred_syncs.push(sync);
        }
    }

    fn set_entry_state(&mut self, id: TransferId, new_state: TransferState) -> bool {
        let Some(entry) = self.entries.get_mut(&id) else {
            return false;
        };
        let old = std::mem::replace(&mut entry.state, new_state);
        self.defer_state_sync(old);
        true
    }

    fn remove_entry(&mut self, id: TransferId) {
        if let Some(entry) = self.entries.remove(&id) {
            if self.by_dest.get(&entry.dest) == Some(&id) {
                self.by_dest.remove(&entry.dest);
            }
            if let Some(ids) = self.by_tier.get_mut(&(entry.key.group, entry.source.tier_record)) {
                ids.retain(|&existing| existing != id);
                if ids.is_empty() {
                    self.by_tier.remove(&(entry.key.group, entry.source.tier_record));
                }
            }
            self.defer_state_sync(entry.state);
        }
    }

    /// Returns `true` when removing `pin_id` dropped the last hit pin on `dest`.
    fn release_hit_pin(&mut self, dest: DestSlot, pin_id: u64) -> bool {
        if let Some(pins) = self.hit_pins.get_mut(&dest) {
            pins.remove(&pin_id);
            if pins.is_empty() {
                self.hit_pins.remove(&dest);
                return true;
            }
        }
        false
    }

    fn slot_reuse(&self, dest: DestSlot) -> SlotReuse {
        if self.quarantined.contains(&dest) {
            return SlotReuse::Quarantined;
        }
        if self.hit_pins.get(&dest).is_some_and(|pins| !pins.is_empty()) {
            return SlotReuse::Pinned;
        }
        let Some(&id) = self.by_dest.get(&dest) else {
            return SlotReuse::Reusable;
        };
        let Some(entry) = self.entries.get(&id) else {
            return SlotReuse::Reusable;
        };
        if !entry.dma_pending() && entry.consumers.is_empty() && !entry.hint_owner_active {
            SlotReuse::Reusable
        } else {
            SlotReuse::Pinned
        }
    }

    fn can_reuse_slot(&self, dest: DestSlot) -> bool {
        self.slot_reuse(dest) == SlotReuse::Reusable
    }
}

/// Whether a destination slot can be reused by `Directory` / `BankRecords`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotReuse {
    /// Zero pending DMA, zero consumers, hint owner gone, not quarantined.
    Reusable,
    /// Temporarily pinned by an in-flight DMA, consumer lease, or hit pin.
    Pinned,
    /// Permanently quarantined after an uncertain/faulted transfer: never
    /// reusable or evictable, and never blocks `BankRecords::moving()`.
    Quarantined,
}

/// Unique monotonic identifier for one generation-scoped `ScratchRing` +
/// `WindowTable` + producer-pin reservation. Never reused across pass sets,
/// layers, or prompt groups, so late or duplicate completions from an older
/// generation can never release a newer generation's slots or `WindowTable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ScratchGenId(pub u64);

/// Unique identifier for one registered GPU reader of a [`ScratchGenId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ReaderId(pub u64);

/// Identifies a prefill `Pass(generation, group, layer, set_start, window)`
/// whose GPU completion retires one reader on its generation-scoped
/// `ScratchRing` + `WindowTable` reservation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PassKey {
    pub generation: ScratchGenId,
    pub group: u64,
    pub layer: usize,
    pub set_start: usize,
    pub window: u64,
}

/// Atomically published readiness descriptor for `(layer, sequence, window)`:
/// the immutable generation token and zero or more transfer/fill fences
/// (`TransferSync`, e.g. `Copies` `PrefillFill` and/or `NativeQueue::Fill`
/// `routed_round`).
pub(crate) struct PrefillReady {
    pub generation: ScratchGenId,
    pub syncs: Vec<TransferSync>,
}

/// Lifecycle event for GPU readers of a generation-scoped prefill reservation,
/// delivered in FIFO order from submission threads -> `ExpertTransport` ->
/// `Scratch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassReaderEvent {
    /// A GPU reader was registered for `key.generation` and is now in flight.
    Registered { key: PassKey, reader: ReaderId },
    /// The registered GPU reader retired cleanly on the device.
    Retired { key: PassKey, reader: ReaderId },
    /// Reader admission for `key.generation` is closed (no further readers will
    /// register; e.g. after submitting its pass(es) or on cancel-before-submit).
    Closed { key: PassKey },
    /// An accepted GPU submission failed completion registration or faulted on
    /// completion wait: quarantine the generation rather than freeing it.
    Quarantined { key: PassKey },
}

#[derive(Default)]
struct PassTracker {
    next_reader: u64,
    events: VecDeque<PassReaderEvent>,
    completions: VecDeque<(PassKey, ReaderId, seismic::NativeGraphCompletion)>,
}

#[derive(Default)]
struct PrefillRendezvous {
    /// Plans published by `Watcher` (`Scratch::fix_rounds`) keyed by
    /// `(layer, sequence, window)`.
    plans: HashMap<(usize, u64, u64), PrefillPlan>,
    /// Atomically published `(ScratchGenId, Option<TransferSync>)` descriptors
    /// keyed by `(layer, sequence, window)`.
    syncs: HashMap<(usize, u64, u64), PrefillReady>,
    /// Steps that failed before round 0 (`scratch::fail`).
    failed_steps: HashMap<u64, String>,
    /// Generations poisoned by a refused partial/final prefill DMA batch:
    /// `publish_prefill_sync` ignores them and `take_prefill_sync` rejects them.
    poisoned_generations: HashMap<ScratchGenId, String>,
    /// Active `take_prefill_sync` waiters `(layer, sequence, window)` for
    /// non-blocking liveness diagnostics (`describe_prefill`).
    waiting_sync: Vec<(usize, u64, u64)>,
    /// Fatal serving error (`Shared::end_serving`).
    ended: Option<String>,
}

/// Lock-free progress snapshot of [`crate::experts::bank::DecodeReactor`] for
/// watchdog liveness monitoring and `SIGUSR1` diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodeReactorProgress {
    pub submitted: u64,
    pub settled: u64,
    pub completed: u64,
    pub cursor: u64,
    pub phase: u32,
}

impl DecodeReactorProgress {
    /// Whether the reactor has submitted flights not yet proven complete on the
    /// GPU or not yet settled on the host.
    pub(crate) fn is_active(self) -> bool {
        self.submitted > self.settled || self.submitted > self.completed
    }
}

type DecodeReactorProbe = Arc<dyn Fn() -> DecodeReactorProgress + Send + Sync>;

/// Unified Copy-Engine-First `ExpertTransport`.
pub(crate) struct ExpertTransport {
    registry: Mutex<Registry>,
    prefill: Mutex<PrefillRendezvous>,
    prefill_ready: Condvar,
    /// In-flight prefill `Pass(L)` reader registrations, admission closes,
    /// quarantines, and GPU completions tracked so `Requests::serve` retires
    /// each generation only after its last registered GPU reader finishes.
    pass_tracker: Mutex<PassTracker>,
    decode: Option<DecodeDmaState>,
    /// Watcher `Events` channel attached via [`Self::attach_events`] (falling
    /// back to `decode.events`) so releasing a `HitRecordLease` or
    /// `ConsumerLease` that blocked a prompt lease or drain wakes `Requests`
    /// and `Residency::keep` immediately.
    unpin_events: std::sync::OnceLock<Arc<super::events::Events>>,
    /// Background `"decode-dma-release"` worker sink registered by [`DecodeReactor`].
    /// `decode-dma-reactor` offloads all retired/aborted `Tensor` and `RawH2dHold`
    /// drops here so it never triggers synchronous CUDA `Allocation::drop`
    /// (`Context::changing_memory`) while main holds `active_host_gated > 0`.
    decode_drop_sink: Mutex<Option<std::sync::mpsc::Sender<DecodeDropGarbage>>>,
    /// Non-blocking liveness probe registered by [`DecodeReactor`] while active.
    decode_reactor_probe: Mutex<Option<DecodeReactorProbe>>,
    /// Number of active `land_decode_misses` flights currently in flight
    /// between `DecodeFront` and `DecodeBack` release/completion.
    demand_in_flight: AtomicUsize,
    /// Lock-free mirror of `prefill.ended.is_some()` set by `end_serving`.
    ended: std::sync::atomic::AtomicBool,
    /// Diagnostic counters (lock-free).
    transfers_issued: AtomicU64,
    demand_joins: AtomicU64,
    prefill_dma_batches: AtomicU64,
    prefill_dma_skipped: AtomicU64,
}

impl std::fmt::Debug for ExpertTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertTransport")
            .field("transfers_issued", &self.transfers_issued.load(Ordering::Relaxed))
            .field("demand_joins", &self.demand_joins.load(Ordering::Relaxed))
            .field("prefill_dma_batches", &self.prefill_dma_batches.load(Ordering::Relaxed))
            .field("prefill_dma_skipped", &self.prefill_dma_skipped.load(Ordering::Relaxed))
            .finish()
    }
}

impl ExpertTransport {
    /// Attach the shared `Copies` (`IoPlane`) instance so `land_decode_misses`
    /// and `LinkMover`/`Scratch` share one `CoupledSet` wire/bus ledger.
    pub(in crate::experts) fn attach_copies(&self, copies: super::copies::Copies) {
        if let Some(dma) = &self.decode {
            dma.attach_copies(copies);
        }
    }

    /// Governing [`seismic_io::IoPlane`] for this transport's copy/demand phase
    /// bookkeeping (`shared_copies` when attached via `ExpertBank`, isolated
    /// `local_copies` in standalone tests, or `global_plane()` when decode DMA
    /// is absent).
    pub(in crate::experts) fn io_plane(&self) -> &Arc<seismic_io::IoPlane> {
        self.decode
            .as_ref()
            .map_or_else(|| seismic_io::global_plane(), |dma| dma.copies().plane())
    }

    /// Create a transport without on-demand decode DMA (used on unified memory,
    /// whole banks, non-CUDA backends, and unit tests).
    pub(crate) fn new_registry_only() -> Arc<Self> {
        Arc::new(Self {
            registry: Mutex::default(),
            prefill: Mutex::default(),
            prefill_ready: Condvar::new(),
            pass_tracker: Mutex::default(),
            decode: None,
            unpin_events: std::sync::OnceLock::new(),
            decode_drop_sink: Mutex::new(None),
            decode_reactor_probe: Mutex::new(None),
            demand_in_flight: AtomicUsize::new(0),
            ended: std::sync::atomic::AtomicBool::new(false),
            transfers_issued: AtomicU64::new(0),
            demand_joins: AtomicU64::new(0),
            prefill_dma_batches: AtomicU64::new(0),
            prefill_dma_skipped: AtomicU64::new(0),
        })
    }

    /// Create a transport with optional M7 on-demand decode DMA state.
    pub(in crate::experts) fn new(decode: Option<DecodeDmaState>) -> Arc<Self> {
        Arc::new(Self {
            registry: Mutex::default(),
            prefill: Mutex::default(),
            prefill_ready: Condvar::new(),
            pass_tracker: Mutex::default(),
            decode,
            unpin_events: std::sync::OnceLock::new(),
            decode_drop_sink: Mutex::new(None),
            decode_reactor_probe: Mutex::new(None),
            demand_in_flight: AtomicUsize::new(0),
            ended: std::sync::atomic::AtomicBool::new(false),
            transfers_issued: AtomicU64::new(0),
            demand_joins: AtomicU64::new(0),
            prefill_dma_batches: AtomicU64::new(0),
            prefill_dma_skipped: AtomicU64::new(0),
        })
    }

    /// Attach the watcher's `Events` notifier so unpinning a slot that blocked
    /// a prompt lease, release drain, or demand drain wakes `Requests::serve`
    /// and `Residency::keep` even when `DecodeDmaState` is absent.
    pub(in crate::experts) fn attach_events(&self, events: Arc<super::events::Events>) {
        let _ = self.unpin_events.set(events);
    }

    fn notify_unpin(&self) {
        if let Some(events) = self.unpin_events.get() {
            events.notify();
        } else if let Some(dma) = &self.decode {
            dma.events.notify();
        }
    }

    /// Update each streamed layer's [`perchcore_cost_model::TierServicePrices`]
    /// from live measured link copy costs (`TierCopyCosts`) and per-layer
    /// `ExpertLines`, providing `N_ce_min` (`POLICY_CE_MIN_EXPERTS`) to the
    /// device-side 3-way classifier (`routed_stage_host`).
    pub(crate) fn update_tier_service_prices(
        &self,
        copy: &crate::assessment::TierCopyCosts,
        lines: &[perchcore_cost_model::ExpertLines],
        launch: Option<&perchcore_cost_model::LaunchPrices>,
        _vram_slots: u64,
        _top_k: u64,
    ) {
        let Some(dma) = &self.decode else {
            return;
        };
        let mut prices = dma.tier_prices.lock().expect("tier service prices");
        let mut first = None;
        for (layer, slot) in prices.iter_mut().enumerate() {
            let Some(layer_lines) = lines.get(layer) else {
                continue;
            };
            let stage_slots = dma
                .stage_slots_per_layer
                .get(layer)
                .copied()
                .unwrap_or(perchcore_cost_model::DECODE_STAGE_SLOTS_MAX);
            // Without observed per-layer promotion survival/reuse evidence,
            // `promotion_saved_reads` stays 0.0 so `ce_min_experts()` prices
            // strictly from measured immediate burst cost.
            let p = perchcore_cost_model::TierServicePrices::from_lines(
                &copy.transfer,
                copy.sm_stage_byte_seconds(),
                None,
                layer_lines,
                launch,
                stage_slots,
            );
            *slot = p;
            if layer == 0 {
                first = Some(p);
            }
        }
        if let Some(p) = first {
            tracing::info!(
                "derived TierServicePrices (layer 0): ce_rt={:?}, sm_stage_ns_kb={:.2}, ce_dma_ns_kb={:.2}, ce_min_experts={}",
                p.ce_round_trip,
                p.inv_b_sm_stage_s_per_byte * 1024.0 * 1e9,
                p.inv_b_ce_dma_s_per_byte * 1024.0 * 1e9,
                p.ce_min_experts(),
            );
        }
    }

    /// Per-layer `N_ce_min` crossover threshold (`POLICY_CE_MIN_EXPERTS`) for
    /// the device-side 3-way classifier (`routed_stage_host`), crediting
    /// observed avoided future SM-staged reads (`saved_reads`) per CE-promoted
    /// landing.
    pub(crate) fn tier_ce_min_experts_with_saved_reads(&self, layer: usize, saved_reads: f64) -> u32 {
        let default = perchcore_cost_model::TierServicePrices::default().ce_min_experts();
        let Some(dma) = &self.decode else {
            return default;
        };
        dma.tier_prices
            .lock()
            .expect("tier service prices")
            .get(layer)
            .map_or(default, |p| p.with_promotion_saved_reads(saved_reads).ce_min_experts())
    }

    /// Per-layer `N_ce_min` crossover threshold (`POLICY_CE_MIN_EXPERTS`) at
    /// zero observed promotion reuse (immediate burst cost only).
    #[allow(dead_code)]
    pub(crate) fn tier_ce_min_experts(&self, layer: usize) -> u32 {
        self.tier_ce_min_experts_with_saved_reads(layer, 0.0)
    }

    /// Whether unified zero-switch 3-tier decode DMA is active on this transport.
    pub(crate) fn has_decode_dma(&self) -> bool {
        self.decode.is_some()
    }

    /// Tail VRAM scratch base (`plan.records(group)`) for `routed_stage_host`.
    pub(crate) fn stage_base(&self, group: usize) -> Result<u64, String> {
        let dma = self
            .decode
            .as_ref()
            .ok_or("stage_base called without decode DMA active")?;
        dma.stage_bases
            .get(group)
            .copied()
            .ok_or_else(|| format!("stage_base: group {group} out of bounds"))
    }

    /// Host-mapped `Words` view of ring slot `slot`'s `ready_slot` descriptor.
    pub(crate) fn decode_ready_slot_words(&self, slot: usize) -> Result<&Words, String> {
        let dma = self
            .decode
            .as_ref()
            .ok_or("decode_ready_slot_words called without decode DMA active")?;
        dma.slots
            .get(slot)
            .map(|s| &s.ready_slot_words)
            .ok_or_else(|| format!("decode_ready_slot_words: slot {slot} out of bounds"))
    }

    /// Bound `(front_sources, back_sources, file_sources, ready_slot)` tensor
    /// views for ring slot `slot` over `rows` rows of `layer` (sized to
    /// `layer`'s own `K` so banked draft layers with smaller `K` match their
    /// graph port extents).
    pub(crate) fn decode_slot_views(
        &self,
        layer: usize,
        slot: usize,
        rows: u64,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor), String> {
        let dma = self
            .decode
            .as_ref()
            .ok_or("decode_slot_views called without decode DMA active")?;
        let s = dma
            .slots
            .get(slot)
            .ok_or_else(|| format!("decode_slot_views: slot {slot} out of bounds"))?;
        let source_rows = perchcore_kernels::constants::SOURCE_ROWS;
        let k = dma.layer_selected(layer) as u64;
        let len = source_rows * rows * k;
        let front_tensor = s.front_sources_dev.as_ref().unwrap_or(&s.front_sources);
        let front = front_tensor
            .slice_leading(0, len)
            .and_then(|leading| leading.reshape(&[source_rows, rows, k]))
            .map_err(|error| format!("decode front_sources view failed: {error}"))?;
        let front_host = s
            .front_sources
            .slice_leading(0, len)
            .and_then(|leading| leading.reshape(&[source_rows, rows, k]))
            .map_err(|error| format!("decode front_sources_host view failed: {error}"))?;
        let back_tensor = s.back_sources_dev.as_ref().unwrap_or(&s.back_sources);
        let back = back_tensor
            .slice_leading(0, len)
            .and_then(|leading| leading.reshape(&[source_rows, rows, k]))
            .map_err(|error| format!("decode back_sources view failed: {error}"))?;
        let file_tensor = s.file_sources_dev.as_ref().unwrap_or(&s.file_sources);
        let file = file_tensor
            .slice_leading(0, len)
            .and_then(|leading| leading.reshape(&[source_rows, rows, k]))
            .map_err(|error| format!("decode file_sources view failed: {error}"))?;
        Ok((front, front_host, back, file, s.ready_slot.clone()))
    }

    /// Record that `DecodeReactor::prepare_flight` prepared a unified decode
    /// flight for `(layer, sequence)`, authorizing raw-GGUF GPU `repack_weight`
    /// handoff through `file_ready` for this `(layer, sequence)`.
    ///
    /// Returns `Err` if `revoke_all_unified_decode_sequences` has already
    /// closed the slot so a paused `prepare_flight` can never reauthorize raw
    /// staging on a dead/faulted reactor.
    pub(crate) fn mark_unified_decode_sequence(
        &self,
        layer: usize,
        sequence: u64,
    ) -> Result<(), String> {
        let Some(dma) = &self.decode else {
            return Ok(());
        };
        let Some(layer_slots) = dma.file_ready.get(layer) else {
            return Ok(());
        };
        let mut slots = layer_slots.lock().expect("decode file_ready");
        if slots.is_empty() {
            return Ok(());
        }
        let slot_idx = (sequence as usize) % slots.len();
        let slot = &mut slots[slot_idx];
        if slot.closed {
            return Err(format!(
                "unified decode flight refused for layer {layer} sequence {sequence}: decode reactor closed"
            ));
        }
        if slot.sequence != sequence {
            slot.sequence = sequence;
            slot.ready.clear();
        }
        slot.unified_sequence = sequence;
        Ok(())
    }

    /// Clear unified decode authorization and drop any staged `RawFileEntry`
    /// holds for `(layer, sequence)` on flight cancellation or terminal fault.
    pub(crate) fn clear_unified_decode_sequence(&self, layer: usize, sequence: u64) {
        let Some(dma) = &self.decode else {
            return;
        };
        let Some(layer_slots) = dma.file_ready.get(layer) else {
            return;
        };
        let mut slots = layer_slots.lock().expect("decode file_ready");
        if slots.is_empty() {
            return;
        }
        let slot_idx = (sequence as usize) % slots.len();
        let slot = &mut slots[slot_idx];
        if slot.unified_sequence == sequence {
            slot.unified_sequence = 0;
        }
        if slot.sequence == sequence {
            slot.ready.clear();
        }
    }

    /// Revoke all prepared unified decode authorizations across every layer
    /// and ring slot, dropping any staged `RawFileEntry` holds immediately so
    /// terminal reactor shutdown or fault never leaves `StagingPool` slots
    /// trapped.
    pub(crate) fn revoke_all_unified_decode_sequences(&self) {
        let Some(dma) = &self.decode else {
            return;
        };
        for layer_slots in &dma.file_ready {
            let mut slots = layer_slots.lock().expect("decode file_ready");
            for slot in slots.iter_mut() {
                slot.closed = true;
                slot.unified_sequence = 0;
                slot.ready.clear();
            }
        }
        dma.file_ready_events.notify();
    }

    /// Whether direct raw-GGUF H2D + GPU `repack_weight` is active for
    /// non-draft unified decode flight `(layer, group, sequence)`.
    ///
    /// Returns `false` when `sequence` was not prepared as a unified decode
    /// flight via `DecodeReactor::prepare_flight` (e.g. non-unified
    /// `StepRoute::Decode` prefill), ensuring `Prefetch::demand` repacks into
    /// `HostTier` and never traps `StagingPool` slots in unconsumed
    /// `file_ready` entries.
    pub(crate) fn has_gpu_repack(&self, layer: usize, group: usize, sequence: u64) -> bool {
        let Some(dma) = &self.decode else {
            return false;
        };
        if dma.draft_layers.get(layer).copied().unwrap_or(false) {
            return false;
        }
        let has_plan = dma
            .gpu_repack
            .as_ref()
            .and_then(|plan| plan.groups.get(group))
            .is_some_and(Option::is_some);
        if !has_plan {
            return false;
        }
        let Some(layer_slots) = dma.file_ready.get(layer) else {
            return false;
        };
        let slots = layer_slots.lock().expect("decode file_ready");
        if slots.is_empty() {
            return false;
        }
        let slot = &slots[(sequence as usize) % slots.len()];
        !slot.closed && slot.unified_sequence == sequence
    }

    /// Record newly landed Phase B choices for `(layer, sequence)` so
    /// `land_decode_misses` can stream their H2D copies immediately without
    /// waiting for straggler NVMe reads in the same layer.
    ///
    /// Returns `true` when decode DMA is active for this non-draft layer and
    /// the caller should wake `events` even before the final `FILE_ANSWER`.
    pub(crate) fn publish_decode_file_ready(
        &self,
        layer: usize,
        sequence: u64,
        choices: &[usize],
        source: i32,
    ) -> bool {
        let Some(dma) = &self.decode else {
            return false;
        };
        if dma.draft_layers.get(layer).copied().unwrap_or(false) {
            return false;
        }
        let Some(layer_slots) = dma.file_ready.get(layer) else {
            return false;
        };
        {
            let mut slots = layer_slots.lock().expect("decode file_ready");
            let slot_idx = (sequence as usize) % slots.len();
            let slot = &mut slots[slot_idx];
            if slot.sequence < sequence {
                slot.sequence = sequence;
                slot.ready.clear();
            }
            if slot.sequence == sequence {
                slot.ready
                    .extend(choices.iter().map(|&choice| (choice, source, None)));
            }
        }
        dma.file_ready_events.notify();
        true
    }

    /// Record newly read raw Phase B choices for `(layer, sequence)` so
    /// `land_decode_misses` can upload raw stored bytes and run GPU
    /// `repack_weight` on the transfer stream immediately upon NVMe read
    /// completion without waiting for host CPU `RowConversion`.
    pub(crate) fn publish_decode_file_ready_raw(
        &self,
        layer: usize,
        sequence: u64,
        choices: &[usize],
        source: i32,
        raw: super::landing::RawFileEntry,
    ) -> bool {
        let Some(dma) = &self.decode else {
            return false;
        };
        if dma.draft_layers.get(layer).copied().unwrap_or(false) {
            return false;
        }
        let Some(layer_slots) = dma.file_ready.get(layer) else {
            return false;
        };
        {
            let mut slots = layer_slots.lock().expect("decode file_ready");
            if slots.is_empty() {
                drop(raw);
                return false;
            }
            let slot_idx = (sequence as usize) % slots.len();
            let slot = &mut slots[slot_idx];
            if slot.closed || slot.unified_sequence != sequence || slot.sequence > sequence {
                drop(raw);
                return false;
            }
            if slot.sequence < sequence {
                slot.sequence = sequence;
                slot.ready.clear();
            }
            for (idx, &choice) in choices.iter().enumerate() {
                let entry = if idx == 0 { Some(raw.clone()) } else { None };
                slot.ready.push((choice, source, entry));
            }
        }
        dma.file_ready_events.notify();
        true
    }

    /// Wake Phase B of `land_decode_misses` directly (used by `decode::fail`
    /// and fatal teardown without disturbing `shared.events()`).
    pub(crate) fn notify_decode_file_ready(&self) {
        if let Some(dma) = &self.decode {
            dma.file_ready_events.notify();
        }
    }

    /// Whether any on-demand decode DMA flight (`land_decode_misses`) is
    /// currently active (in flight or awaiting `DecodeBack` completion).
    pub(crate) fn demand_active(&self) -> bool {
        self.demand_in_flight.load(Ordering::Acquire) > 0
    }

    /// Acquire a free generation-leased [`DecodeSourceSlot`] for a decode-split
    /// flight (`DecodeFront -> DecodeHits ∥ DMA -> DecodeBack`). Fails if all
    /// slots are still leased by unretired prior flights or quarantined — never
    /// overwrites an in-use slot.
    pub(crate) fn acquire_decode_source_slot(self: &Arc<Self>) -> Result<DecodeSourceLease, String> {
        let dma = self
            .decode
            .as_ref()
            .ok_or("acquire_decode_source_slot called without M7 decode DMA active")?;
        let (slot, generation) = dma
            .pool
            .lock()
            .expect("decode source pool")
            .acquire()
            .ok_or_else(|| "all M7 decode source slots are still leased or quarantined".to_string())?;
        Ok(DecodeSourceLease {
            transport: Arc::clone(self),
            slot,
            generation,
            active: true,
        })
    }

    /// Number of allocated decode source-table ring slots (`0` when decode DMA
    /// is inactive).
    pub(crate) fn decode_source_slot_count(&self) -> usize {
        self.decode.as_ref().map_or(0, |dma| dma.slots.len())
    }

    /// Whether bank record `(group, slot)` has no pending slab-adoption copy
    /// (`Slots::adopt`) queued on the compute queue (`Tensor::is_adopted`).
    /// Returns `true` when decode DMA is inactive (unit tests without stores).
    pub(crate) fn is_bank_slot_adopted(&self, group: usize, slot: usize) -> bool {
        self.decode
            .as_ref()
            .is_none_or(|dma| dma.bank_stores.is_adopted(group, slot))
    }

    /// Acquire a free [`DecodeSourceLease`], waiting on `pool_freed` while
    /// earlier flights in the async `DecodeReactor` pipeline still hold all
    /// source slots. Fails immediately if serving has ended or every slot is
    /// permanently quarantined.
    pub(crate) fn acquire_decode_source_slot_blocking(
        self: &Arc<Self>,
    ) -> Result<DecodeSourceLease, String> {
        let dma = self
            .decode
            .as_ref()
            .ok_or("acquire_decode_source_slot_blocking called without M7 decode DMA active")?;
        let mut pool = dma.pool.lock().expect("decode source pool");
        let started = std::time::Instant::now();
        let mut warned = false;
        loop {
            if let Some((slot, generation)) = pool.acquire() {
                return Ok(DecodeSourceLease {
                    transport: Arc::clone(self),
                    slot,
                    generation,
                    active: true,
                });
            }
            if self.is_ended() {
                return Err("serving ended while waiting for a decode source slot".to_string());
            }
            if !pool.has_leased() {
                return Err(
                    "all M7 decode source slots are permanently quarantined".to_string(),
                );
            }
            if !warned && started.elapsed() >= std::time::Duration::from_secs(5) {
                warned = true;
                tracing::warn!(
                    elapsed_s = started.elapsed().as_secs_f64(),
                    "acquire_decode_source_slot_blocking stalled >5s (all {} slots leased)",
                    dma.slots.len(),
                );
            }
            let (guard, _) = dma
                .pool_freed
                .wait_timeout(pool, std::time::Duration::from_secs(5))
                .expect("decode source pool");
            pool = guard;
        }
    }

    /// Signal the decode layer's `Timeline<Gate>` to `value`: on CUDA with
    /// active H2D DMA (`has_own_dma || !joined_syncs.is_empty()`), orders the
    /// dedicated demand Copy stream after any cross-stream `joined_syncs`
    /// (`cuStreamWaitEvent`) and emits `cuStreamWriteValue32` directly on the
    /// demand Copy stream behind all previously queued demand copies (zero
    /// host wait on DMA); when zero DMA is pending, raises `gate` directly
    /// from the host.
    pub(crate) fn signal_decode_gate(
        &self,
        gate: &seismic::Timeline<seismic::timeline::Gate>,
        value: u64,
        has_own_dma: bool,
        joined_syncs: &[TransferSync],
    ) -> Result<(), String> {
        if has_own_dma || !joined_syncs.is_empty() {
            let dma = self
                .decode
                .as_ref()
                .ok_or("signal_decode_gate called without M7 decode DMA active")?;
            let wait_refs: Vec<&TransferSync> = joined_syncs.iter().collect();
            dma.transfer
                .signal_gate_after(gate, value, &wait_refs)
                .map_err(|err| format!("decode gate signal on transfer queue failed: {err}"))
        } else {
            gate.signal(value)
                .map_err(|err| format!("decode gate host signal failed: {err}"))
        }
    }

    /// Pin a resident VRAM hit record (`dest`) against eviction/reuse while
    /// `DecodeHits` or `DecodeBack` is reading it.
    pub(crate) fn pin_hit_record(self: &Arc<Self>, dest: DestSlot) -> HitRecordLease {
        let mut reg = self.registry.lock().expect("transport registry");
        let pin_id = reg.alloc_consumer_id();
        reg.hit_pins.entry(dest).or_default().insert(pin_id);
        HitRecordLease {
            transport: Arc::clone(self),
            dest,
            pin_id,
            active: true,
        }
    }

    /// Pin all distinct resident VRAM hit slots for `group` in a single
    /// `self.registry` lock acquisition.
    pub(crate) fn pin_hit_records(
        self: &Arc<Self>,
        group: usize,
        slots: &[usize],
    ) -> Vec<HitRecordLease> {
        if slots.is_empty() {
            return Vec::new();
        }
        let mut reg = self.registry.lock().expect("transport registry");
        let mut leases = Vec::with_capacity(slots.len());
        for &slot in slots {
            let dest = DestSlot { group, slot };
            let pin_id = reg.alloc_consumer_id();
            reg.hit_pins.entry(dest).or_default().insert(pin_id);
            leases.push(HitRecordLease {
                transport: Arc::clone(self),
                dest,
                pin_id,
                active: true,
            });
        }
        leases
    }

    /// Contiguous `[SOURCE_ROWS, rows, K] i32` view of the leased flight's
    /// pinned host-mapped `front_sources` buffer (written by `DecodeFront`,
    /// read-only by `DecodeHits` and host).
    pub(crate) fn decode_front_sources_view(&self, token: DecodeSourceToken, rows: u64) -> Result<Tensor, String> {
        let dma = self
            .decode
            .as_ref()
            .ok_or("decode_front_sources_view called without M7 decode DMA active")?;
        if !dma
            .pool
            .lock()
            .expect("decode source pool")
            .is_leased(token.slot, token.generation)
        {
            return Err(format!(
                "decode_front_sources_view called with inactive or stale lease (slot={}, gen={})",
                token.slot, token.generation
            ));
        }
        let source_rows = perchcore_kernels::constants::SOURCE_ROWS;
        let k = dma.selected as u64;
        let len = source_rows * rows * k;
        dma.slots[token.slot]
            .front_sources
            .slice_leading(0, len)
            .and_then(|leading| leading.reshape(&[source_rows, rows, k]))
            .map_err(|error| format!("decode front_sources view failed: {error}"))
    }

    /// Contiguous `[SOURCE_ROWS, rows, K] i32` view of the leased flight's
    /// pinned host-mapped `back_sources` buffer (written by host in
    /// `land_decode_misses`, read-only by `DecodeBack`).
    pub(crate) fn decode_back_sources_view(&self, token: DecodeSourceToken, rows: u64) -> Result<Tensor, String> {
        let dma = self
            .decode
            .as_ref()
            .ok_or("decode_back_sources_view called without M7 decode DMA active")?;
        if !dma
            .pool
            .lock()
            .expect("decode source pool")
            .is_leased(token.slot, token.generation)
        {
            return Err(format!(
                "decode_back_sources_view called with inactive or stale lease (slot={}, gen={})",
                token.slot, token.generation
            ));
        }
        let source_rows = perchcore_kernels::constants::SOURCE_ROWS;
        let k = dma.selected as u64;
        let len = source_rows * rows * k;
        dma.slots[token.slot]
            .back_sources
            .slice_leading(0, len)
            .and_then(|leading| leading.reshape(&[source_rows, rows, k]))
            .map_err(|error| format!("decode back_sources view failed: {error}"))
    }

    pub(crate) fn front_sources_words(&self, slot: usize) -> Words {
        self.decode
            .as_ref()
            .expect("decode dma active")
            .slots[slot]
            .front_sources_words
            .clone()
    }

    pub(crate) fn back_sources_words(&self, slot: usize) -> Words {
        self.decode
            .as_ref()
            .expect("decode dma active")
            .slots[slot]
            .back_sources_words
            .clone()
    }

    pub(crate) fn decode_selected(&self) -> usize {
        self.decode.as_ref().map_or(0, |dma| dma.selected)
    }

    /// Advance the generation for host-tier record `(group, tier_record)` when
    /// its resident expert is evicted or overwritten.
    pub(crate) fn bump_source_generation(&self, group: usize, tier_record: usize) -> u64 {
        self.registry
            .lock()
            .expect("transport registry")
            .bump_source_generation(group, tier_record)
    }

    /// Register a `LinkMover` opportunistic staging hint before posting to
    /// `Copies`. Pins `dest` against reuse until DMA completes and all
    /// consumers (including any demand joiners) release.
    pub(crate) fn register_hint(
        &self,
        key: ExpertKey,
        tier_record: usize,
        dest: DestSlot,
    ) -> TransferId {
        let mut reg = self.registry.lock().expect("transport registry");
        let generation = reg.source_generation(key.group, tier_record);
        let source = SourceRef { tier_record, generation };
        let id = reg.alloc_transfer_id();
        // Replace any stale retired entry on `dest` (an active pinned slot
        // must never be handed to `register_hint`).
        if let Some(&old_id) = reg.by_dest.get(&dest) {
            let can_drop = reg.entries.get(&old_id).is_none_or(TransferEntry::can_retire);
            assert!(
                can_drop,
                "invariant violated: register_hint reused pinned destination slot {dest:?}"
            );
            reg.remove_entry(old_id);
        }
        reg.entries.insert(
            id,
            TransferEntry {
                key,
                source,
                dest,
                hint_owner_active: true,
                consumers: HashSet::new(),
                state: TransferState::Queued,
            },
        );
        reg.by_dest.insert(dest, id);
        reg.by_tier
            .entry((key.group, tier_record))
            .or_default()
            .push(id);
        self.transfers_issued.fetch_add(1, Ordering::Relaxed);
        id
    }

    /// Attach the hardware `TransferSync` event once `Copies::issue` submits
    /// the staging batch to the copy engine, making it joinable by demand.
    pub(crate) fn attach_sync(&self, id: TransferId, sync: TransferSync) {
        let mut reg = self.registry.lock().expect("transport registry");
        let can_attach = reg
            .entries
            .get(&id)
            .is_some_and(|entry| matches!(entry.state, TransferState::Queued | TransferState::InFlight { .. }));
        if can_attach {
            reg.set_entry_state(id, TransferState::InFlight { sync: Some(sync) });
        } else {
            reg.deferred_syncs.push(sync);
        }
    }

    /// Mark a transfer's hardware DMA complete (`InFlight -> Landed`).
    /// Retires the entry immediately if both hint ownership and all demand
    /// consumers have already detached. Never drops a `TransferSync` under
    /// `self.registry` lock (callers outside `Residency` call
    /// [`Self::drain_deferred_syncs`]).
    pub(crate) fn complete_dma(&self, id: TransferId) {
        let wake = {
            let mut reg = self.registry.lock().expect("transport registry");
            let is_faulted = reg
                .entries
                .get(&id)
                .is_none_or(|entry| matches!(entry.state, TransferState::Faulted));
            if !is_faulted {
                reg.set_entry_state(id, TransferState::Landed);
            }
            let retire = reg.entries.get(&id).is_some_and(TransferEntry::can_retire);
            if retire {
                reg.remove_entry(id);
            }
            retire && std::mem::take(&mut reg.unpin_waiter)
        };
        if wake {
            self.notify_unpin();
        }
    }

    /// Cancel an unbegun hint (still `Queued` in `Copies` with zero demand
    /// consumers). Returns `true` if removed.
    pub(crate) fn cancel_unbegun_hint(&self, id: TransferId) -> bool {
        let mut reg = self.registry.lock().expect("transport registry");
        let can_cancel = reg.entries.get(&id).is_some_and(|entry| {
            matches!(entry.state, TransferState::Queued) && entry.consumers.is_empty()
        });
        if can_cancel {
            reg.remove_entry(id);
        }
        can_cancel
    }

    /// Atomically cancel unissued own-write demand transfers under ONE registry
    /// lock: detaches and disarms the owner's leases and removes each entry
    /// from all join/destination indexes WITHOUT transitioning through
    /// `TransferState::Landed` (so `join_by_tier_record` can never observe an
    /// untouched destination as `Landed` with `sync = None`).
    pub(crate) fn cancel_unissued_dma(
        &self,
        transfer_ids: &mut Vec<TransferId>,
        owner_leases: &mut Vec<ConsumerLease>,
    ) {
        let wake = {
            let mut reg = self.registry.lock().expect("transport registry");
            for lease in owner_leases.drain(..) {
                let (id, consumer_id) = (lease.transfer_id, lease.consumer_id);
                if let Some(entry) = reg.entries.get_mut(&id) {
                    entry.consumers.remove(&consumer_id);
                }
                lease.disarm();
            }
            let mut removed_any = false;
            for id in transfer_ids.drain(..) {
                if let Some(entry) = reg.entries.get(&id) {
                    assert!(
                        matches!(entry.state, TransferState::InFlight { sync: None }),
                        "cancel_unissued_dma called on non-unissued transfer {id:?}"
                    );
                    assert!(
                        entry.consumers.is_empty(),
                        "unissued transfer {id:?} (sync=None, non-joinable) must have no other consumers"
                    );
                    reg.remove_entry(id);
                    removed_any = true;
                }
            }
            removed_any && std::mem::take(&mut reg.unpin_waiter)
        };
        if wake {
            self.notify_unpin();
        }
    }

    /// Mark a transfer faulted and quarantine its destination slot so neither
    /// joiners nor future allocations can observe partial/corrupt bytes.
    pub(crate) fn fault_transfer(&self, id: TransferId, _reason: String) {
        let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
        let dest = if let Some(entry) = reg.entries.get_mut(&id) {
            entry.hint_owner_active = false;
            Some(entry.dest)
        } else {
            None
        };
        if let Some(dest) = dest {
            reg.set_entry_state(id, TransferState::Faulted);
            reg.quarantined.insert(dest);
        }
    }

    /// Quarantine an own-write batch whose hardware completion is unproven:
    /// faults every transfer, quarantines its destination slot, disarms owner
    /// leases (keeping consumer pins live in `Registry` without `Arc` cycles),
    /// and retains source/destination backing tensors until `ExpertTransport`
    /// teardown. Non-blocking and panic-free (safe to call from `Drop`).
    fn quarantine_uncertain_own(
        &self,
        transfer_ids: &mut Vec<TransferId>,
        owner_leases: &mut Vec<ConsumerLease>,
        backing: &mut Vec<Tensor>,
        _reason: &str,
    ) {
        let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
        for id in transfer_ids.drain(..) {
            let dest = if let Some(entry) = reg.entries.get_mut(&id) {
                entry.hint_owner_active = false;
                Some(entry.dest)
            } else {
                None
            };
            if let Some(dest) = dest {
                reg.set_entry_state(id, TransferState::Faulted);
                reg.quarantined.insert(dest);
            }
        }
        for lease in owner_leases.drain(..) {
            lease.disarm();
        }
        reg.quarantined_backing.append(backing);
    }

    /// Defer `TransferSync` handles to be dropped later outside locks and
    /// callback threads. Non-blocking and panic-free (safe to call from `Drop`).
    fn defer_syncs(&self, mut syncs: Vec<TransferSync>) {
        if syncs.is_empty() {
            return;
        }
        let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
        reg.deferred_syncs.append(&mut syncs);
    }

    fn defer_d2h(&self, mut items: Vec<DeferredD2h>) {
        if items.is_empty() {
            return;
        }
        let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
        reg.deferred_d2h.append(&mut items);
    }

    fn quarantine_raw_holds(&self, mut holds: Vec<Arc<super::landing::RawH2dHold>>) {
        if holds.is_empty() {
            return;
        }
        let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
        reg.quarantined_raw_holds.append(&mut holds);
    }

    pub(in crate::experts) fn install_decode_drop_sink(
        &self,
        sender: std::sync::mpsc::Sender<DecodeDropGarbage>,
    ) {
        *self
            .decode_drop_sink
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(sender);
    }

    pub(in crate::experts) fn clear_decode_drop_sink(&self) {
        *self
            .decode_drop_sink
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub(in crate::experts) fn install_decode_reactor_probe(&self, probe: DecodeReactorProbe) {
        *self
            .decode_reactor_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(probe);
    }

    pub(in crate::experts) fn clear_decode_reactor_probe(&self) {
        *self
            .decode_reactor_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub(crate) fn decode_reactor_progress(&self) -> Option<DecodeReactorProgress> {
        let probe = self
            .decode_reactor_probe
            .try_lock()
            .ok()
            .and_then(|guard| guard.clone())?;
        Some(probe())
    }

    pub(crate) fn decode_reactor_active(&self) -> bool {
        self.decode_reactor_progress()
            .is_some_and(DecodeReactorProgress::is_active)
    }

    pub(crate) fn describe_decode_reactor(&self) -> String {
        match self.decode_reactor_progress() {
            Some(p) => format!(
                "submitted={}, settled={}, completed={}, cursor={}, phase={}",
                p.submitted, p.settled, p.completed, p.cursor, p.phase
            ),
            None => "inactive".into(),
        }
    }

    fn defer_drop(&self, garbage: DecodeDropGarbage) {
        if garbage.is_empty() {
            return;
        }
        let sender = self
            .decode_drop_sink
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(sender) = sender {
            // If the receiver already shut down during teardown, drop directly.
            let _ = sender.send(garbage);
        }
    }

    fn quarantine_d2h_uncertain(
        &self,
        mut backing: Vec<Tensor>,
        mut tickets: Vec<super::landing::D2hWarmTicket>,
    ) {
        let mut reg = self.registry.lock().unwrap_or_else(|e| e.into_inner());
        reg.quarantined_backing.append(&mut backing);
        reg.quarantined_d2h_tickets.append(&mut tickets);
    }

    /// Wait on the decode transfer stream for `value` (used when explicitly
    /// aborting a `BeforeBack` `DecodeLanding` outside all residency locks).
    pub(crate) fn wait_decode_dma(&self, value: u64, timeout: std::time::Duration) -> Result<bool, String> {
        let Some(dma) = &self.decode else {
            return Err("wait_decode_dma called without decode DMA state".into());
        };
        dma.transfer.wait(value, timeout).map_err(|e| e.to_string())
    }

    /// Drop retired `TransferSync` (`Arc<seismic_cuda::Event>`) handles OUTSIDE
    /// both `self.registry` and `Residency` / `NoBlockingAllocationGuard`.
    pub(crate) fn drain_deferred_syncs(&self) {
        seismic::memory::assert_blocking_allocation_allowed("ExpertTransport::drain_deferred_syncs");
        let (syncs, completed_d2h) = {
            let mut reg = self.registry.lock().expect("transport registry");
            let syncs = std::mem::take(&mut reg.deferred_syncs);
            let mut still_pending = Vec::new();
            let mut done = Vec::new();
            for item in reg.deferred_d2h.drain(..) {
                if matches!(item.sync.is_reached(), Ok(true)) {
                    done.push(item);
                } else {
                    still_pending.push(item);
                }
            }
            reg.deferred_d2h = still_pending;
            (syncs, done)
        };
        drop(syncs);
        let mut garbage = DecodeDropGarbage::default();
        for mut item in completed_d2h {
            garbage.tensors.append(&mut item._backing);
            for ticket in item.tickets {
                ticket.finish(false);
            }
            for pin in item.source_pins {
                self.detach_consumer(pin.transfer_id, pin.consumer_id);
            }
        }
        self.defer_drop(garbage);
    }

    /// Called by `LinkMover` / `Directory::drain_staging_with` when a staging
    /// slot's target step has been served and the directory wants to return
    /// `dest` to `Record::StageIdle`.
    ///
    /// Detaches hint ownership, and returns `true` ONLY when DMA is complete,
    /// zero demand consumers remain pinned to `dest`, and `dest` is not
    /// quarantined.
    pub(crate) fn try_release_hint_slot(&self, dest: DestSlot) -> bool {
        let mut reg = self.registry.lock().expect("transport registry");
        let hit_pinned = reg.hit_pins.get(&dest).is_some_and(|pins| !pins.is_empty());
        if reg.quarantined.contains(&dest) {
            if let Some(&id) = reg.by_dest.get(&dest) {
                if let Some(entry) = reg.entries.get_mut(&id) {
                    entry.hint_owner_active = false;
                }
            }
            return false;
        }
        let Some(&id) = reg.by_dest.get(&dest) else {
            return !hit_pinned;
        };
        let Some(entry) = reg.entries.get_mut(&id) else {
            return !hit_pinned;
        };
        entry.hint_owner_active = false;
        if entry.can_retire() {
            reg.remove_entry(id);
            !hit_pinned
        } else {
            false
        }
    }

    /// Whether `dest` can be safely reused by a resize or slot allocator
    /// (zero pending DMA, zero consumers, not quarantined, hint owner gone).
    pub(crate) fn can_reuse_slot(&self, dest: DestSlot) -> bool {
        self.registry
            .lock()
            .expect("transport registry")
            .can_reuse_slot(dest)
    }

    /// Evaluate `f` with a batch slot-reuse predicate under a single
    /// `registry` mutex acquisition (avoids per-slot lock churn when scanning
    /// candidate slots in `Directory`).
    pub(crate) fn with_slot_reuse<R>(&self, f: impl FnOnce(&mut dyn FnMut(DestSlot) -> bool) -> R) -> R {
        let reg = self.registry.lock().expect("transport registry");
        let mut check = |dest: DestSlot| reg.can_reuse_slot(dest);
        f(&mut check)
    }

    /// Evaluate `f` with a batch [`SlotReuse`] classifier under a single
    /// `registry` mutex acquisition so `Directory::drain_with_status` can
    /// distinguish permanently quarantined slots from temporarily pinned ones.
    pub(crate) fn with_slot_reuse_status<R>(&self, f: impl FnOnce(&mut dyn FnMut(DestSlot) -> SlotReuse) -> R) -> R {
        let reg = self.registry.lock().expect("transport registry");
        let mut check = |dest: DestSlot| reg.slot_reuse(dest);
        f(&mut check)
    }

    /// Like [`Self::with_slot_reuse_status`], additionally arming a one-shot
    /// wakeup on the watcher's `Events` channel under the same `registry`
    /// mutex whenever any checked slot reports [`SlotReuse::Pinned`]. When the
    /// blocking `HitRecordLease` or `ConsumerLease` subsequently releases, the
    /// watcher wakes immediately with zero lost-wakeup window.
    pub(crate) fn with_slot_reuse_status_waiting<R>(
        &self,
        f: impl FnOnce(&mut dyn FnMut(DestSlot) -> SlotReuse) -> R,
    ) -> R {
        let mut reg = self.registry.lock().expect("transport registry");
        let mut pinned = false;
        let out = {
            let mut check = |dest: DestSlot| {
                let status = reg.slot_reuse(dest);
                if status == SlotReuse::Pinned {
                    pinned = true;
                }
                status
            };
            f(&mut check)
        };
        if pinned {
            reg.unpin_waiter = true;
        }
        out
    }

    /// Whether [`Self::end_serving`] has been called (fatal fault or clean
    /// watcher stop).
    pub(crate) fn is_ended(&self) -> bool {
        self.ended.load(Ordering::Acquire)
    }

    /// Detach a single demand consumer without cancelling pending DMA or
    /// disturbing any other consumer on the same transfer.
    fn detach_consumer(&self, id: TransferId, consumer_id: u64) {
        let wake = {
            let mut reg = self.registry.lock().expect("transport registry");
            let (unpinned, retire) = if let Some(entry) = reg.entries.get_mut(&id) {
                let removed = entry.consumers.remove(&consumer_id);
                let unpinned = removed && entry.consumers.is_empty();
                (unpinned, entry.can_retire())
            } else {
                (false, false)
            };
            if retire {
                reg.remove_entry(id);
            }
            (unpinned || retire) && std::mem::take(&mut reg.unpin_waiter)
        };
        if wake {
            self.notify_unpin();
        }
    }

    /// Try to join an active `InFlight { sync: Some(_) }` or `Landed` transfer
    /// for `(group, layer, tier_record)` at its current source generation.
    pub(crate) fn join_by_tier_record(
        self: &Arc<Self>,
        group: usize,
        layer: usize,
        tier_record: usize,
    ) -> Option<JoinedTransfer> {
        let mut reg = self.registry.lock().expect("transport registry");
        let joined = Self::join_by_tier_record_locked(self, &mut reg, group, layer, tier_record)?;
        self.demand_joins.fetch_add(1, Ordering::Relaxed);
        Some(joined)
    }

    /// Batched [`Self::join_by_tier_record`] across all `tier_records` for
    /// `(group, layer)` in a single `self.registry` lock acquisition.
    /// Returns `(joined_pairs, remaining_to_claim)`.
    fn join_by_tier_records(
        self: &Arc<Self>,
        group: usize,
        layer: usize,
        tier_records: &[usize],
    ) -> (Vec<(usize, JoinedTransfer)>, Vec<u32>) {
        let mut joined = Vec::new();
        let mut to_claim = Vec::with_capacity(tier_records.len());
        let mut reg = self.registry.lock().expect("transport registry");
        for &tier_record in tier_records {
            if let Some(hit) = Self::join_by_tier_record_locked(self, &mut reg, group, layer, tier_record) {
                joined.push((tier_record, hit));
            } else {
                to_claim.push(tier_record as u32);
            }
        }
        drop(reg);
        if !joined.is_empty() {
            self.demand_joins
                .fetch_add(joined.len() as u64, Ordering::Relaxed);
        }
        (joined, to_claim)
    }

    fn join_by_tier_record_locked(
        self: &Arc<Self>,
        reg: &mut Registry,
        group: usize,
        layer: usize,
        tier_record: usize,
    ) -> Option<JoinedTransfer> {
        let generation = reg.source_generation(group, tier_record);
        let id = reg
            .by_tier
            .get(&(group, tier_record))?
            .iter()
            .copied()
            .find(|id| {
                reg.entries.get(id).is_some_and(|entry| {
                    entry.key.group == group
                        && entry.key.layer == layer
                        && entry.source == SourceRef { tier_record, generation }
                        && !reg.quarantined.contains(&entry.dest)
                        && entry.is_joinable()
                })
            })?;
        let consumer_id = reg.alloc_consumer_id();
        let entry = reg.entries.get_mut(&id)?;
        entry.consumers.insert(consumer_id);
        let dest = entry.dest;
        let sync = match &entry.state {
            TransferState::InFlight { sync } => sync.clone(),
            TransferState::Landed => None,
            TransferState::Queued | TransferState::Faulted => unreachable!(),
        };
        Some(JoinedTransfer {
            dest,
            sync,
            lease: ConsumerLease {
                transport: Arc::clone(self),
                transfer_id: id,
                consumer_id,
                active: true,
            },
        })
    }

    /// Reserve an unpinned, unquarantined unified `DemandLanding` slot for a
    /// fresh demand copy under its true `(group, layer, expert)` identity,
    /// returning `(TransferId, ConsumerLease)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::experts) fn begin_demand_transfer(
        self: &Arc<Self>,
        group: usize,
        layer: usize,
        expert: usize,
        tier_record: usize,
        dest: DestSlot,
    ) -> (TransferId, ConsumerLease) {
        let mut reg = self.registry.lock().expect("transport registry");
        let res = Self::begin_demand_transfer_locked(self, &mut reg, group, layer, expert, tier_record, dest);
        drop(reg);
        self.transfers_issued.fetch_add(1, Ordering::Relaxed);
        res
    }

    /// Batched [`Self::begin_demand_transfer`] for all freshly claimed demand
    /// slots in one layer in a single `self.registry` lock acquisition.
    pub(in crate::experts) fn begin_demand_transfers(
        self: &Arc<Self>,
        group: usize,
        layer: usize,
        fresh_landed: &[(usize, usize, Option<(usize, usize)>)],
    ) -> (Vec<TransferId>, Vec<DemandSlot>, Vec<ConsumerLease>) {
        let mut batch_ids = Vec::with_capacity(fresh_landed.len());
        let mut batch_slots = Vec::with_capacity(fresh_landed.len());
        let mut batch_leases = Vec::with_capacity(fresh_landed.len());
        let mut reg = self.registry.lock().expect("transport registry");
        for &(tier_record, slot, staged) in fresh_landed {
            let (target_layer, target_expert) = staged.unwrap_or((layer, tier_record));
            let (id, lease) = Self::begin_demand_transfer_locked(
                self,
                &mut reg,
                group,
                target_layer,
                target_expert,
                tier_record,
                DestSlot { group, slot },
            );
            batch_ids.push(id);
            batch_slots.push(DemandSlot { group, slot, staged });
            batch_leases.push(lease);
        }
        drop(reg);
        if !fresh_landed.is_empty() {
            self.transfers_issued
                .fetch_add(fresh_landed.len() as u64, Ordering::Relaxed);
        }
        (batch_ids, batch_slots, batch_leases)
    }

    fn begin_demand_transfer_locked(
        self: &Arc<Self>,
        reg: &mut Registry,
        group: usize,
        layer: usize,
        expert: usize,
        tier_record: usize,
        dest: DestSlot,
    ) -> (TransferId, ConsumerLease) {
        let generation = reg.source_generation(group, tier_record);
        let id = reg.alloc_transfer_id();
        let consumer_id = reg.alloc_consumer_id();
        let mut consumers = HashSet::with_capacity(1);
        consumers.insert(consumer_id);
        reg.entries.insert(
            id,
            TransferEntry {
                key: ExpertKey { group, layer, expert },
                source: SourceRef { tier_record, generation },
                dest,
                hint_owner_active: false,
                consumers,
                state: TransferState::InFlight { sync: None },
            },
        );
        reg.by_dest.insert(dest, id);
        reg.by_tier
            .entry((group, tier_record))
            .or_default()
            .push(id);
        (
            id,
            ConsumerLease {
                transport: Arc::clone(self),
                transfer_id: id,
                consumer_id,
                active: true,
            },
        )
    }

    /// Inspect pinned `DecodeSources` written by `DecodeFront` for streamed
    /// layer `layer` over `rows` rows in two overlapped phases:
    ///
    /// - **Phase A (immediate, zero NVMe wait):** for every already-in-RAM
    ///   host-tier miss (`source <= -2`, `tier_record = -2 - source`), join any
    ///   in-flight or landed `LinkMover` (`Promote`/`Stage`) or demand transfer,
    ///   or claim a unified `Record::Free -> Record::DemandLanding` slot via
    ///   `claim_slot` and fire ONE batched `cuMemcpyHtoDAsync` (`copy_synced`)
    ///   immediately so PCIe Gen5 DMA runs concurrently with any pending NVMe
    ///   landing + CPU conversion.
    /// - **Phase B (incremental, overlapped with Phase A PCIe DMA):** when
    ///   `DecodeFront` posted a file request (`file.requested(sequence, 0)`),
    ///   wake `Requests` immediately, drain each newly-landed expert published
    ///   by `Answer::publish` via [`Self::publish_decode_file_ready`] and fire
    ///   its `cuMemcpyHtoDAsync` on the same FIFO DMA stream immediately while
    ///   slower NVMe reads in the same layer are still in flight (promoting any
    ///   CPU-pending `SOURCE_SITE == -2` to GPU DMA since `routed_site_request`
    ///   already ran in `DecodeFront`), then perform an authoritative final
    ///   pass once `file.answered(sequence, 0)` (or serving ends).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn land_decode_misses(
        self: &Arc<Self>,
        group: usize,
        layer: usize,
        sequence: u64,
        rows: u64,
        split_hits: bool,
        source_lease: DecodeSourceLease,
        hits_submitted: bool,
        claim_slots: impl FnMut(usize, &[u32], Option<usize>) -> Vec<super::directory::DemandSlotClaim>,
        abort_slots: impl FnMut(&[(usize, usize)]),
        wake_site: impl FnOnce(),
        is_serving_ended: impl Fn() -> bool,
        record_dma: impl FnOnce(bool, u64, u64, u64),
    ) -> Result<DecodeLanding, String> {
        let dma = self
            .decode
            .as_ref()
            .ok_or("land_decode_misses called without decode DMA active")?;
        if !source_lease.active
            || !dma
                .pool
                .lock()
                .expect("decode source pool")
                .is_leased(source_lease.slot, source_lease.generation)
        {
            return Err(format!(
                "land_decode_misses called with inactive or stale source lease (slot={}, gen={})",
                source_lease.slot, source_lease.generation
            ));
        }
        let slot_idx = source_lease.slot;
        let mut claim_slots = claim_slots;
        self.land_decode_misses_slot(
            group,
            layer,
            sequence,
            rows,
            split_hits,
            slot_idx,
            Some(source_lease),
            hits_submitted,
            false,
            false,
            |g, tier_records, replenish, _nonblocking| claim_slots(g, tier_records, replenish),
            abort_slots,
            wake_site,
            || {},
            is_serving_ended,
            record_dma,
            |_, _| Ok(()),
            || Ok(()),
        )
    }

    /// Count distinct unhandled missing experts currently queued in `file` for
    /// `sequence`, scoping Phase-B NVMe demand admission strictly to remaining
    /// outstanding misses.
    fn count_outstanding_file_experts(
        file: &super::ExchangeTable,
        sequence: u64,
        count: usize,
        handled_choices: &[bool],
    ) -> usize {
        let file_count = usize::try_from(
            file.load(sequence, 0, perchcore_kernels::constants::FILE_COUNT),
        )
        .unwrap_or(0)
        .min(count)
        .min(handled_choices.len());
        let mut seen_experts: Vec<i32> = Vec::with_capacity(file_count);
        for (choice, &handled) in handled_choices[..file_count].iter().enumerate() {
            if handled {
                continue;
            }
            let entry = perchcore_kernels::constants::FILE_ENTRY(choice as u64);
            let expert =
                file.load(sequence, 0, entry + perchcore_kernels::constants::FILE_CHOICE);
            if expert >= 0 && !seen_experts.contains(&expert) {
                seen_experts.push(expert);
            }
        }
        seen_experts.len()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn land_decode_misses_slot(
        self: &Arc<Self>,
        group: usize,
        layer: usize,
        sequence: u64,
        rows: u64,
        split_hits: bool,
        slot_idx: usize,
        source_lease: Option<DecodeSourceLease>,
        hits_submitted: bool,
        preserve_back_sources: bool,
        direct_tier: bool,
        mut claim_slots: impl FnMut(usize, &[u32], Option<usize>, bool) -> Vec<super::directory::DemandSlotClaim>,
        mut abort_slots: impl FnMut(&[(usize, usize)]),
        wake_site: impl FnOnce(),
        mut on_file_wait_enter: impl FnMut(),
        is_serving_ended: impl Fn() -> bool,
        record_dma: impl FnOnce(bool, u64, u64, u64),
        mut on_phase_a_ready: impl FnMut(bool, &[TransferSync]) -> Result<(), String>,
        mut wait_host_done: impl FnMut() -> Result<(), String>,
    ) -> Result<DecodeLanding, String> {
        let dma = self
            .decode
            .as_ref()
            .ok_or("land_decode_misses_slot called without decode DMA active")?;
        let stack = dma.stack_of[layer];
        let front = &dma.slots[slot_idx].front_sources_words;
        let back = &dma.slots[slot_idx].back_sources_words;
        let file_src = &dma.slots[slot_idx].file_sources_words;
        let file = dma.files.get(layer);
        let file_pending = file.is_some_and(|f| f.requested(sequence, 0));
        if file_pending {
            // Wake `Requests` immediately so NVMe demand reads start with zero
            // poll-interval lag while we prepare Phase A DMA.
            dma.events.notify();
        }
        let mut tx = match source_lease {
            Some(lease) => IssuedDemandBatch::with_source_lease(
                Arc::clone(self),
                layer,
                sequence,
                lease,
                hits_submitted,
            ),
            None => {
                let mut batch = IssuedDemandBatch::new(Arc::clone(self), layer, sequence);
                if hits_submitted {
                    // Unified single-graph path (`DecodeReactor`): the whole
                    // `DecodeFront -> land_gate -> DecodeBack` graph was already
                    // submitted before `commit_flight`, so joined reader leases
                    // and own writes carry `ComputeUse::BackSubmitted` through
                    // both success and error/drop paths.
                    batch.mark_back_submitted();
                }
                batch
            }
        };
        let stage_base = dma.stage_bases.get(group).copied().unwrap_or(0) as usize;
        let stage_slots = dma.stage_slots_per_layer.get(layer).copied().unwrap_or(0) as usize;
        let has_gpu_repack = dma
            .gpu_repack
            .as_ref()
            .and_then(|plan| plan.groups.get(group).and_then(Option::as_ref))
            .is_some();
        // Reserve up to 4 tail stage slots (`stage_base + 0..raw_stage_cap`)
        // for batched GPU `repack_weight` raw staging when `file_pending &&
        // has_gpu_repack`, leaving the remaining tail stage slots (`4..16`)
        // available for `allow_nonblocking` and flight-owned overflow staging
        // so `a_claim_ms` and `overflow` stay at zero.
        struct TailSlotPool {
            tail: std::ops::Range<usize>,
            reclaimed: std::ops::Range<usize>,
        }
        impl TailSlotPool {
            fn new(raw_stage_cap: usize, stage_slots: usize) -> Self {
                Self { tail: raw_stage_cap.min(stage_slots)..stage_slots, reclaimed: 0..0 }
            }
            fn reserve_up_to(&mut self, end: usize) {
                let clamped = end.min(self.tail.end);
                if clamped > self.tail.start {
                    self.tail.start = clamped;
                }
            }
            fn remaining(&self) -> usize {
                self.tail.len() + self.reclaimed.len()
            }
            fn peek(&self) -> Option<usize> {
                if !self.tail.is_empty() {
                    Some(self.tail.start)
                } else if !self.reclaimed.is_empty() {
                    Some(self.reclaimed.start)
                } else {
                    None
                }
            }
            fn commit_peek(&mut self) {
                if !self.tail.is_empty() {
                    self.tail.start += 1;
                } else if !self.reclaimed.is_empty() {
                    self.reclaimed.start += 1;
                }
            }
            fn reclaim_wave1(&mut self, wave1_range: std::ops::Range<usize>) {
                debug_assert!(self.reclaimed.is_empty(), "wave 1 reclaimed at most once");
                debug_assert!(
                    wave1_range.end <= self.tail.start,
                    "wave 1 tail range {wave1_range:?} must lie strictly below Phase B tail cursor {}",
                    self.tail.start
                );
                self.reclaimed = wave1_range;
            }
        }
        let raw_stage_cap: usize = if file_pending && has_gpu_repack && stage_slots > 0 {
            stage_slots.min(4)
        } else {
            0
        };
        let mut tail_pool = TailSlotPool::new(raw_stage_cap, stage_slots);
        let mut pinned_hits: Vec<usize> = Vec::new();
        let layer_selected = dma.layer_selected(layer);
        let count = (rows as usize) * layer_selected;
        let site_base = (perchcore_kernels::constants::SOURCE_SITE as usize) * count;
        let mut dma_sources = Vec::with_capacity(count);
        let mut unique_a: Vec<(usize, usize)> = Vec::new(); // (tier_record, hit_count)
        let mut unique_gpu_tiers: Vec<usize> = Vec::new();
        let mut unique_cpu_sites: Vec<i32> = Vec::new();
        let is_resident_slot = |w: i32| -> Option<usize> {
            if w < 0 {
                return None;
            }
            let s = w as usize;
            if stage_slots > 0 && s >= stage_base && s < stage_base + stage_slots {
                return None;
            }
            Some(s)
        };
        for idx in 0..count {
            let word = front.load(idx);
            let site_word = front.load(site_base + idx);
            if let Some(slot) = is_resident_slot(word) {
                if !pinned_hits.contains(&slot) {
                    pinned_hits.push(slot);
                }
            }
            let effective_word = if preserve_back_sources {
                // `routed_stage_host` already wrote `back_sources`: VRAM hits
                // (masked to `-1` if `split_hits`), SM-staged experts
                // (`stage_base + s`), and `SOURCE_SITE` — or `resolve_mesh_back_sources`
                // bound `BindTier0Slot(slot_id)` on `P >= 2`. Only entries still
                // `<= -2` require residual Phase A CE DMA.
                let w = back.load(idx);
                if stage_slots > 0 && w >= 0 {
                    let s = w as usize;
                    if s >= stage_base && s < stage_base + stage_slots {
                        tail_pool.reserve_up_to(s - stage_base + 1);
                    }
                }
                w
            } else {
                let back_word = if split_hits && word >= 0 { -1 } else { word };
                back.store(idx, back_word);
                back.store(site_base + idx, if split_hits && site_word == -2 { -1 } else { site_word });
                word
            };
            if let Some(slot) = is_resident_slot(effective_word) {
                if !pinned_hits.contains(&slot) {
                    pinned_hits.push(slot);
                }
            }
            dma_sources.push(effective_word);
            if effective_word <= -2 {
                let tier_record = (-2i64 - i64::from(effective_word)) as usize;
                if !unique_gpu_tiers.contains(&tier_record) {
                    unique_gpu_tiers.push(tier_record);
                }
                if !direct_tier {
                    if let Some(entry) = unique_a.iter_mut().find(|(tr, _)| *tr == tier_record) {
                        entry.1 += 1;
                    } else {
                        unique_a.push((tier_record, 1));
                    }
                }
            }
            if site_word >= 0 && !unique_cpu_sites.contains(&site_word) {
                unique_cpu_sites.push(site_word);
            }
        }
        // Pin all distinct resident VRAM hit records in one lock acquisition
        // through `DecodeHits` / `DecodeBack` retirement.
        for lease in self.pin_hit_records(group, &pinned_hits) {
            tx.record_hit_lease(lease);
        }
        if !unique_cpu_sites.is_empty() {
            // Wake the CPU site's parked noticer immediately so `expert-compute`
            // overlaps with `cuMemcpyHtoDAsync` without waiting for
            // `NOTICER_PARK_INTERVAL` (100 us).
            wake_site();
        }
        let region_bytes = dma.bank_stores.region_bytes(group);
        let expert_bytes: u64 = region_bytes.iter().copied().sum();
        let cpu_sited = unique_cpu_sites.len() as u64;
        let upload_back_sources_dev = |tx: &mut IssuedDemandBatch| -> Result<(), String> {
            let Some(dev) = &dma.slots[slot_idx].back_sources_dev else {
                return Ok(());
            };
            let bytes = (perchcore_kernels::constants::SOURCE_ROWS as u64) * (count as u64) * 4;
            if bytes == 0 {
                return Ok(());
            }
            let item = [TransferItem::Run(TransferRun {
                source: &dma.slots[slot_idx].back_sources,
                source_offset: 0,
                destination: dev,
                destination_offset: 0,
                bytes,
            })];
            let (_value, sync) = dma
                .transfer
                .copy_synced(&item)
                .map_err(|err| format!("back_sources_dev upload failed: {err}"))?;
            tx.latest_dma_sync = Some(sync);
            Ok(())
        };
        let upload_file_sources_dev = |tx: &mut IssuedDemandBatch| -> Result<(), String> {
            let Some(dev) = &dma.slots[slot_idx].file_sources_dev else {
                return Ok(());
            };
            let bytes = (perchcore_kernels::constants::SOURCE_ROWS as u64) * (count as u64) * 4;
            if bytes == 0 {
                return Ok(());
            }
            let item = [TransferItem::Run(TransferRun {
                source: &dma.slots[slot_idx].file_sources,
                source_offset: 0,
                destination: dev,
                destination_offset: 0,
                bytes,
            })];
            let (_value, sync) = dma
                .transfer
                .copy_synced(&item)
                .map_err(|err| format!("file_sources_dev upload failed: {err}"))?;
            tx.latest_dma_sync = Some(sync);
            Ok(())
        };

        let upload_unmasked_back_and_misses_dev = |tx: &mut IssuedDemandBatch| -> Result<(), String> {
            let site_base = count;
            for choice in 0..count {
                let front_word = front.load(choice);
                // Under `direct_tier`, `DecodeHits (late == 3)` already computed
                // `gate_up` for both VRAM hits (`>= 0`) and host-RAM misses
                // (`<= -2`), so `file_sources` publishes only file-owned (`-1`)
                // work landed by Phase B (and preserves `site` for CPU-sited).
                let include_in_file = if direct_tier {
                    front_word == -1
                } else {
                    front_word < 0
                };
                let rec = if include_in_file { back.load(choice) } else { -1 };
                let site = if include_in_file { back.load(site_base + choice) } else { -1 };
                file_src.store(choice, rec);
                file_src.store(site_base + choice, site);
            }
            let bytes = (perchcore_kernels::constants::SOURCE_ROWS as u64) * (count as u64) * 4;
            if bytes == 0 {
                return Ok(());
            }
            let mut items = Vec::with_capacity(2);
            if let Some(dev) = &dma.slots[slot_idx].back_sources_dev {
                items.push(TransferItem::Run(TransferRun {
                    source: &dma.slots[slot_idx].back_sources,
                    source_offset: 0,
                    destination: dev,
                    destination_offset: 0,
                    bytes,
                }));
            }
            if let Some(dev) = &dma.slots[slot_idx].file_sources_dev {
                items.push(TransferItem::Run(TransferRun {
                    source: &dma.slots[slot_idx].file_sources,
                    source_offset: 0,
                    destination: dev,
                    destination_offset: 0,
                    bytes,
                }));
            }
            if !items.is_empty() {
                let (_value, sync) = dma
                    .transfer
                    .copy_synced(&items)
                    .map_err(|err| format!("back_sources_dev + file_sources_dev upload failed: {err}"))?;
                tx.latest_dma_sync = Some(sync);
            }
            Ok(())
        };

        if unique_a.is_empty() && !file_pending {
            if split_hits {
                upload_back_sources_dev(&mut tx)?;
                on_phase_a_ready(tx.latest_dma_sync.is_some(), &tx.joined_syncs)?;
            } else {
                upload_unmasked_back_and_misses_dev(&mut tx)?;
            }
            let census = DecodeLayerCensus {
                rows,
                gpu_host_misses: unique_gpu_tiers.len() as u64,
                cpu_sited,
                dma_landed: 0,
                dma_joined: 0,
                dma_overflow: 0,
                expert_bytes,
            };
            record_dma(true, 0, 0, 0);
            return Ok(tx.into_landing(census));
        }

        let mut unique_layer_tiers: Vec<usize> = unique_gpu_tiers;
        let mut resolved: Vec<(usize, usize)> = Vec::with_capacity(unique_a.len());
        let mut bytes_landed: u64 = 0;
        let mut overflow_experts: u64 = 0;
        let mut joined_experts: u64 = 0;
        let mut fresh_claimed: usize = 0;
        let mut replenish_called = false;
        let mut a_claim_ns: u64 = 0;
        let mut a_copy_ns: u64 = 0;
        let mut b_wait_ns: u64 = 0;
        let mut b_issue_ns: u64 = 0;

        // Shared helper: join existing transfers, then batch-claim unified
        // `Record::Free` slots in a single `residency::lock_deferred` hold via
        // `claim_slots`, then issue one batched `copy_synced` on `dma.transfer`
        // outside all residency locks. When `raw_map` carries direct NVMe
        // pinned-staging payloads (`Placer::Tier` GPU repack), uploads raw
        // stored bytes into `stage_base` and enqueues `repack_weight` directly
        // on `dma.transfer` before sealing with `issue_decode_demand`.
        let mut issue_batch =
            |tx: &mut IssuedDemandBatch,
             mut unique: Vec<(usize, usize)>,
             raw_map: &mut HashMap<usize, super::landing::RawFileEntry>,
             replenish_target: Option<usize>,
             resolved: &mut Vec<(usize, usize)>,
             tail_pool: &mut TailSlotPool,
             abort_slots: &mut dyn FnMut(&[(usize, usize)]),
             mut defer_overflow: Option<&mut Vec<(usize, usize)>>,
             claim_ns_out: &mut u64,
             copy_ns_out: &mut u64|
             -> Result<(), String> {
                if unique.is_empty() {
                    return Ok(());
                }
                // Prioritize highest row-reference count in case free slots are scarce.
                unique.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                let hit_counts: Vec<(usize, usize)> = unique
                    .into_iter()
                    .filter(|&(tr, _)| !resolved.iter().any(|&(r, _)| r == tr))
                    .collect();
                let unresolved: Vec<usize> = hit_counts.iter().map(|&(tr, _)| tr).collect();
                let (joined_batch, to_claim) =
                    self.join_by_tier_records(group, stack, &unresolved);
                for (tier_record, joined) in joined_batch {
                    resolved.push((tier_record, joined.dest.slot));
                    tx.record_joined(joined.lease, joined.sync);
                    joined_experts += 1;
                }
                if to_claim.is_empty() {
                    return Ok(());
                }
                let want = replenish_target.map(|t| {
                    t.max(layer_selected)
                        .max(fresh_claimed + overflow_experts as usize + to_claim.len())
                });
                if want.is_some() {
                    replenish_called = true;
                }
                let claim_t0 = std::time::Instant::now();
                let allow_nonblocking = to_claim.len() <= tail_pool.remaining();
                let claims = claim_slots(group, &to_claim, want, allow_nonblocking);
                *claim_ns_out = claim_ns_out.saturating_add(claim_t0.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                let mut backing = DeferredTensors::with_capacity(self, to_claim.len() * region_bytes.len() * 2);
                let mut run_bytes: Vec<u64> =
                    Vec::with_capacity(to_claim.len() * region_bytes.len());
                // `(tier_record, slot, staged)` for Directory-managed resident slots.
                let mut fresh_landed: Vec<(usize, usize, Option<(usize, usize)>)> =
                    Vec::with_capacity(to_claim.len());
                // `(tier_record, tail_slot)` for flight-owned tail VRAM scratch slots
                // (`stage_base + next_tail_slot`) used when Directory has zero free
                // slots (tight-VRAM GPUs where `V = 0..8`), eliminating slow SM
                // zero-copy PCIe overflow without touching Directory residency.
                let mut fresh_tail_landed: Vec<(usize, usize)> = Vec::new();
                // `(slot, raw_entry, resident_leased)` for direct GPU repack on
                // `dma.transfer`. Only `resident_leased == true` (Directory-owned
                // `Allocated` slots backed by `ConsumerLease` / `ConsumerPin`)
                // are eligible for async D2H HostTier warming; flight-only
                // overflow tail scratch slots skip D2H warming by construction
                // so subsequent demands can reuse tail scratch immediately.
                let mut raw_landed = DeferredRawLanded::new(self);
                let mut aborted: Vec<(usize, usize)> = Vec::new();
                let repack_group = dma
                    .gpu_repack
                    .as_ref()
                    .and_then(|plan| plan.groups.get(group).and_then(Option::as_ref));
                let stage_base_slot = dma.stage_bases.get(group).copied().unwrap_or(0) as usize;
                let mut claim_iter = to_claim.into_iter().zip(claims);
                while let Some((tier_record_u32, claim)) = claim_iter.next() {
                    let tier_record = tier_record_u32 as usize;
                    match claim {
                        super::directory::DemandSlotClaim::AlreadyHeld { slot, .. } => {
                            resolved.push((tier_record, slot));
                        }
                        super::directory::DemandSlotClaim::Allocated { staged, slot } => {
                            if let (Some(repack_regions), Some(raw)) =
                                (repack_group, raw_map.remove(&tier_record))
                            {
                                if raw.regions.len() == repack_regions.len()
                                    && (0..repack_regions.len()).all(|r| {
                                        dma.bank_stores.adopted_view(group, r, slot).is_some()
                                            && (repack_regions[r].kernel.is_none()
                                                || dma.bank_stores.adopted_view(group, r, stage_base_slot).is_some())
                                    })
                                {
                                    raw_landed.items.push((slot, raw, true));
                                    fresh_landed.push((tier_record, slot, staged));
                                    fresh_claimed += 1;
                                    continue;
                                }
                                // Fallback: wait for HostTier conversion if views unavailable.
                                let mut raw = raw;
                                let ready = raw.wait_host_ready(&dma.events);
                                let mut garbage = DecodeDropGarbage::default();
                                garbage.push_raw(raw);
                                self.defer_drop(garbage);
                                if !ready {
                                    collect_claimed_rollback_slots(
                                        group,
                                        &mut aborted,
                                        &fresh_landed,
                                        Some(slot),
                                        claim_iter.map(|(_, c)| c),
                                    );
                                    if !aborted.is_empty() {
                                        abort_slots(&aborted);
                                    }
                                    return Err("host landing failed before decode H2D copy".into());
                                }
                            }
                            let mut complete = true;
                            let before_backing = backing.vec.len();
                            let before_runs = run_bytes.len();
                            for (region, &bytes) in region_bytes.iter().enumerate() {
                                if bytes == 0 {
                                    continue;
                                }
                                let (Some(src), Some(dst)) = (
                                    dma.host_stores.adopted_view(group, region, tier_record),
                                    dma.bank_stores.adopted_view(group, region, slot),
                                ) else {
                                    complete = false;
                                    break;
                                };
                                backing.vec.push(src);
                                backing.vec.push(dst);
                                run_bytes.push(bytes);
                            }
                            if complete {
                                fresh_landed.push((tier_record, slot, staged));
                                fresh_claimed += 1;
                            } else {
                                backing.truncate_deferred(before_backing);
                                run_bytes.truncate(before_runs);
                                aborted.push((group, slot));
                                overflow_experts += 1;
                            }
                        }
                        super::directory::DemandSlotClaim::Overflow { .. } => {
                            if let Some(tail_rel) = tail_pool.peek() {
                                let tail_slot = stage_base + tail_rel;
                                if let (Some(repack_regions), Some(raw)) =
                                    (repack_group, raw_map.remove(&tier_record))
                                {
                                    if raw.regions.len() == repack_regions.len()
                                        && (0..repack_regions.len()).all(|r| {
                                            dma.bank_stores.adopted_view(group, r, tail_slot).is_some()
                                                && (repack_regions[r].kernel.is_none()
                                                    || !repack_regions[r].stage_views.is_empty())
                                        })
                                    {
                                        tail_pool.commit_peek();
                                        raw_landed.items.push((tail_slot, raw, false));
                                        fresh_tail_landed.push((tier_record, tail_slot));
                                        fresh_claimed += 1;
                                        continue;
                                    }
                                    let mut raw = raw;
                                    let ready = raw.wait_host_ready(&dma.events);
                                    let mut garbage = DecodeDropGarbage::default();
                                    garbage.push_raw(raw);
                                    self.defer_drop(garbage);
                                    if !ready {
                                        collect_claimed_rollback_slots(
                                            group,
                                            &mut aborted,
                                            &fresh_landed,
                                            None,
                                            claim_iter.map(|(_, c)| c),
                                        );
                                        if !aborted.is_empty() {
                                            abort_slots(&aborted);
                                        }
                                        return Err("host landing failed before tail decode H2D copy".into());
                                    }
                                }
                                let mut complete = true;
                                let before_backing = backing.vec.len();
                                let before_runs = run_bytes.len();
                                for (region, &bytes) in region_bytes.iter().enumerate() {
                                    if bytes == 0 {
                                        continue;
                                    }
                                    let (Some(src), Some(dst)) = (
                                        dma.host_stores.adopted_view(group, region, tier_record),
                                        dma.bank_stores.adopted_view(group, region, tail_slot),
                                    ) else {
                                        complete = false;
                                        break;
                                    };
                                    backing.vec.push(src);
                                    backing.vec.push(dst);
                                    run_bytes.push(bytes);
                                }
                                if complete {
                                    tail_pool.commit_peek();
                                    fresh_tail_landed.push((tier_record, tail_slot));
                                    fresh_claimed += 1;
                                } else {
                                    backing.truncate_deferred(before_backing);
                                    run_bytes.truncate(before_runs);
                                    overflow_experts += 1;
                                }
                            } else if let Some(deferred) = defer_overflow.as_deref_mut() {
                                // Bounded multi-wave `DecodeBack`: defer excess misses to
                                // Wave 2 (`file_sources` after `host_done` frees Wave 1
                                // VRAM slots), preserving any `raw_map` entry for Wave 2.
                                let count_for_tr = hit_counts
                                    .iter()
                                    .find_map(|&(tr, c)| (tr == tier_record).then_some(c))
                                    .unwrap_or(1);
                                deferred.push((tier_record, count_for_tr));
                            } else {
                                if let Some(mut raw) = raw_map.remove(&tier_record) {
                                    // True VRAM overflow (all tail slots exhausted): ensure
                                    // HostTier record is whole before SM zero-copy reads it.
                                    let ready = raw.wait_host_ready(&dma.events);
                                    let mut garbage = DecodeDropGarbage::default();
                                    garbage.push_raw(raw);
                                    self.defer_drop(garbage);
                                    if !ready {
                                        collect_claimed_rollback_slots(
                                            group,
                                            &mut aborted,
                                            &fresh_landed,
                                            None,
                                            claim_iter.map(|(_, c)| c),
                                        );
                                        if !aborted.is_empty() {
                                            abort_slots(&aborted);
                                        }
                                        return Err("host landing failed before SM zero-copy consumption".into());
                                    }
                                }
                                overflow_experts += 1;
                            }
                        }
                    }
                }
                if !aborted.is_empty() {
                    abort_slots(&aborted);
                }
                if fresh_landed.is_empty() && fresh_tail_landed.is_empty() {
                    return Ok(());
                }
                let raw_bytes_total: u64 = raw_landed
                    .items
                    .iter()
                    .flat_map(|(_, raw, _)| raw.regions.iter().map(|r| r.bytes))
                    .sum();
                let batch_bytes: u64 = run_bytes.iter().copied().sum::<u64>() + raw_bytes_total;
                let (batch_ids, batch_slots, batch_leases) =
                    self.begin_demand_transfers(group, stack, &fresh_landed);
                // Collect raw staging tensors into `backing` and hold
                // `RawH2dHold` guards locally until `issue_decode_demand_with`
                // produces its H2D completion fence `sync` (attaching them to
                // `tx.pending_raw_h2d` on `Ok` so `StagingPool` recycles as
                // soon as raw H2D finishes, or to `tx.raw_holds` on `Err` for
                // abort/quarantine).
                let mut batch_raw_holds: Vec<Arc<super::landing::RawH2dHold>> =
                    Vec::with_capacity(raw_landed.items.len());
                for (slot, raw, _) in &raw_landed.items {
                    for (r, reg) in raw.regions.iter().enumerate() {
                        backing.vec.push(reg.tensor.clone());
                        if let Some(dst) = dma.bank_stores.adopted_view(group, r, *slot) {
                            backing.vec.push(dst);
                        }
                    }
                    if let Some(hold) = &raw.hold {
                        batch_raw_holds.push(Arc::clone(hold));
                    }
                }
                let batch_idx = tx.claim_own_batch(batch_slots, batch_ids, batch_leases, backing.take());
                tx.begin_issue(batch_idx);
        let copy_t0 = std::time::Instant::now();
        let result = {
            let tensors = tx.own_backing(batch_idx);
            let items: Vec<TransferItem<'_>> = run_bytes
                .iter()
                .enumerate()
                .map(|(i, &bytes)| {
                    TransferItem::Run(TransferRun {
                        source: &tensors[i * 2],
                        source_offset: 0,
                        destination: &tensors[i * 2 + 1],
                        destination_offset: 0,
                        bytes,
                    })
                })
                .collect();
            dma.copies().issue_decode_demand_with(batch_bytes, |issued_prefix| {
                // Issue batched raw GGUF H2D + batched GPU `repack_weight`
                // INSIDE the claimed `LINK_H2D` reservation so copy fabric
                // admission precedes the first raw enqueue and any failure
                // after a queued prefix quarantines the batch (never
                // `refused_before_issue`).
                if let (false, Some(repack_regions)) = (raw_landed.items.is_empty(), repack_group) {
                    let chunk_cap = repack_regions
                        .iter()
                        .map(|r| r.stage_views.len())
                        .min()
                        .unwrap_or(1)
                        .min(raw_stage_cap.max(1))
                        .max(1);
                    let mut direct_dsts: Vec<Tensor> = Vec::new();
                    let mut dst_3ds: Vec<Tensor> = Vec::new();
                    for chunk in raw_landed.items.chunks(chunk_cap) {
                        direct_dsts.clear();
                        let mut direct_indices: Vec<(usize, usize, usize)> = Vec::new();
                        let mut raw_runs: Vec<TransferItem<'_>> =
                            Vec::with_capacity(chunk.len() * repack_regions.len());
                        for (ci, (slot, raw, _)) in chunk.iter().enumerate() {
                            for (r, (reg_src, spec)) in
                                raw.regions.iter().zip(repack_regions.iter()).enumerate()
                            {
                                if reg_src.bytes == 0 {
                                    continue;
                                }
                                if spec.kernel.is_some() {
                                    raw_runs.push(TransferItem::Run(TransferRun {
                                        source: &reg_src.tensor,
                                        source_offset: reg_src.lead,
                                        destination: &spec.stage_views[ci],
                                        destination_offset: 0,
                                        bytes: reg_src.bytes,
                                    }));
                                } else {
                                    let Some(dst_view) = dma.bank_stores.adopted_view(group, r, *slot) else {
                                        let err = seismic::ExecutionError::SubmissionFailed(format!(
                                            "missing dst bank view for group={group} region={r} slot={slot}"
                                        ));
                                        return Err(if *issued_prefix {
                                            seismic::TransferError::Execution(err)
                                        } else {
                                            seismic::TransferError::RefusedBeforeIssue(err)
                                        });
                                    };
                                    let idx = direct_dsts.len();
                                    direct_dsts.push(dst_view);
                                    direct_indices.push((ci, r, idx));
                                }
                            }
                        }
                        for &(ci, r, dst_idx) in &direct_indices {
                            let reg_src = &chunk[ci].1.regions[r];
                            raw_runs.push(TransferItem::Run(TransferRun {
                                source: &reg_src.tensor,
                                source_offset: reg_src.lead,
                                destination: &direct_dsts[dst_idx],
                                destination_offset: 0,
                                bytes: reg_src.bytes,
                            }));
                        }
                        let raw_sync = if !raw_runs.is_empty() {
                            match dma.transfer.copy_synced(&raw_runs) {
                                Ok((_, sync)) => {
                                    *issued_prefix = true;
                                    Some(sync)
                                }
                                Err(err) => {
                                    if !err.refused_before_issue() {
                                        *issued_prefix = true;
                                    }
                                    return Err(err);
                                }
                            }
                        } else {
                            None
                        };
                        let wait_refs: Vec<&TransferSync> = raw_sync.iter().collect();
                        for (r, spec) in repack_regions.iter().enumerate() {
                            let Some(kernel) = &spec.kernel else {
                                continue;
                            };
                            dst_3ds.clear();
                            let mut active_cis: Vec<usize> = Vec::with_capacity(chunk.len());
                            for (ci, (slot, raw, _)) in chunk.iter().enumerate() {
                                if raw.regions[r].bytes == 0 {
                                    continue;
                                }
                                match spec.dst_logical.slice_leading(*slot as u64, *slot as u64 + 1) {
                                    Ok(v) => {
                                        dst_3ds.push(v);
                                        active_cis.push(ci);
                                    }
                                    Err(err) => {
                                        let exec_err = seismic::ExecutionError::SubmissionFailed(format!(
                                            "dst slice_leading for gpu repack failed: {err}"
                                        ));
                                        return Err(if *issued_prefix {
                                            seismic::TransferError::Execution(exec_err)
                                        } else {
                                            seismic::TransferError::RefusedBeforeIssue(exec_err)
                                        });
                                    }
                                }
                            }
                            if dst_3ds.is_empty() {
                                continue;
                            }
                            let batch_args =
                                active_cis.iter().zip(dst_3ds.iter_mut()).map(|(&ci, dst_3d)| {
                                    (
                                        perchcore_kernels::repack_weight::Args {
                                            source: &spec.stage_raw_views[ci],
                                        },
                                        perchcore_kernels::repack_weight::OutputArgs { value: dst_3d },
                                    )
                                });
                            match kernel.enqueue_many_into_transfer(
                                &dma.transfer,
                                &wait_refs,
                                batch_args,
                            ) {
                                Ok(_) => {
                                    *issued_prefix = true;
                                }
                                Err(err) => {
                                    if !err.refused_before_issue() {
                                        *issued_prefix = true;
                                    }
                                    return Err(if *issued_prefix && err.refused_before_issue() {
                                        seismic::TransferError::Execution(
                                            seismic::ExecutionError::SubmissionFailed(err.to_string()),
                                        )
                                    } else {
                                        err
                                    });
                                }
                            }
                        }
                    }
                }
                dma.transfer.copy_synced(&items)
            })
        };
        *copy_ns_out = copy_ns_out.saturating_add(copy_t0.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        match result {
            Ok((value, sync, guard)) => {
                tx.record_io_flight(guard);
                tx.mark_submitted(batch_idx, value, Some(sync.clone()));
                // Full-duplex async D2H HostTier warming on dedicated CUDA D2H
                // stream: ordered strictly after GPU `repack_weight` via
                // `copy_after(&[&sync])`, zero wait on `file_gate` / `DecodeBack`,
                // zero serialization with next layer's H2D on `dma.transfer`.
                let mut batch_unissued_d2h: Vec<super::landing::D2hWarmTicket> = Vec::new();
                if let (false, Some(repack)) = (raw_landed.items.is_empty(), &dma.gpu_repack) {
                    let mut d2h_pairs = DeferredTensors::with_capacity(
                        self,
                        raw_landed.items.len() * region_bytes.len() * 2,
                    );
                    let mut d2h_bytes: Vec<u64> =
                        Vec::with_capacity(raw_landed.items.len() * region_bytes.len());
                    let mut d2h_tickets: Vec<super::landing::D2hWarmTicket> =
                        Vec::with_capacity(raw_landed.items.len());
                    for (slot, raw, resident_leased) in &raw_landed.items {
                        if !is_d2h_warm_eligible(*resident_leased) {
                            continue;
                        }
                        let Some(hold) = &raw.hold else {
                            continue;
                        };
                        let Some(ticket) = hold.take_d2h_ticket() else {
                            continue;
                        };
                        let start_len = d2h_pairs.vec.len();
                        let start_bytes = d2h_bytes.len();
                        let mut ok_views = true;
                        for (r, &bytes) in region_bytes.iter().enumerate() {
                            if bytes == 0 {
                                continue;
                            }
                            match (
                                dma.bank_stores.adopted_view(group, r, *slot),
                                dma.host_stores.adopted_view(group, r, raw.tier_record),
                            ) {
                                (Some(src), Some(dst)) => {
                                    d2h_pairs.vec.push(src);
                                    d2h_pairs.vec.push(dst);
                                    d2h_bytes.push(bytes);
                                }
                                _ => {
                                    ok_views = false;
                                    break;
                                }
                            }
                        }
                        if ok_views {
                            d2h_tickets.push(ticket);
                        } else {
                            d2h_pairs.truncate_deferred(start_len);
                            d2h_bytes.truncate(start_bytes);
                            // Defer dropping `ticket` until `sync` proves raw
                            // H2D finished reading `StagingPool`.
                            batch_unissued_d2h.push(ticket);
                        }
                    }
                    if !d2h_bytes.is_empty() {
                        let d2h_items: Vec<TransferItem<'_>> = d2h_bytes
                            .iter()
                            .enumerate()
                            .map(|(i, &bytes)| {
                                TransferItem::Run(TransferRun {
                                    source: &d2h_pairs.vec[i * 2],
                                    source_offset: 0,
                                    destination: &d2h_pairs.vec[i * 2 + 1],
                                    destination_offset: 0,
                                    bytes,
                                })
                            })
                            .collect();
                        match repack.d2h_transfer.copy_after(&d2h_items, &[&sync]) {
                            Ok((_, d2h_sync)) => {
                                let d2h_backing = d2h_pairs.take();
                                tx.pending_d2h.push(PendingD2hWarm {
                                    batch_idx,
                                    sync: D2hSync::Transfer(d2h_sync),
                                    _backing: d2h_backing,
                                    tickets: d2h_tickets,
                                });
                            }
                            Err(err) => {
                                if err.refused_before_issue() {
                                    // Strictly pre-issue: zero D2H copies were queued,
                                    // but raw H2D (`sync`) may still be reading
                                    // `StagingPool`, so defer ticket release to `sync`.
                                    batch_unissued_d2h.extend(d2h_tickets);
                                } else {
                                    // Possibly issued on the D2H stream: retain both
                                    // endpoint backing tensors, destination tickets,
                                    // AND source slot leases in quarantine until
                                    // teardown so neither source nor HostTier slots
                                    // are reused while an uncertain D2H may still run.
                                    let d2h_backing = d2h_pairs.take();
                                    tx.mark_d2h_uncertain(batch_idx);
                                    self.quarantine_d2h_uncertain(d2h_backing, d2h_tickets);
                                }
                            }
                        }
                    }
                }
                tx.record_raw_h2d(
                    D2hSync::Transfer(sync),
                    batch_raw_holds,
                    batch_unissued_d2h,
                );
                        for &(tier_record, slot, _) in &fresh_landed {
                            resolved.push((tier_record, slot));
                        }
                        for &(tier_record, tail_slot) in &fresh_tail_landed {
                            resolved.push((tier_record, tail_slot));
                        }
                        bytes_landed += batch_bytes;
                        Ok(())
                    }
                    Err(error) => {
                        tx.raw_holds.extend(batch_raw_holds);
                        if error.refused_before_issue() {
                            tx.mark_refused_before_issue(batch_idx);
                        }
                        let msg = format!("M7 decode DMA copy failed: {error}");
                        tx.abort(
                            &msg,
                            |value| {
                                dma.transfer
                                    .wait(value, std::time::Duration::from_secs(5))
                                    .map_err(|e| e.to_string())
                            },
                            &mut |slots| abort_slots(slots),
                        );
                        Err(msg)
                    }
                }
            };

        // Phase A: fire PCIe DMA immediately for already-in-RAM misses before
        // waiting on any NVMe file answer. When `split_hits == true` and a
        // burst exceeds available VRAM slots, defer excess misses to Wave 2
        // (`file_sources` after `host_done` frees Wave 1 VRAM slots) instead
        // of falling back to slow SM zero-copy over PCIe.
        let total_unique_a = unique_a.len();
        let mut wave1_deferred: Vec<(usize, usize)> = Vec::new();
        let mut empty_raw: HashMap<usize, super::landing::RawFileEntry> = HashMap::new();
        issue_batch(
            &mut tx,
            unique_a,
            &mut empty_raw,
            (!file_pending).then_some(total_unique_a),
            &mut resolved,
            &mut tail_pool,
            &mut abort_slots,
            split_hits.then_some(&mut wave1_deferred),
            &mut a_claim_ns,
            &mut a_copy_ns,
        )?;
        let wave1_batch_end = tx.batches.len();
        let wave1_io_end = tx.io_flights.len();
        let wave1_tail_range = raw_stage_cap.min(stage_slots)..tail_pool.tail.start;
        let mut wave2_deferred_choices: Vec<(usize, usize, i32)> = Vec::new();
        for (idx, &word) in dma_sources.iter().enumerate() {
            if word <= -2 {
                let tier_record = (-2i64 - i64::from(word)) as usize;
                if let Some(&(_, slot)) = resolved.iter().find(|&&(tr, _)| tr == tier_record) {
                    back.store(idx, slot as i32);
                } else if split_hits && wave1_deferred.iter().any(|&(tr, _)| tr == tier_record) {
                    // Mask out of Wave 1 (`DecodeBack_Host`) so Wave 1 runs
                    // 100% from VRAM with zero SM zero-copy over PCIe.
                    back.store(idx, -1);
                    wave2_deferred_choices.push((idx, tier_record, word));
                }
            }
        }
        // Two-Stage Chunked `DecodeBack` (`split_hits == true`): publish Phase A
        // `back_sources_dev` and open `land_gate` IMMEDIATELY BEFORE waiting on
        // Wave 1 `host_done` or Phase B NVMe `FILE_ANSWER`, so `DecodeBack_Host`
        // runs on SMs 100% overlapped with Phase B NVMe + PCIe H2D.
        if split_hits {
            upload_back_sources_dev(&mut tx)?;
            on_phase_a_ready(tx.latest_dma_sync.is_some(), &tx.joined_syncs)?;
        }

        let mut wave1_reclaimed = false;
        let mut wave2_resolved: Vec<(usize, usize)> = Vec::new();
        let mut wave2_populated = false;
        let has_wave2_a = split_hits && !wave1_deferred.is_empty();
        if split_hits && (has_wave2_a || file_pending) {
            for idx in 0..count {
                file_src.store(idx, -1);
                file_src.store(site_base + idx, -1);
            }
            wave2_populated = true;
        }
        let reclaim_wave1 = |tx: &mut IssuedDemandBatch,
                             tail_pool: &mut TailSlotPool,
                             wave1_reclaimed: &mut bool,
                             abort_slots: &mut dyn FnMut(&[(usize, usize)]),
                             wait_host_done: &mut dyn FnMut() -> Result<(), String>|
         -> Result<(), String> {
            wait_host_done()?;
            let wave1_slots = tx.retire_wave1_batches(wave1_batch_end, wave1_io_end);
            if !wave1_slots.is_empty() {
                let pairs: Vec<(usize, usize)> =
                    wave1_slots.iter().map(|s| (s.group, s.slot)).collect();
                abort_slots(&pairs);
            }
            tail_pool.reclaim_wave1(wave1_tail_range.clone());
            *wave1_reclaimed = true;
            Ok(())
        };
        if has_wave2_a {
            reclaim_wave1(
                &mut tx,
                &mut tail_pool,
                &mut wave1_reclaimed,
                &mut abort_slots,
                &mut wait_host_done,
            )?;
            let mut empty_raw2: HashMap<usize, super::landing::RawFileEntry> = HashMap::new();
            issue_batch(
                &mut tx,
                wave1_deferred,
                &mut empty_raw2,
                (!file_pending).then_some(total_unique_a),
                &mut wave2_resolved,
                &mut tail_pool,
                &mut abort_slots,
                None,
                &mut a_claim_ns,
                &mut a_copy_ns,
            )?;
            for &(choice, tier_record, orig_word) in &wave2_deferred_choices {
                if let Some(&(_, slot)) = wave2_resolved.iter().find(|&&(tr, _)| tr == tier_record) {
                    file_src.store(choice, slot as i32);
                } else {
                    file_src.store(choice, orig_word);
                }
            }
        }

        // Phase B: overlap host-side `FILE_ANSWER` wait with Phase A PCIe DMA
        // (and with GPU `DecodeBack_Host` when `split_hits == true`) and stream
        // newly-landed NVMe misses incrementally over PCIe as each expert
        // finishes NVMe read + host conversion (or directly via raw GGUF H2D +
        // GPU `repack_weight` on `Placer::Tier`).
        if file_pending {
            let phase_b_target = if split_hits { file_src } else { back };
            let file = file.expect("file_pending implies layer has a file table");
            let mut handled_choices = vec![false; count];
            let mut seen_b_tiers: Vec<usize> = Vec::new();
            {
                let mut apply_entries = |tx: &mut IssuedDemandBatch,
                                         entries: Vec<(usize, i32, Option<super::landing::RawFileEntry>)>,
                                         replenish: bool,
                                         handled_choices: &mut [bool],
                                         resolved: &mut Vec<(usize, usize)>,
                                         wave2_resolved: &mut Vec<(usize, usize)>,
                                         wave1_reclaimed: &mut bool,
                                         tail_pool: &mut TailSlotPool,
                                         abort_slots: &mut dyn FnMut(&[(usize, usize)]),
                                         wait_host_done: &mut dyn FnMut() -> Result<(), String>,
                                         b_issue_ns: &mut u64|
                 -> Result<(), String> {
                    let issue_t0 = std::time::Instant::now();
                    let mut batch_choices: Vec<(usize, usize)> = Vec::new(); // (choice, tier_record)
                    let mut unique_batch: Vec<(usize, usize)> = Vec::new(); // (tier_record, hit_count)
                    let mut raw_map = DeferredRawMap::new(self);
                    let mut new_hits: Vec<usize> = Vec::new();
                    for (choice, source, raw_entry) in entries {
                        if choice >= count || handled_choices[choice] {
                            if let Some(raw) = raw_entry {
                                let mut garbage = DecodeDropGarbage::default();
                                garbage.push_raw(raw);
                                self.defer_drop(garbage);
                            }
                            continue;
                        }
                        handled_choices[choice] = true;
                        if source == -1 {
                            if let Some(raw) = raw_entry {
                                let mut garbage = DecodeDropGarbage::default();
                                garbage.push_raw(raw);
                                self.defer_drop(garbage);
                            }
                            phase_b_target.store(choice, -1);
                            phase_b_target.store(site_base + choice, -1);
                        } else if source >= 0 {
                            if let Some(raw) = raw_entry {
                                let mut garbage = DecodeDropGarbage::default();
                                garbage.push_raw(raw);
                                self.defer_drop(garbage);
                            }
                            let slot = source as usize;
                            if !pinned_hits.contains(&slot) {
                                pinned_hits.push(slot);
                                new_hits.push(slot);
                            }
                            phase_b_target.store(choice, source);
                            if front.load(site_base + choice) == -2 {
                                phase_b_target.store(site_base + choice, -1);
                            }
                        } else {
                            let tier_record = (-2i64 - i64::from(source)) as usize;
                            if let Some(raw) = raw_entry {
                                if raw_map.map.contains_key(&tier_record) {
                                    let mut garbage = DecodeDropGarbage::default();
                                    garbage.push_raw(raw);
                                    self.defer_drop(garbage);
                                } else {
                                    raw_map.map.insert(tier_record, raw);
                                }
                            }
                            if front.load(site_base + choice) == -2 {
                                // `routed_site_request` already ran in `DecodeFront`
                                // and skipped `-2`; route this newly-landed expert to
                                // GPU DMA in Phase B instead.
                                phase_b_target.store(site_base + choice, -1);
                            }
                            // Store fallback `-2 - tier_record` first so overflow still
                            // resolves via SM zero-copy in `DecodeBack`.
                            phase_b_target.store(choice, source);
                            batch_choices.push((choice, tier_record));
                            if !seen_b_tiers.contains(&tier_record) {
                                seen_b_tiers.push(tier_record);
                            }
                            if let Some(entry) =
                                unique_batch.iter_mut().find(|(tr, _)| *tr == tier_record)
                            {
                                entry.1 += 1;
                            } else {
                                unique_batch.push((tier_record, 1));
                            }
                        }
                    }
                    for lease in self.pin_hit_records(group, &new_hits) {
                        tx.record_hit_lease(lease);
                    }
                    if !unique_batch.is_empty() {
                        let replenish_target =
                            replenish.then_some(total_unique_a + seen_b_tiers.len());
                        let mut dummy_claim = 0u64;
                        let mut dummy_copy = 0u64;
                        // When `split_hits == true`, Phase B feeds `DecodeBack_File`
                        // (`wave2_resolved`), never aliasing Wave 1's `resolved` slots
                        // (which `retire_wave1_batches` / `reclaim_wave1` can release
                        // before `DecodeBack_File` runs).
                        let active_resolved = if split_hits {
                            &mut *wave2_resolved
                        } else {
                            &mut *resolved
                        };
                        let mut phase_b_deferred: Vec<(usize, usize)> = Vec::new();
                        let can_reclaim_wave1 = split_hits
                            && !*wave1_reclaimed
                            && (wave1_batch_end > 0 || !wave1_tail_range.is_empty());
                        issue_batch(
                            tx,
                            unique_batch,
                            &mut raw_map.map,
                            replenish_target,
                            active_resolved,
                            tail_pool,
                            abort_slots,
                            can_reclaim_wave1.then_some(&mut phase_b_deferred),
                            &mut dummy_claim,
                            &mut dummy_copy,
                        )?;
                        if !phase_b_deferred.is_empty() {
                            // Wave 1 is still holding VRAM slots; wait for `host_done`
                            // once, reclaim Wave 1's slots (leaving live Early Phase B
                            // tail slots intact), and DMA deferred Phase B experts
                            // into those freshly freed slots (zero overflow).
                            reclaim_wave1(tx, tail_pool, wave1_reclaimed, abort_slots, wait_host_done)?;
                            issue_batch(
                                tx,
                                phase_b_deferred,
                                &mut raw_map.map,
                                replenish_target,
                                wave2_resolved,
                                tail_pool,
                                abort_slots,
                                None,
                                &mut dummy_claim,
                                &mut dummy_copy,
                            )?;
                        }
                        let target_resolved: &[(usize, usize)] =
                            if split_hits { wave2_resolved.as_slice() } else { resolved.as_slice() };
                        for &(choice, tier_record) in &batch_choices {
                            if let Some(&(_, slot)) =
                                target_resolved.iter().find(|&&(tr, _)| tr == tier_record)
                            {
                                phase_b_target.store(choice, slot as i32);
                            }
                        }
                    }
                    *b_issue_ns = b_issue_ns.saturating_add(issue_t0.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                    Ok(())
                };

                let phase_b_started = std::time::Instant::now();
                let mut phase_b_warned = false;
                loop {
                    let seen = dma.file_ready_events.seen();
                    let finished = file.answered(sequence, 0) || is_serving_ended() || self.is_ended();
                    let ready = dma.drain_file_ready(layer, sequence);
                    let was_empty = ready.is_empty();
                    if !was_empty {
                        apply_entries(
                            &mut tx,
                            ready,
                            finished,
                            &mut handled_choices,
                            &mut resolved,
                            &mut wave2_resolved,
                            &mut wave1_reclaimed,
                            &mut tail_pool,
                            &mut |slots| abort_slots(slots),
                            &mut wait_host_done,
                            &mut b_issue_ns,
                        )?;
                    }
                    let retired_raw = tx.drain_completed_raw_and_d2h()?;
                    if finished {
                        break;
                    }
                    if !phase_b_warned && phase_b_started.elapsed() >= std::time::Duration::from_secs(5) {
                        phase_b_warned = true;
                        tracing::warn!(
                            layer,
                            sequence,
                            elapsed_s = phase_b_started.elapsed().as_secs_f64(),
                            "land_decode_misses Phase B stalled >5s waiting for FILE_ANSWER"
                        );
                    }
                    if was_empty && !retired_raw {
                        let remaining_unique = Self::count_outstanding_file_experts(
                            file,
                            sequence,
                            count,
                            &handled_choices,
                        );
                        let pending_file_bytes = (remaining_unique as u64).saturating_mul(expert_bytes);
                        let _file_wait_guard = self.io_plane().enter_demand_phase(
                            seismic_io::LINK_STORAGE_NVME,
                            sequence,
                            layer,
                            pending_file_bytes,
                            Some(super::copies::LINK_H2D),
                        );
                        on_file_wait_enter();
                        let wait_t0 = std::time::Instant::now();
                        let wait_bound = if tx.has_pending_staging_release() {
                            std::time::Duration::from_micros(100)
                        } else {
                            std::time::Duration::from_millis(5)
                        };
                        dma.file_ready_events.wait_at_most(seen, wait_bound);
                        b_wait_ns = b_wait_ns.saturating_add(wait_t0.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                    }
                }

                // Authoritative final pass once `FILE_ANSWER` lands (or serving ends):
                // - On `Answer::Answered`, pick up any absent choice not already
                //   dispatched incrementally (e.g. direct table answers).
                // - On `Answer::Failed` / serving ended, clear every absent choice's
                //   `SOURCE_RECORD` and `SOURCE_SITE` to `-1` in `back_sources`.
                let answered = matches!(
                    file.answer_of(sequence, 0),
                    Some(super::exchange::Answer::Answered)
                );
                let file_count = usize::try_from(
                    file.load(sequence, 0, perchcore_kernels::constants::FILE_COUNT),
                )
                .unwrap_or(0)
                .min(count);
                if answered {
                    let mut remaining: Vec<(usize, i32, Option<super::landing::RawFileEntry>)> = Vec::new();
                    for choice in 0..file_count {
                        if handled_choices[choice] {
                            continue;
                        }
                        let entry = perchcore_kernels::constants::FILE_ENTRY(choice as u64);
                        let expert =
                            file.load(sequence, 0, entry + perchcore_kernels::constants::FILE_CHOICE);
                        if expert < 0 {
                            continue;
                        }
                        let source =
                            file.load(sequence, 0, entry + perchcore_kernels::constants::FILE_RECORD);
                        remaining.push((choice, source, None));
                    }
                    if !remaining.is_empty() {
                        apply_entries(
                            &mut tx,
                            remaining,
                            true,
                            &mut handled_choices,
                            &mut resolved,
                            &mut wave2_resolved,
                            &mut wave1_reclaimed,
                            &mut tail_pool,
                            &mut |slots| abort_slots(slots),
                            &mut wait_host_done,
                            &mut b_issue_ns,
                        )?;
                    }
                } else {
                    for choice in 0..file_count {
                        let entry = perchcore_kernels::constants::FILE_ENTRY(choice as u64);
                        let expert =
                            file.load(sequence, 0, entry + perchcore_kernels::constants::FILE_CHOICE);
                        if expert < 0 {
                            continue;
                        }
                        phase_b_target.store(choice, -1);
                        phase_b_target.store(site_base + choice, -1);
                    }
                }
            }
            for tr in seen_b_tiers {
                if !unique_layer_tiers.contains(&tr) {
                    unique_layer_tiers.push(tr);
                }
            }
        }

        let total_resolved = resolved.len() + wave2_resolved.len();
        if !replenish_called && (overflow_experts > 0 || total_resolved > 0) {
            let layer_demand = (fresh_claimed + overflow_experts as usize).max(layer_selected);
            let _ = claim_slots(group, &[], Some(layer_demand), stage_slots > 0);
        }

        if split_hits {
            if file_pending || wave2_populated {
                upload_file_sources_dev(&mut tx)?;
            }
        } else {
            upload_unmasked_back_and_misses_dev(&mut tx)?;
        }

        let census = DecodeLayerCensus {
            rows,
            gpu_host_misses: unique_layer_tiers.len() as u64,
            cpu_sited,
            dma_landed: fresh_claimed as u64,
            dma_joined: joined_experts,
            dma_overflow: overflow_experts,
            expert_bytes,
        };

        let mut landing = tx.into_landing(census);
        landing.phases_ns = [a_claim_ns, a_copy_ns, b_wait_ns, b_issue_ns];

        if total_resolved == 0 {
            record_dma(overflow_experts == 0, 0, 0, overflow_experts);
            return Ok(landing);
        }

        record_dma(false, total_resolved as u64, bytes_landed, overflow_experts);

        Ok(landing)
    }

    // -----------------------------------------------------------------------
    // Producer-enqueued Prefill `HostTier -> Scratch` (+ seeded `Scratch -> Bank`) DMA
    // -----------------------------------------------------------------------

    /// Called by `Watcher` (`Scratch::fix_rounds`) on the host as soon as
    /// round 0 fixes `(TierList, SeedList)` for `(layer, sequence, window)`.
    /// Pure in-memory insert + condvar notify (zero CUDA, zero blocking).
    pub(crate) fn publish_prefill_plan(
        &self,
        layer: usize,
        sequence: u64,
        window: u64,
        plan: PrefillPlan,
    ) {
        let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
        prefill.plans.insert((layer, sequence, window), plan);
        self.prefill_ready.notify_all();
    }

    /// Called by `Watcher` (`scratch::fail`) when a step fails before round 0,
    /// waking any submission thread waiting in [`Self::take_prefill_plan`].
    pub(crate) fn fail_prefill_step(&self, sequence: u64, reason: String) {
        let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
        prefill.failed_steps.entry(sequence).or_insert(reason);
        self.prefill_ready.notify_all();
    }

    /// Called by `Shared::end_serving` on fatal watcher/device failure so no
    /// prefill waiter can ever hang.
    pub(crate) fn end_serving(&self, reason: String) {
        self.ended.store(true, Ordering::Release);
        let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
        if prefill.ended.is_none() {
            prefill.ended = Some(reason);
        }
        self.prefill_ready.notify_all();
        if let Some(dma) = &self.decode {
            dma.pool_freed.notify_all();
            dma.file_ready_events.notify();
        }
    }
}

impl ExpertTransport {

    /// Called by `Copies::issue` when any partial or final batch of
    /// `generation` is refused: poisons `generation`, fails `sequence` and any
    /// sibling sequences whose already-published syncs belonged to `generation`,
    /// purges those syncs, and wakes waiters.
    pub(crate) fn poison_prefill_generation(
        &self,
        generation: ScratchGenId,
        sequence: u64,
        reason: String,
    ) {
        let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
        prefill.poisoned_generations.entry(generation).or_insert_with(|| reason.clone());
        prefill.failed_steps.entry(sequence).or_insert_with(|| reason.clone());
        let mut purged_sequences = Vec::new();
        prefill.syncs.retain(|&(_, seq, _), ready| {
            if ready.generation == generation {
                purged_sequences.push(seq);
                false
            } else {
                true
            }
        });
        for seq in purged_sequences {
            prefill.failed_steps.entry(seq).or_insert_with(|| reason.clone());
        }
        self.prefill_ready.notify_all();
    }

    /// Called by `Copies::issue` (with `Some(sync)`) or `Scratch` (with `None`
    /// when a fill has 0 copies) once a prefill fill batch is submitted on
    /// `Copies`'s transfer stream. Atomically publishes the immutable
    /// `generation` token alongside its readiness dependency (`sync`), unless
    /// `generation` has already been poisoned by a refused partial batch (in
    /// which case `sequence` is failed and waiters are woken).
    pub(crate) fn publish_prefill_sync(
        &self,
        layer: usize,
        sequence: u64,
        window: u64,
        generation: ScratchGenId,
        syncs: Vec<TransferSync>,
    ) {
        let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
        if let Some(reason) = prefill.poisoned_generations.get(&generation).cloned() {
            prefill.failed_steps.entry(sequence).or_insert(reason);
            self.prefill_ready.notify_all();
            return;
        }
        prefill.syncs.insert((layer, sequence, window), PrefillReady { generation, syncs });
        self.prefill_ready.notify_all();
    }

    /// Wait on the host condvar (zero `cuEventSynchronize`!) for `Copies` to
    /// publish the atomic [`PrefillReady`] descriptor for
    /// `(layer, sequence, window)`. Rejects poisoned generations.
    pub(crate) fn take_prefill_sync(
        &self,
        layer: usize,
        sequence: u64,
        window: u64,
    ) -> Result<PrefillReady, String> {
        self.take_prefill_sync_while(
            layer,
            sequence,
            window,
            std::time::Duration::from_secs(3600),
            || Ok(()),
            |e| e,
        )
    }

    /// Like [`Self::take_prefill_sync`], but wakes every `poll_interval` while
    /// waiting (zero overhead on the fast path where `notify_all()` wakes
    /// immediately) and runs `on_tick()` outside the prefill mutex so callers
    /// can poll `Front(L)`'s GPU completion (`cuEventQuery` on CUDA/WDDM), kick
    /// deferred WDDM command-buffer submission when no other stream queries are
    /// active, and surface async GPU faults immediately instead of hanging until
    /// watchdog timeout.
    pub(crate) fn take_prefill_sync_while<E>(
        &self,
        layer: usize,
        sequence: u64,
        window: u64,
        poll_interval: std::time::Duration,
        mut on_tick: impl FnMut() -> Result<(), E>,
        map_err: impl Fn(String) -> E,
    ) -> Result<PrefillReady, E> {
        struct WaitingSyncGuard<'a> {
            prefill: &'a Mutex<PrefillRendezvous>,
            key: (usize, u64, u64),
            registered: bool,
        }
        impl Drop for WaitingSyncGuard<'_> {
            fn drop(&mut self) {
                if self.registered {
                    let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
                    if let Some(pos) = prefill.waiting_sync.iter().rposition(|&k| k == self.key) {
                        prefill.waiting_sync.swap_remove(pos);
                    }
                }
            }
        }
        let mut guard = WaitingSyncGuard {
            prefill: &self.prefill,
            key: (layer, sequence, window),
            registered: false,
        };
        let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
        loop {
            if let Some(ready) = prefill.syncs.remove(&(layer, sequence, window)) {
                if let Some(reason) = prefill.poisoned_generations.get(&ready.generation) {
                    return Err(map_err(reason.clone()));
                }
                if !ready.syncs.is_empty() {
                    self.prefill_dma_batches.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.prefill_dma_skipped.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(ready);
            }
            if let Some(reason) = prefill.failed_steps.get(&sequence) {
                return Err(map_err(reason.clone()));
            }
            if let Some(reason) = &prefill.ended {
                return Err(map_err(reason.clone()));
            }
            if !guard.registered {
                prefill.waiting_sync.push(guard.key);
                guard.registered = true;
            }
            let (locked, timeout) = self
                .prefill_ready
                .wait_timeout(prefill, poll_interval)
                .expect("transport prefill rendezvous");
            if timeout.timed_out() {
                drop(locked);
                on_tick()?;
                prefill = self.prefill.lock().expect("transport prefill rendezvous");
            } else {
                prefill = locked;
            }
        }
    }

    /// Non-blocking liveness probe for active `take_prefill_sync` waiters:
    /// returns `(progress_token, summary)` whenever a thread is blocked
    /// awaiting prefill DMA readiness so the exchange watchdog catches stalled
    /// prefill handshakes and prints every witness instead of hanging silently.
    pub(crate) fn prefill_wait_progress(&self) -> Option<(u64, String)> {
        let prefill = self.prefill.try_lock().ok()?;
        let &(layer, sequence, window) = prefill.waiting_sync.first()?;
        let completed = self.prefill_dma_batches.load(Ordering::Relaxed)
            + self.prefill_dma_skipped.load(Ordering::Relaxed);
        let token = completed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (layer as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ sequence.wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ window;
        let summary = format!(
            "prefill sync wait (layer={layer}, seq={sequence}, win={window}, waiters={}, completed={completed})",
            prefill.waiting_sync.len(),
        );
        Some((token, summary))
    }

    /// Non-blocking summary of prefill rendezvous waiters, ready syncs, and
    /// tracked GPU pass completions for `SIGUSR1` / watchdog diagnostics.
    pub(crate) fn describe_prefill(&self) -> String {
        let prefill = match self.prefill.try_lock() {
            Ok(p) => {
                let mut sync_keys: Vec<_> = p.syncs.keys().copied().collect();
                sync_keys.sort_unstable();
                format!(
                    "waiting_sync {:?}, ready_syncs {:?}, failed_steps {:?}, poisoned {:?}, ended {:?}",
                    p.waiting_sync,
                    sync_keys,
                    p.failed_steps.keys().copied().collect::<Vec<_>>(),
                    p.poisoned_generations.keys().map(|g| g.0).collect::<Vec<_>>(),
                    p.ended,
                )
            }
            Err(_) => "prefill lock held".into(),
        };
        let passes = match self.pass_tracker.try_lock() {
            Ok(t) => format!("pass_events {}, pass_completions {}", t.events.len(), t.completions.len()),
            Err(_) => "pass_tracker lock held".into(),
        };
        format!("{prefill}; {passes}")
    }

    /// Register one GPU reader on `key.generation` without closing reader
    /// admission (supports multiple `Pass`es reading the same generation).
    pub(crate) fn register_pass_reader(
        &self,
        key: PassKey,
        completion: seismic::NativeGraphCompletion,
    ) -> ReaderId {
        let mut tracker = self.pass_tracker.lock().expect("transport pass tracker");
        tracker.next_reader += 1;
        let reader = ReaderId(tracker.next_reader);
        tracker.events.push_back(PassReaderEvent::Registered { key, reader });
        tracker.completions.push_back((key, reader, completion));
        reader
    }

    /// Close reader admission for `key.generation` (e.g. zero readers on
    /// cancel-before-submit, or after the last reader of a multi-pass
    /// generation has been registered).
    pub(crate) fn close_pass_readers(&self, key: PassKey) {
        self.pass_tracker
            .lock()
            .expect("transport pass tracker")
            .events
            .push_back(PassReaderEvent::Closed { key });
    }

    /// Quarantine `key.generation` after an accepted GPU submission whose
    /// completion registration failed or whose wait faulted.
    pub(crate) fn quarantine_pass(&self, key: PassKey) {
        self.pass_tracker
            .lock()
            .expect("transport pass tracker")
            .events
            .push_back(PassReaderEvent::Quarantined { key });
    }

    /// Atomically register the sole GPU `Pass` reader for `key.generation` and
    /// close reader admission in FIFO order (BEFORE completion can retire).
    pub(crate) fn track_pass_completion(
        &self,
        key: PassKey,
        completion: seismic::NativeGraphCompletion,
    ) -> ReaderId {
        let mut tracker = self.pass_tracker.lock().expect("transport pass tracker");
        tracker.next_reader += 1;
        let reader = ReaderId(tracker.next_reader);
        tracker.events.push_back(PassReaderEvent::Registered { key, reader });
        tracker.events.push_back(PassReaderEvent::Closed { key });
        tracker.completions.push_back((key, reader, completion));
        reader
    }

    /// Non-blocking poll of tracked prefill `Pass` reader events and GPU
    /// completions. Drains queued FIFO lifecycle events and completed passes
    /// under a short mutex, then calls `completion.wait()` OUTSIDE all locks so
    /// CUDA event teardown never runs under a mutex or
    /// `NoBlockingAllocationGuard`. On `completion.wait()` failure, emits
    /// [`PassReaderEvent::Quarantined`] rather than retiring the generation.
    pub(crate) fn poll_completed_passes(&self) -> (Vec<PassReaderEvent>, Option<String>) {
        seismic::memory::assert_blocking_allocation_allowed("ExpertTransport::poll_completed_passes");
        let (mut events, done) = {
            let mut tracker = self.pass_tracker.lock().expect("transport pass tracker");
            let events: Vec<PassReaderEvent> = tracker.events.drain(..).collect();
            let mut ready = Vec::new();
            let mut remaining = VecDeque::with_capacity(tracker.completions.len());
            while let Some((key, reader, comp)) = tracker.completions.pop_front() {
                if comp.is_complete() {
                    ready.push((key, reader, comp));
                } else {
                    remaining.push_back((key, reader, comp));
                }
            }
            tracker.completions = remaining;
            (events, ready)
        };
        let mut first_error = None;
        for (key, reader, completion) in done {
            match completion.wait() {
                Ok(()) => events.push(PassReaderEvent::Retired { key, reader }),
                Err(error) => {
                    if first_error.is_none() {
                        first_error = Some(error.to_string());
                    }
                    events.push(PassReaderEvent::Quarantined { key });
                }
            }
        }
        (events, first_error)
    }

    /// Wait on the host condvar (zero `cuEventSynchronize`!) for `Watcher` to
    /// publish the [`PrefillPlan`] for `(layer, sequence, window)`.
    pub(crate) fn take_prefill_plan(
        &self,
        layer: usize,
        sequence: u64,
        window: u64,
    ) -> Result<PrefillPlan, String> {
        let mut prefill = self.prefill.lock().expect("transport prefill rendezvous");
        loop {
            if let Some(plan) = prefill.plans.remove(&(layer, sequence, window)) {
                return Ok(plan);
            }
            if let Some(reason) = prefill.failed_steps.get(&sequence) {
                return Err(reason.clone());
            }
            if let Some(reason) = &prefill.ended {
                return Err(reason.clone());
            }
            prefill = self
                .prefill_ready
                .wait(prefill)
                .expect("transport prefill rendezvous");
        }
    }

    /// Coalesce all host-tier `HostTier -> Scratch` H2D copies (plus stream-
    /// ordered `Scratch -> Bank` D2D copies for any host-tier expert seeded on
    /// a prompt group's last step) across `plans` into ONE `NativeQueue::Fill`
    /// hardware DMA batch (`device.submit_fill_copies`).
    ///
    /// Returns `Ok(None)` with **zero device calls** when every plan in `plans`
    /// has an empty `listed`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::experts) fn submit_prefill_dma(
        &self,
        device: &Device,
        bank_plan: &ExpertBankPlan,
        scratch: &RecordTensors<Tensor>,
        host_stores: Option<&Arc<Stores>>,
        bank_stores: &Arc<Stores>,
        layer: usize,
        plans: &[PrefillPlan],
    ) -> Result<Option<seismic::NativeGraphCompletion>, String> {
        let total_listed: usize = plans.iter().map(|p| p.listed.len()).sum();
        if total_listed == 0 {
            self.prefill_dma_skipped.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        let host_stores = host_stores
            .ok_or_else(|| format!("layer {layer} published {total_listed} prefill tier copies without a host tier"))?;
        let group = bank_plan.layers()[layer].group;
        let layer_window = bank_plan.layer_window(layer);
        let seeded_from = bank_plan.seeded_from(group);
        let regions = bank_plan.regions(group);
        let seeded_tiered = merge_set_seeded_tiered(plans);

        let mut owned_runs: Vec<(Tensor, Tensor, u64)> =
            Vec::with_capacity((total_listed + seeded_tiered.len()) * regions.len());

        // Phase 1: HostTier -> Scratch H2D copies across the merge set.
        for plan in plans {
            for &(from, to) in &plan.listed {
                let tier_record = usize::try_from(from)
                    .map_err(|_| format!("invalid prefill tier record {from} at layer {layer}"))?;
                let slot = u64::try_from(to)
                    .map_err(|_| format!("invalid prefill scratch slot {to} at layer {layer}"))?;
                if slot >= layer_window {
                    return Err(format!(
                        "prefill scratch slot {slot} exceeds layer {layer} window {layer_window}"
                    ));
                }
                for (region, &(kind, _)) in regions.iter().enumerate() {
                    let src = host_stores
                        .view(group, region, tier_record)
                        .ok_or_else(|| format!("host tier record {tier_record} of group {group} is not held"))?;
                    let dst_stack = scratch
                        .get(kind)
                        .ok_or_else(|| format!("layer {layer} scratch lacks tensor {kind:?}"))?;
                    let dst = dst_stack
                        .slice_leading(slot, slot + 1)
                        .map_err(|error| format!("prefill scratch slice failed: {error}"))?;
                    let bytes = dst.byte_len();
                    if src.byte_len() < bytes {
                        return Err(format!(
                            "host tier record {tier_record} ({} bytes) smaller than scratch slot ({bytes} bytes)",
                            src.byte_len()
                        ));
                    }
                    owned_runs.push((src, dst, bytes));
                }
            }
        }

        // Phase 2: Stream-ordered Scratch -> Bank D2D copies for any host-tier
        // expert filled by ANY chunk in this merge set and seeded on the
        // prompt group's last step.
        for &(slot_i32, seed_offset_i32) in &seeded_tiered {
            let slot = u64::try_from(slot_i32)
                .map_err(|_| format!("invalid prefill seeded scratch slot {slot_i32}"))?;
            let seed_offset = u64::try_from(seed_offset_i32)
                .map_err(|_| format!("invalid prefill seed offset {seed_offset_i32}"))?;
            let bank_record = seeded_from
                .checked_add(seed_offset)
                .and_then(|record| usize::try_from(record).ok())
                .ok_or("prefill seeded bank record overflow")?;
            for (region, &(kind, _)) in regions.iter().enumerate() {
                let src_stack = scratch
                    .get(kind)
                    .ok_or_else(|| format!("layer {layer} scratch lacks tensor {kind:?}"))?;
                let src = src_stack
                    .slice_leading(slot, slot + 1)
                    .map_err(|error| format!("prefill seed scratch slice failed: {error}"))?;
                let dst = bank_stores
                    .view(group, region, bank_record)
                    .ok_or_else(|| format!("seeded bank record {bank_record} of group {group} is not held"))?;
                let bytes = src.byte_len();
                if dst.byte_len() < bytes {
                    return Err(format!(
                        "seeded bank record {bank_record} ({} bytes) smaller than scratch slot ({bytes} bytes)",
                        dst.byte_len()
                    ));
                }
                owned_runs.push((src, dst, bytes));
            }
        }

        if owned_runs.is_empty() {
            self.prefill_dma_skipped.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }

        let runs: Vec<TransferRun<'_>> = owned_runs
            .iter()
            .map(|(source, destination, bytes)| TransferRun {
                source,
                source_offset: 0,
                destination,
                destination_offset: 0,
                bytes: *bytes,
            })
            .collect();
        let completion = device
            .submit_fill_copies(&runs)
            .map_err(|error| format!("prefill host-tier DMA submit failed: {error}"))?;
        self.prefill_dma_batches.fetch_add(1, Ordering::Relaxed);
        Ok(Some(completion))
    }
}

/// Only Directory-owned resident `Allocated` slots backed by `ConsumerLease` /
/// `ConsumerPin` are eligible for async D2H HostTier warming; flight-only
/// overflow tail scratch slots skip D2H warming by construction so subsequent
/// demands can reuse tail scratch without racing pending D2H copies.
#[inline]
const fn is_d2h_warm_eligible(resident_leased: bool) -> bool {
    resident_leased
}

/// Collect all Directory-claimed `Allocated` slots that must be rolled back
/// when a mid-loop host landing failure aborts `land_decode_misses`:
/// - `current_slot` (if the failing item itself was `Allocated`),
/// - all previously accepted `fresh_landed` slots, and
/// - every unvisited `DemandSlotClaim::Allocated` remaining in the claim
///   iterator suffix (excluding `AlreadyHeld` and `Overflow`).
fn collect_claimed_rollback_slots(
    group: usize,
    aborted: &mut Vec<(usize, usize)>,
    fresh_landed: &[(usize, usize, Option<(usize, usize)>)],
    current_slot: Option<usize>,
    remaining: impl Iterator<Item = super::directory::DemandSlotClaim>,
) {
    if let Some(slot) = current_slot {
        aborted.push((group, slot));
    }
    for &(_, s, _) in fresh_landed {
        aborted.push((group, s));
    }
    for claim in remaining {
        if let super::directory::DemandSlotClaim::Allocated { slot, .. } = claim {
            aborted.push((group, slot));
        }
    }
}
