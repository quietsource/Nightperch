//! The conveyor: a prompt group's cold experts
//! of a layer, read as each step's scratch request publishes them (every
//! step's request of a layer comes before any of its rounds there), each
//! once per group, and converted by the step's rounds from its records
//! (`routed_round`'s source), each as its read lands. The conveyor works only for a group:
//! decode never takes a record from it.
//!
//! One rule carries every expert: it is read into a conveyor record, which
//! the host addresses, and a round converts it from that record in place:
//! on unified memory from the device's own memory, on a discrete device
//! over the link (host-shared records), so no host-issued transfer stands
//! between a read and the round that waits for it. Reads never wait for a
//! device round: they run as far ahead as the conveyor has records, and a
//! round waits only for the experts its list names.
//!
//! Records are taken from what is free, in the device's order of the
//! experts that need them (by layer, then by the step that reads each, then
//! by the round that lists it): an expert takes a record only while the
//! free ones exceed what the experts before it still lack, and a need that
//! appears late (a hit a scratch claim demoted, a read taken
//! over) is met first by the latest expert after it that holds a record it
//! has not listed, which yields it and is read again. So the earliest
//! expert the device waits on always progresses, its listed records
//! freeing round by round. An expert is carried at most once: a step that
//! comes to read one the conveyor carries already (a failed step's) lists
//! that record.
//!
//! Records its lender lends it are the store's between groups; they are a
//! group's lease, granted from its first request on, before any hit is
//! taken (`Scratch::lease`), so no hit lies in one, and returned empty once
//! the group is past: the conveyor holds the stored form, which
//! `routed_round` repacks, so a claimed record holds no bank-form expert.
//!
//! Beside a host tier, a cold expert the tier keeps whole is not read and
//! takes no record: the fill's tier copy reads its tier record, already in
//! the resident form, in place into its scratch slot after round 0, and no
//! round converts it (`Scratch::fix_rounds`). A cold expert read into the
//! conveyor lands into the tier too, from its conveyor record
//! ([`ConveyorLanding`]), which takes no read until that landing ends.
//!
//! Where the host addresses the scratch (unified memory), its slots carry
//! experts too, at no memory: an expert may be read into the base of a
//! scratch slot no step reads or converts into until the expert's round
//! has converted it ([`Self::take`], `Scratch::lendable_slot`, once the
//! group's lease holds the scratch), and
//! its round converts it from there (`routed_round`'s negative `from`).
//! A slot's record is `records + slot`, past the conveyor's own; it frees
//! as a conveyor record does, and holds no bytes kept past the group.

use super::source::{Outcome, Records, Ticket};
use super::watcher::{ScratchGroup, Step};
use std::sync::Arc;

/// Where an expert is on its way into the conveyor: being read into
/// conveyor record `record`, held whole in it, or listed for `lists`
/// rounds' converts, each of which the device may read until the round
/// after it (a step that failed leaves its list standing, and the next step
/// to route the expert lists it again).
pub(super) enum State {
    Reading { ticket: Arc<Ticket>, record: u32 },
    Held { record: u32 },
    Listed { record: u32, lists: u32 },
}

/// The group the conveyor serves, a prompt group (its first step and its
/// steps, as the steps that began it read them), and whether the device is
/// past it (the conveyor then clears once nothing of the group runs,
/// `Scratch::clear_past`, and takes no later group's request before). What
/// of its lease it holds is its lender's host records' to say
/// (`Directory::leased`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Serving {
    pub group: ScratchGroup,
    pub past: bool,
}

/// The group lending the conveyor its bottom host records
/// (`planning::Lender`; on unified memory the scratch's too), which are a
/// prompt group's lease (`Directory::lease`, whose records count them,
/// `HostRecords::lent`), and where each staging pool's conveyor lies in
/// them (`planning::ConveyorPlan`): pool `p`'s conveyor lies at `offset`
/// bytes of its routed tensor's lent records ([`LentPool`]).
pub(super) struct Lending {
    pub group: usize,
    pub pools: Vec<LentPool>,
    /// On `Placer::Bank` (unified memory), each scratch form's layout inside
    /// `0..lent` (empty on `Placer::Tier` or tests without scratch geometry).
    pub scratch: Vec<LentPool>,
    /// First seed-addressable record (`base_lent <= lent`) on `Placer::Bank`
    /// when `[seeded_from, lent)` is a phase-aware bulk conveyor extension
    /// (`None` defaults to `host_lent`).
    pub seeded_from: Option<usize>,
}

/// A pool's conveyor in the lent records: each lent record of its routed
/// tensor `record` bytes, the conveyor's records of `conveyor` bytes each at
/// `offset` bytes of them, one after another.
pub(super) struct LentPool {
    pub record: u64,
    pub offset: u64,
    pub conveyor: u64,
}

impl Lending {
    /// The lent records conveyor record `record` of pool `pool` lies across.
    pub fn records(&self, pool: usize, record: u32) -> std::ops::RangeInclusive<usize> {
        Self::span(&self.pools[pool], u64::from(record))
    }

    fn span(pool: &LentPool, index: u64) -> std::ops::RangeInclusive<usize> {
        let LentPool { record: bytes, offset, conveyor } = pool;
        let start = offset + conveyor * index;
        let lent = |byte: u64| usize::try_from(byte / bytes).expect("a lent record");
        lent(start)..=lent(start + conveyor - 1)
    }

    /// Whether unified-memory scratch geometry inside `0..lent` is known,
    /// enabling demand-derived partial leasing.
    pub fn has_scratch(&self) -> bool {
        !self.scratch.is_empty()
    }

    /// All lent record indices in `0..lent` covered by conveyor records
    /// `0..count` across all staging pools.
    pub fn conveyor_records(&self, count: usize) -> impl Iterator<Item = usize> + '_ {
        (0..count).flat_map(move |record| {
            self.pools.iter().flat_map(move |pool| Self::span(pool, record as u64))
        })
    }

    /// All lent record indices in `0..lent` covered by scratch slot `slot`
    /// across all scratch forms.
    pub fn scratch_records(&self, slot: usize) -> impl Iterator<Item = usize> + '_ {
        self.scratch.iter().flat_map(move |pool| Self::span(pool, slot as u64))
    }
}

/// The reads [`Conveyor::settle`] found ended, the experts whose reads
/// landed whole, (layer, expert, conveyor record), and the experts whose
/// reads failed, with why.
#[derive(Default)]
pub(super) struct Settled {
    pub ended: usize,
    pub landed: Vec<(usize, usize, u32)>,
    pub failed: Vec<(usize, usize, String)>,
}

/// An expert held whole in conveyor record `record` of its layer's form,
/// landing from it into its host tier's record `tier`, read for step `read`
/// (`Conveyor::land`): the conveyor record takes no read until its landing
/// ends, as `ended` records (landed: its bytes are whole; unlanded if
/// cancelled via `cancel`).
pub(super) struct ConveyorLanding {
    pub layer: usize,
    pub expert: usize,
    pub record: u32,
    pub tier: u32,
    pub read: Option<Step>,
    pub ended: crate::experts::landing::Ended,
    pub cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// What carries the conveyor: `records` records of each form, where they
/// lie in the records its lender lends, and each staging pool's records as
/// the host addresses them, which reads land in.
pub(super) struct Carrier {
    pub records: usize,
    /// The scratch slots that may carry experts: the widest layer's where
    /// the host addresses the scratch, else none.
    pub slots: usize,
    pub lending: Lending,
    pub pools: Vec<Records>,
}

pub(super) struct Conveyor {
    /// Each streamed layer's staging pool indices, in record order.
    layer_pools: Vec<Vec<usize>>,
    /// Per layer, where each expert carried is.
    carried: Vec<Vec<Option<State>>>,
    /// The experts being read, (layer, expert): what settling looks at.
    reading: Vec<(usize, usize)>,
    /// Each physical conveyor slot's expert (layer, expert): all staging pools
    /// share one conveyor region, so each slot has at most one owner.
    occupant: Vec<Option<(usize, usize)>>,
    /// Per scratch slot, the expert (layer, expert) whose stored bytes it
    /// carries, from its read's start until its round's converts are past.
    slots: Vec<Option<(usize, usize)>>,
    /// The landings into the host tier from conveyor records in flight.
    landings: Vec<ConveyorLanding>,
    /// The group served, from its first scratch request until the device is
    /// past it.
    pub serving: Option<Serving>,
    pub carrier: Carrier,
}

/// The order a carried expert lies in a round's list: whole first, then
/// being read, and not yet read.
pub(super) fn readiness(state: Option<&State>) -> u8 {
    match state {
        Some(State::Held { .. } | State::Listed { .. }) => 0,
        Some(State::Reading { .. }) => 1,
        None => 2,
    }
}

impl Conveyor {
    /// A conveyor for layers whose routed tensors use `layer_pools` (of
    /// layers of `experts` experts each), carried by `carrier`; every
    /// record empty.
    pub fn new(layer_pools: Vec<Vec<usize>>, experts: &[usize], carrier: Carrier) -> Self {
        Self {
            carried: experts.iter().map(|&experts| (0..experts).map(|_| None).collect()).collect(),
            reading: Vec::new(),
            occupant: vec![None; carrier.records],
            slots: vec![None; carrier.slots],
            landings: Vec::new(),
            layer_pools,
            serving: None,
            carrier,
        }
    }

    /// How `ticket`'s read ended, none while it runs: the one observation
    /// settling ([`Self::settle`]) and quiet ([`Self::quiet`]) read.
    fn ended(&self, ticket: &Ticket) -> Option<Outcome> {
        ticket.wait_until(std::time::Instant::now())
    }

    /// The group lending the records that carry it.
    pub fn lending(&self) -> &Lending {
        &self.carrier.lending
    }

    /// Number of conveyor records carried by the lender's lent zone.
    pub fn records(&self) -> usize {
        self.carrier.records
    }


    /// The scratch slot record `record` names, if it names one (past the
    /// conveyor's own records).
    pub fn slot_of(&self, record: u32) -> Option<u32> {
        (record as usize >= self.carrier.records).then(|| record - self.carrier.records as u32)
    }

    /// The `from` a round's landing list names record `record` by
    /// (`routed_round`): a conveyor record, or -1 - slot.
    pub fn listed_from(&self, record: u32) -> i32 {
        match self.slot_of(record) {
            Some(slot) => -1 - slot as i32,
            None => record as i32,
        }
    }

    /// The scratch slots that may carry an expert.
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    /// The expert whose stored bytes scratch slot `slot` carries, if any.
    pub fn borrower(&self, slot: usize) -> Option<(usize, usize)> {
        self.slots.get(slot).copied().flatten()
    }

    /// The record that names scratch slot `slot`.
    pub fn slot_record(&self, slot: usize) -> u32 {
        assert!(slot < self.slots.len(), "scratch slot {slot} of {}", self.slots.len());
        (self.carrier.records + slot) as u32
    }

    /// Free record `record` for another read, a conveyor record or a slot.
    fn unoccupy(&mut self, record: u32) {
        match self.slot_of(record) {
            Some(slot) => self.slots[slot as usize] = None,
            None => self.occupant[record as usize] = None,
        }
    }

    /// Where expert `expert` of `layer` is, if carried.
    pub fn state(&self, layer: usize, expert: usize) -> Option<&State> {
        self.carried[layer][expert].as_ref()
    }

    /// Whether expert `expert` of `layer` is whole where the device reads
    /// it next: held in its conveyor record, or listed by a round, which
    /// leaves the record whole.
    pub fn whole(&self, layer: usize, expert: usize) -> bool {
        matches!(self.state(layer, expert), Some(State::Held { .. } | State::Listed { .. }))
    }

    fn free(records: &[Option<(usize, usize)>]) -> impl Iterator<Item = u32> + '_ {
        records.iter().enumerate().filter(|(_, occupant)| occupant.is_none()).map(|(record, _)| record as u32)
    }

    /// Whether conveyor record `rec_a` of `layer_a` and `rec_b` of `layer_b`
    /// overlap in the shared conveyor backing: always for equal slot indices,
    /// or when layers with distinct pool record sizes overlap byte ranges in
    /// any shared carrier tensor.
    fn overlaps(&self, layer_a: usize, rec_a: u32, layer_b: usize, rec_b: u32) -> bool {
        if rec_a == rec_b {
            return true;
        }
        let pa = &self.layer_pools[layer_a];
        let pb = &self.layer_pools[layer_b];
        if pa == pb {
            return false;
        }
        let pools = &self.carrier.lending.pools;
        pa.iter().zip(pb).any(|(&pa, &pb)| {
            if pa == pb {
                return false;
            }
            let a = &pools[pa];
            let b = &pools[pb];
            let a_start = a.offset + u64::from(rec_a) * a.conveyor;
            let a_end = a_start + a.conveyor;
            let b_start = b.offset + u64::from(rec_b) * b.conveyor;
            let b_end = b_start + b.conveyor;
            a_start < b_end && b_start < a_end
        })
    }

    /// Whether conveyor record `record` of `layer` overlaps any currently
    /// occupied conveyor slot or in-flight conveyor landing.
    fn conflicts(&self, layer: usize, record: u32) -> bool {
        self.occupant
            .iter()
            .enumerate()
            .any(|(other_rec, occ)| occ.is_some_and(|(other_layer, _)| self.overlaps(layer, record, other_layer, other_rec as u32)))
            || self.landings.iter().any(|landing| self.overlaps(layer, record, landing.layer, landing.record))
    }

    /// The conveyor records free for `layer` that `admits`: none carries an
    /// expert, none overlaps an occupied record of another pool size, and no
    /// landing reads it.
    pub fn free_conveyor(&self, layer: usize, admits: impl Fn(u32) -> bool) -> Vec<u32> {
        Self::free(&self.occupant).filter(|&record| !self.conflicts(layer, record) && admits(record)).collect()
    }

    /// Each staging pool's conveyor records, as the host addresses them.
    pub fn pools(&self) -> &[Records] {
        &self.carrier.pools
    }

    /// `landing` lands an expert from its conveyor record into the host
    /// tier from now: the record takes no read until it ends.
    pub fn land(&mut self, landing: ConveyorLanding) {
        self.landings.push(landing);
    }

    /// Cancel every in-flight landing from a conveyor record into the host
    /// tier so the next group never stalls behind previous-group CPU repacks.
    pub fn cancel_landings(&mut self) {
        for landing in &self.landings {
            landing.cancel.store(true, std::sync::atomic::Ordering::Release);
        }
    }

    /// Cancel any in-flight landing holding or overlapping conveyor record
    /// `record` for `layer`.
    pub fn cancel_landing_for(&mut self, layer: usize, record: u32) {
        for landing in &self.landings {
            if landing.record == record || self.overlaps(layer, record, landing.layer, landing.record) {
                landing.cancel.store(true, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// A conveyor record for `layer` that `admits` and is occupied by no
    /// active GPU round (nor overlaps one), held only by an uncancelled
    /// [`ConveyorLanding`].
    pub fn landing_only_record(&self, layer: usize, admits: impl Fn(u32) -> bool) -> Option<u32> {
        Self::free(&self.occupant).find(|&record| {
            admits(record)
                && !self.occupant.iter().enumerate().any(|(other_rec, occ)| {
                    occ.is_some_and(|(other_layer, _)| self.overlaps(layer, record, other_layer, other_rec as u32))
                })
                && self.landings.iter().any(|landing| {
                    (landing.record == record || self.overlaps(layer, record, landing.layer, landing.record))
                        && !landing.cancel.load(std::sync::atomic::Ordering::Acquire)
                })
        })
    }

    /// Take the conveyor landings that ended: each ended with `Some(true)`
    /// (landed) or `Some(false)` (cancelled).
    pub fn landed(&mut self) -> Vec<ConveyorLanding> {
        let (ended, running): (Vec<_>, Vec<_>) =
            std::mem::take(&mut self.landings).into_iter().partition(|landing| landing.ended.get().is_some());
        self.landings = running;
        ended
    }

    /// Every `(layer, expert, record)` currently held whole in a conveyor
    /// record (`State::Held`) that does not yet have an active
    /// [`ConveyorLanding`] in flight.
    pub fn held_without_landing(&self) -> Vec<(usize, usize, u32)> {
        let mut out = Vec::new();
        for (layer, experts) in self.carried.iter().enumerate() {
            for (expert, state) in experts.iter().enumerate() {
                if let Some(State::Held { record }) = *state {
                    if !self.landings.iter().any(|l| l.layer == layer && l.expert == expert) {
                        out.push((layer, expert, record));
                    }
                }
            }
        }
        out
    }

    /// Release a conveyor record held whole (`State::Held`) once its host-side
    /// `Converting` landing into `HostTier` has completed (no-op if not held).
    pub fn release_held(&mut self, layer: usize, expert: usize) {
        if matches!(self.carried[layer][expert], Some(State::Held { .. })) {
            self.yield_record(layer, expert);
        }
    }

    /// Evict one `State::Held` conveyor record (not a scratch slot and not
    /// currently landing) that is not owned by any active tier (`!is_owned`)
    /// and whose byte range overlaps an admitted conveyor record for
    /// `target_layer`. Prefers dead/stale/future layers (`layer != target_layer`)
    /// first, falling back to speculative same-layer (`layer == target_layer`)
    /// unowned records so wrong predictions filling all compatible slots can
    /// never deadlock a mandatory expert. Returns `Some((layer, expert))` if a
    /// compatible record was freed.
    pub fn evict_unowned_held_for(
        &mut self,
        target_layer: usize,
        admits: impl Fn(u32) -> bool,
        is_owned: impl Fn(usize, usize) -> bool,
    ) -> Option<(usize, usize)> {
        let total = self.occupant.len() as u32;
        for same_layer in [false, true] {
            for layer in (0..self.carried.len()).rev() {
                if (layer == target_layer) != same_layer {
                    continue;
                }
                for expert in (0..self.carried[layer].len()).rev() {
                    let Some(State::Held { record }) = self.carried[layer][expert] else {
                        continue;
                    };
                    if self.slot_of(record).is_some()
                        || self.landings.iter().any(|l| l.layer == layer && l.expert == expert)
                        || is_owned(layer, expert)
                    {
                        continue;
                    }
                    let frees_for_target = (0..total)
                        .any(|cand| admits(cand) && self.overlaps(target_layer, cand, layer, record));
                    if !frees_for_target {
                        continue;
                    }
                    self.yield_record(layer, expert);
                    return Some((layer, expert));
                }
            }
        }
        None
    }

    /// Whether lent record `lent_record` of the lender group is currently
    /// overlapped by any occupied conveyor slot (`Reading`, `Held`, or
    /// `Listed` for an in-flight GPU round) or any active `ConveyorLanding`.
    pub fn lent_record_in_use(&self, lent_record: usize) -> bool {
        let occupied = self.occupant.iter().enumerate().any(|(rec, occ)| {
            occ.is_some_and(|(layer, _)| {
                self.layer_pools[layer]
                    .iter()
                    .any(|&pool| self.carrier.lending.records(pool, rec as u32).contains(&lent_record))
            })
        });
        if occupied {
            return true;
        }
        self.landings.iter().any(|landing| {
            self.layer_pools[landing.layer]
                .iter()
                .any(|&pool| self.carrier.lending.records(pool, landing.record).contains(&lent_record))
        })
    }

    /// Evict every unowned `State::Held` proactive conveyor entry overlapping
    /// any lent record in `range` (`[seeded_from, lent)`), returning the
    /// evicted `(layer, expert)` pairs so telemetry accounts for them.
    pub fn evict_unowned_held_in_lent_range(
        &mut self,
        range: std::ops::Range<usize>,
        is_owned: impl Fn(usize, usize) -> bool,
    ) -> Vec<(usize, usize)> {
        let mut evicted = Vec::new();
        for rec in 0..self.occupant.len() {
            let Some((layer, expert)) = self.occupant[rec] else {
                continue;
            };
            if !matches!(self.carried[layer][expert], Some(State::Held { record }) if record == rec as u32) {
                continue;
            }
            if self.slot_of(rec as u32).is_some()
                || self.landings.iter().any(|l| l.layer == layer && l.expert == expert)
                || is_owned(layer, expert)
            {
                continue;
            }
            let touches = self.layer_pools[layer].iter().any(|&pool| {
                let span = self.carrier.lending.records(pool, rec as u32);
                *span.start() < range.end && *span.end() >= range.start
            });
            if touches {
                self.yield_record(layer, expert);
                evicted.push((layer, expert));
            }
        }
        evicted
    }

    /// Atomically reserve and admit a proactive batch of `experts` for `layer`
    /// only if compatible free conveyor records cover `reserve + experts.len()`
    /// for `layer` AND leave at least `reserve` free, non-overlapping records
    /// admitted for `reserve_layer` (handling heterogeneous layer formats and
    /// admission sets). Reservation and admission share this single owner (no
    /// racy snapshot): returns `None` without taking any record if the batch
    /// would encroach on `reserve`.
    pub fn try_take_proactive_batch(
        &mut self,
        layer: usize,
        experts: &[usize],
        reserve_layer: usize,
        reserve: usize,
        admits: impl Fn(&Self, u32) -> bool,
        reserve_admits: impl Fn(&Self, u32) -> bool,
    ) -> Option<Vec<(usize, u32)>> {
        if experts.is_empty() {
            return Some(Vec::new());
        }
        let free = self.free_conveyor(layer, |record| admits(self, record));
        if free.len() < reserve.saturating_add(experts.len()) {
            return None;
        }
        let chosen = &free[..experts.len()];
        let remaining_for_reserve = self
            .free_conveyor(reserve_layer, |record| reserve_admits(self, record))
            .into_iter()
            .filter(|&rec| {
                !chosen
                    .iter()
                    .any(|&taken_rec| self.overlaps(reserve_layer, rec, layer, taken_rec))
            })
            .count();
        if remaining_for_reserve < reserve {
            return None;
        }
        let mut taken = Vec::with_capacity(experts.len());
        for (&expert, &record) in experts.iter().zip(chosen.iter()) {
            self.take(layer, expert, record);
            taken.push((expert, record));
        }
        Some(taken)
    }

    /// Expert `expert` of `layer` takes record `record` for its read: a
    /// conveyor record, or a scratch slot (one `Scratch::lendable_slot`
    /// found free of every step's use until the expert's round converts
    /// it).
    pub fn take(&mut self, layer: usize, expert: usize, record: u32) {
        if let Some(slot) = self.slot_of(record) {
            let borrower = &mut self.slots[slot as usize];
            assert!(borrower.is_none(), "a scratch slot carries two experts");
            *borrower = Some((layer, expert));
            return;
        }
        assert!(
            !self.conflicts(layer, record),
            "conveyor record {record} of layer {layer} overlaps an occupied record or landing"
        );
        let slot = &mut self.occupant[record as usize];
        assert!(slot.is_none(), "a conveyor record carries two experts");
        *slot = Some((layer, expert));
    }

    /// Give back record `record`.
    pub fn untake(&mut self, record: u32) {
        self.unoccupy(record);
    }

    /// Expert `expert` of `layer` is being read into conveyor record
    /// `record`, which it took.
    pub fn reading(&mut self, layer: usize, expert: usize, ticket: Arc<Ticket>, record: u32) {
        let slot = &mut self.carried[layer][expert];
        assert!(slot.is_none(), "an expert carried twice");
        *slot = Some(State::Reading { ticket, record });
        self.reading.push((layer, expert));
    }

    /// How many experts are being read now.
    pub fn reads_in_flight(&self) -> usize {
        self.reading.len()
    }

    /// Settle the reads that ended ([`Self::ended`]): one that landed
    /// holds its expert whole; one that failed carries nothing, its record
    /// free. The reads that ended, the experts landed whole, and the experts
    /// whose reads failed, with why.
    pub fn settle(&mut self) -> Settled {
        let mut settled = Settled::default();
        let mut reading = std::mem::take(&mut self.reading);
        reading.retain(|&(layer, expert)| {
            let Some(State::Reading { ticket, record }) = &self.carried[layer][expert] else {
                unreachable!("expert {expert} of layer {layer} is listed as being read");
            };
            let record = *record;
            let Some(ended) = self.ended(ticket) else {
                return true;
            };
            settled.ended += 1;
            match ended {
                Outcome::Read => {
                    self.carried[layer][expert] = Some(State::Held { record });
                    settled.landed.push((layer, expert, record));
                }
                Outcome::Failed(reason) => {
                    self.carried[layer][expert] = None;
                    self.untake(record);
                    settled.failed.push((layer, expert, reason));
                }
                Outcome::Panicked(panic) => panic.resume(),
            }
            false
        });
        self.reading = reading;
        settled
    }

    pub fn list(&mut self, layer: usize, expert: usize) -> u32 {
        let (record, lists) = match self.carried[layer][expert] {
            Some(State::Held { record }) => (record, 1),
            Some(State::Listed { record, lists }) => (record, lists + 1),
            _ => panic!("listed expert {expert} of layer {layer}, which the conveyor does not hold"),
        };
        self.carried[layer][expert] = Some(State::Listed { record, lists });
        record
    }

    /// Expert `expert` of `layer`, held whole in a conveyor record no round
    /// lists, yields that record to an expert the device needs before it:
    /// it is forgotten, to be read again.
    pub fn yield_record(&mut self, layer: usize, expert: usize) {
        match self.carried[layer][expert].take() {
            Some(State::Held { record }) => self.untake(record),
            _ => panic!("expert {expert} of layer {layer} yields no record it holds unlisted"),
        }
    }

    /// A round that listed expert `expert` of `layer` is past (the device
    /// converted it, or is past every step that could): its record frees
    /// once no list stands.
    pub fn release(&mut self, layer: usize, expert: usize) {
        let Some(State::Listed { record, lists }) = self.carried[layer][expert] else {
            panic!("released expert {expert} of layer {layer}, which no round listed");
        };
        self.carried[layer][expert] = match lists {
            1 => {
                self.unoccupy(record);
                None
            }
            _ => Some(State::Listed { record, lists: lists - 1 }),
        };
    }

    /// Free every unlisted record of a layer the served group is past
    /// (`past`): no step of the group lists it any more.
    pub fn release_past(&mut self, past: impl Fn(usize) -> bool) {
        for layer in (0..self.carried.len()).filter(|&layer| past(layer)) {
            for expert in 0..self.carried[layer].len() {
                match self.carried[layer][expert] {
                    // A listed record frees as its rounds pass.
                    Some(State::Held { record }) => {
                        self.carried[layer][expert] = None;
                        self.unoccupy(record);
                    }

                    _ => {}
                }
            }
        }
    }

    /// Whether nothing of the group past runs any more: no read, no
    /// landing from a conveyor record (each learned by [`Self::landed`]
    /// first). Each one's end is an event of the load.
    pub fn quiet(&self) -> bool {
        self.landings.is_empty()
            && !self.reading.iter().any(|&(layer, expert)| {
                matches!(&self.carried[layer][expert], Some(State::Reading { ticket, .. }) if self.ended(ticket).is_none())
            })
    }

    /// Current `(reading, held, listed)` record counts across the conveyor for
    /// occupancy telemetry.
    pub fn state_counts(&self) -> (usize, usize, usize) {
        let mut reading = 0usize;
        let mut held = 0usize;
        let mut listed = 0usize;
        for &(layer, expert) in self.occupant.iter().flatten() {
            match self.carried[layer][expert] {
                Some(State::Reading { .. }) => reading += 1,
                Some(State::Held { .. }) => held += 1,
                Some(State::Listed { .. }) => listed += 1,
                None => {}
            }
        }
        (reading, held, listed)
    }

    /// Empty every record, the group past and nothing of it running
    /// ([`Self::quiet`]).
    pub fn clear(&mut self) {
        self.reading.clear();
        for experts in &mut self.carried {
            experts.iter_mut().for_each(|state| *state = None);
        }
        self.occupant.iter_mut().for_each(|record| *record = None);
        self.slots.iter_mut().for_each(|slot| *slot = None);
    }
}
