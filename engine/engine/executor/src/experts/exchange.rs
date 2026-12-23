//! The exchange (`streaming_words.seismic`): the one protocol by which the
//! device asks the host for anything and waits for its answer, its host
//! side. Every request is a lane of a slot of a table of its kind
//! ([`ExchangeTable`]): the file kind's (the decode route's experts neither the
//! bank nor the tier holds), the site kind's (the CPU's misses), the
//! scratch kind's (a scratch-served step's request and its rounds). A
//! lane's request and answer are each one u64 step; the answer is the step
//! or the step with [`FAILED`], and only moves forward. The wait rule is
//! the kernels' (`slot_answered` in routed.seismic), computed here alone
//! ([`ExchangeTable::answered`]), which a test runs against the reference body.
//! Its liveness is its watchdog's ([`Watchdog`]): a lane the device waits
//! on left unanswered past the load's bound ends the process with why. Its
//! host's own is its pulse's ([`Pulse`]): every table beats while it lives,
//! so a spinning wait whose host is gone ends.

mod pulse;
mod watchdog;

pub(crate) use pulse::Pulse;
pub(in crate::experts) use watchdog::{Bound, Bounds, Kind, Park, Parked, Probe, Progress, Trip, Watchdog, Watched, Witness, abort};

use super::Words;
use perchcore_kernels::{SlotTable, constants};

/// The failure flag of an answer: bit 63, SLOT_FAILED of its high word.
pub(crate) const FAILED: u64 = (constants::SLOT_FAILED as u64) << 32;

/// What a lane's answer holds for a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    /// The step's answer: its payload is whole.
    Answered,
    /// The step's failure.
    Failed,
}

/// One table of the exchange, host-shared, laid out as its kind's
/// [`SlotTable`].
#[derive(Clone)]
pub(crate) struct ExchangeTable {
    words: Words,
    table: SlotTable,
    /// Its place in the host's pulse, which beats it while it lives.
    _pulsed: std::sync::Arc<pulse::Pulsed>,
}

impl ExchangeTable {
    /// The table `table` over `tensor`'s words, every one zero (no lane is
    /// requested for any step: steps begin at one), joined to its load's
    /// `pulse`: no table a device can wait on goes unpulsed.
    pub(crate) fn new(tensor: seismic::Tensor, table: SlotTable, pulse: &Pulse) -> Result<Self, String> {
        let words = Words::new(tensor, table.words(), 0)?;
        Ok(Self { _pulsed: std::sync::Arc::new(pulse.join(words.clone(), table)?), words, table })
    }

    pub(crate) fn table(&self) -> SlotTable {
        self.table
    }

    /// The device whose steps it serves.
    pub(crate) fn device(&self) -> seismic::Device {
        self.words.tensor.device()
    }

    fn at(&self, step: u64, lane: u64, index: u64) -> usize {
        assert!(index < self.table.width(), "word {index} of a lane of {}", self.table.width());
        (self.table.lane(step, lane) + index) as usize
    }

    /// The step lane `lane` of `step`'s slot is requested for.
    pub(crate) fn request_of(&self, step: u64, lane: u64) -> u64 {
        self.words.load_u64(self.at(step, lane, constants::SLOT_REQUEST))
    }

    /// Whether lane `lane` of `step`'s slot is requested for `step`.
    pub(crate) fn requested(&self, step: u64, lane: u64) -> bool {
        self.request_of(step, lane) == step
    }

    /// The earliest of `steps` lane `lane` is requested for that `live`
    /// admits. It reads only those steps' slots, so what a look costs follows
    /// the steps it can find, not the slots of the flight.
    pub(crate) fn earliest_requested(&self, steps: std::ops::Range<u64>, lane: u64, live: impl Fn(u64) -> bool) -> Option<u64> {
        steps.into_iter().find(|&step| self.requested(step, lane) && live(step))
    }

    /// Request lane `lane` for `step`, after its payload: as the device does,
    /// for a request the host makes (a measurement's, a qualification's, a
    /// test's), or for a wait whose request is its arrival where the device
    /// cannot store it before its park (`watcher::parks`). The lane's
    /// SLOT_VIOLATED is cleared first, as the device's request does.
    pub(crate) fn request(&self, step: u64, lane: u64) {
        self.store(step, lane, constants::SLOT_VIOLATED, 0);
        self.words.store_u64(self.at(step, lane, constants::SLOT_REQUEST), step);
    }

    /// What lane `lane`'s answer holds for `step`: none while it holds an
    /// earlier step's.
    pub(crate) fn answer_of(&self, step: u64, lane: u64) -> Option<Answer> {
        match self.words.load_u64(self.at(step, lane, constants::SLOT_ANSWER)) {
            held if held == step => Some(Answer::Answered),
            held if held == step | FAILED => Some(Answer::Failed),
            _ => None,
        }
    }

    /// The exchange's one wait rule (`slot_answered`): `step`'s wait on lane
    /// `lane` is over once the lane is not requested for it (nothing is
    /// awaited) or its answer holds the step or its failure.
    pub(crate) fn answered(&self, step: u64, lane: u64) -> bool {
        !self.requested(step, lane) || self.answer_of(step, lane).is_some()
    }

    /// Answer lane `lane` for `step` (`failed`: with the failure flag),
    /// after its payload: the answer only moves forward, so an answer for a
    /// step no later than the one it holds, its failure included, leaves
    /// it. Whether it published. While a test starves the host
    /// (`Pulse::starve`), the answering thread stalls until it ends.
    pub(crate) fn answer(&self, step: u64, lane: u64, failed: bool) -> bool {
        let value = if failed { step | FAILED } else { step };
        self.words.update_u64(self.at(step, lane, constants::SLOT_ANSWER), |held| (held & !FAILED < step).then_some(value))
    }

    /// Whether `step`'s wait on lane `lane` ended on its still pulse, before
    /// its answer: the waiting kernel stored the step as the lane's
    /// SLOT_EXPIRED as it gave up (`streaming_await_slot`), which nothing
    /// else writes. Read once the device is past the step.
    pub(crate) fn expired(&self, step: u64, lane: u64) -> bool {
        self.words.load_u64(self.at(step, lane, constants::SLOT_EXPIRED)) == step
    }

    /// What a kernel stores in SLOT_VIOLATED for `step`: its low word with
    /// VIOLATED_STAMP set, which no zeroed word equals.
    fn violation(step: u64) -> i32 {
        (step as u32 | constants::VIOLATED_STAMP as u32) as i32
    }

    /// Whether a kernel found a state the protocol never reaches while
    /// `step` waited on lane `lane`: it stored the step's low word as the
    /// lane's SLOT_VIOLATED (`streaming_land_await`), which nothing else
    /// writes. Read once the device is past the step, where it panics.
    pub(crate) fn violated(&self, step: u64, lane: u64) -> bool {
        self.load(step, lane, constants::SLOT_VIOLATED) == Self::violation(step)
    }

    /// Slot `slot`'s lane `lane` as it holds them, its request's step and
    /// its answer: what a reader with no step at hand reads (a pool watching
    /// its slots, a watchdog).
    pub(crate) fn held(&self, slot: u64, lane: u64) -> (u64, u64) {
        assert!(slot < self.table.slots(), "slot {slot} of {}", self.table.slots());
        (
            self.words.load_u64(self.at(slot, lane, constants::SLOT_REQUEST)),
            self.words.load_u64(self.at(slot, lane, constants::SLOT_ANSWER)),
        )
    }

    /// Payload word `index` of lane `lane` of `step`'s slot.
    pub(crate) fn load(&self, step: u64, lane: u64, index: u64) -> i32 {
        self.words.load(self.at(step, lane, index))
    }

    /// Store payload word `index` of lane `lane` of `step`'s slot.
    pub(crate) fn store(&self, step: u64, lane: u64, index: u64, value: i32) {
        self.words.store(self.at(step, lane, index), value)
    }
}
