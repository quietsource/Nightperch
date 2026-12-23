//! Operational wall-time accounting. Estimates admit work, never prove a
//! deadline or predict an unmeasured candidate's performance.
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lane {
    Discovery,
    Refinement,
}

#[derive(Clone, Debug, Default)]
pub struct FeedbackCosts {
    pub domain: Duration,
    pub native_and_executable: Duration,
    pub observation: Duration,
    pub input_and_admission: Duration,
    pub reference_and_checks: Duration,
    pub publication: Duration,
    pub discovery: Duration,
    pub refinement: Duration,
}

#[derive(Clone, Copy, Debug)]
enum ClockState {
    Running { since: Instant, prior: Duration },
    Suspended { elapsed: Duration },
}

pub(super) struct Ledger {
    clock: ClockState,
    allowance: Duration,
    publication_reserve: Duration,
    pub costs: FeedbackCosts,
}
impl Ledger {
    pub fn new(started: Instant, allowance: Duration) -> Self {
        Self {
            clock: ClockState::Running {
                since: started,
                prior: Duration::ZERO,
            },
            allowance,
            publication_reserve: Duration::ZERO,
            costs: FeedbackCosts::default(),
        }
    }
    pub fn elapsed(&self) -> Duration {
        match self.clock {
            ClockState::Running { since, prior } => prior + since.elapsed(),
            ClockState::Suspended { elapsed } => elapsed,
        }
    }
    pub fn remaining(&self) -> Duration {
        self.allowance
            .saturating_sub(self.elapsed())
            .saturating_sub(self.publication_reserve)
    }
    pub fn deadline(&self) -> Option<Instant> {
        match self.clock {
            ClockState::Running { since, prior } => Some(
                since
                    .checked_add(
                        self.allowance
                            .saturating_sub(prior)
                            .saturating_sub(self.publication_reserve),
                    )
                    .expect("campaign deadline exceeds monotonic clock range"),
            ),
            ClockState::Suspended { .. } => None,
        }
    }
    pub fn allows(&self, estimate: Option<Duration>) -> bool {
        let remaining = self.remaining();
        !remaining.is_zero() && estimate.is_none_or(|cost| cost < remaining)
    }
    pub fn next_lane(&self, discovery: bool, refinement: bool) -> Option<Lane> {
        match (discovery, refinement) {
            (false, false) => None,
            (true, false) => Some(Lane::Discovery),
            (false, true) => Some(Lane::Refinement),
            (true, true) if self.costs.discovery <= self.costs.refinement => Some(Lane::Discovery),
            (true, true) => Some(Lane::Refinement),
        }
    }
    pub fn charge(&mut self, lane: Lane, elapsed: Duration) {
        match lane {
            Lane::Discovery => self.costs.discovery += elapsed,
            Lane::Refinement => self.costs.refinement += elapsed,
        }
    }
    pub fn published(&mut self, elapsed: Duration) {
        self.costs.publication += elapsed;
        self.publication_reserve = self.publication_reserve.max(elapsed.saturating_mul(2));
    }
    /// Time between explicit preparation calls is not charged. The next call
    /// starts its clock before compatibility checks, preserving prior spending.
    pub fn resume(&mut self, additional: Duration) {
        let ClockState::Suspended { elapsed } = self.clock else {
            panic!("only suspended preparation can resume");
        };
        self.allowance += additional;
        self.clock = ClockState::Running {
            since: Instant::now(),
            prior: elapsed,
        };
    }
    pub fn suspend(&mut self) {
        let ClockState::Running { since, prior } = self.clock else {
            panic!("preparation already suspended");
        };
        self.clock = ClockState::Suspended {
            elapsed: prior + since.elapsed(),
        };
    }
}

#[derive(Default)]
pub(super) struct ObservedCost {
    samples: Vec<Duration>,
}
impl ObservedCost {
    pub fn record(&mut self, elapsed: Duration) {
        if self.samples.len() == 8 {
            self.samples.remove(0);
        }
        self.samples.push(elapsed);
    }
    pub fn admission(&self) -> Option<Duration> {
        self.samples.iter().max().map(|cost| cost.saturating_mul(2))
    }
    pub fn ordering(&self) -> Option<Duration> {
        let mut samples = self.samples.clone();
        samples.sort();
        samples.get(samples.len() / 2).copied()
    }
}

/// Intents keep their age until consumed. A round is filled only after its
/// previous window drains; cheap newly generated work cannot displace it.
pub(super) struct IntentWindow<I> {
    pending: Vec<(u64, I)>,
    next_age: u64,
    deferred: Vec<(u64, I)>,
    resumed: std::collections::VecDeque<(u64, I)>,
}
impl<I> Default for IntentWindow<I> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            next_age: 0,
            deferred: Vec::new(),
            resumed: std::collections::VecDeque::new(),
        }
    }
}
impl<I> IntentWindow<I> {
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
    pub fn len(&self) -> usize {
        self.pending.len()
    }
    pub fn push(&mut self, intent: I) {
        assert!(self.pending.len() < 8);
        self.pending.push((self.next_age, intent));
        self.next_age += 1;
    }
    pub fn iter(&self) -> impl Iterator<Item = (usize, u64, &I)> {
        self.pending
            .iter()
            .enumerate()
            .map(|(i, (age, intent))| (i, *age, intent))
    }
    pub fn remove(&mut self, index: usize) -> I {
        self.pending.remove(index).1
    }
    pub fn defer(&mut self, index: usize) {
        self.deferred.push(self.pending.remove(index));
    }
    pub fn resume(&mut self) {
        self.deferred.append(&mut self.pending);
        self.deferred.extend(self.resumed.drain(..));
        self.deferred.sort_by_key(|(age, _)| *age);
        self.resumed.extend(self.deferred.drain(..));
        self.refill();
    }
    pub fn refill(&mut self) {
        if self.pending.is_empty() {
            for _ in 0..8 {
                let Some(intent) = self.resumed.pop_front() else {
                    break;
                };
                self.pending.push(intent);
            }
        }
    }
}

/// Combined native formation observations are keyed by the exact miss set.
/// We never apportion one combined duration among artifacts or extrapolate an
/// unmeasured unit's compile cost. Reuse can nevertheless reduce a union exactly.
#[derive(Default)]
pub(super) struct FormationCosts {
    records: Vec<(
        std::collections::HashSet<crate::realization::NativeArtifactRequestKey>,
        ObservedCost,
    )>,
}
impl FormationCosts {
    pub fn record(
        &mut self,
        missing: &[crate::realization::NativeArtifactRequestKey],
        elapsed: Duration,
    ) {
        let keys = missing
            .iter()
            .cloned()
            .collect::<std::collections::HashSet<_>>();
        if let Some((_, cost)) = self.records.iter_mut().find(|(set, _)| *set == keys) {
            cost.record(elapsed);
        } else {
            let mut cost = ObservedCost::default();
            cost.record(elapsed);
            self.records.push((keys, cost));
        }
    }
    pub fn estimate(
        &self,
        missing: &[crate::realization::NativeArtifactRequestKey],
        admission: bool,
    ) -> Option<Duration> {
        let keys = missing
            .iter()
            .cloned()
            .collect::<std::collections::HashSet<_>>();
        self.records
            .iter()
            .find(|(set, _)| *set == keys)
            .and_then(|(_, cost)| {
                if admission {
                    cost.admission()
                } else {
                    cost.ordering()
                }
            })
    }
}

/// Unknown work receives one exploratory turn, never an invented zero estimate.
/// Age breaks ties, and the bounded immutable round prevents starvation.
pub(super) fn order_cost(
    a: Option<Duration>,
    age_a: u64,
    b: Option<Duration>,
    age_b: u64,
) -> std::cmp::Ordering {
    a.is_some()
        .cmp(&b.is_some())
        .then(a.cmp(&b))
        .then(age_a.cmp(&age_b))
}

/// A finite sweep is affordable only with observed costs for every remaining
/// experiment and native union. Reserve a complete first confirmation stage
/// on both cases (2 arms * 8 observations * 2 cases) for every challenger.
pub(super) fn affordable_sweep(
    remaining: Duration,
    formation: Option<Duration>,
    screens: impl Iterator<Item = Option<Duration>>,
    confirmation: Option<Duration>,
) -> bool {
    let Some(mut total) = formation else {
        return false;
    };
    let Some(confirmation) = confirmation else {
        return false;
    };
    for screen in screens {
        let Some(screen) = screen else {
            return false;
        };
        total = total
            .saturating_add(screen)
            .saturating_add(confirmation.saturating_mul(32));
        if total >= remaining {
            return false;
        }
    }
    total < remaining
}
