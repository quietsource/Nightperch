//! True-route shadows at every depth of foresight and their real-vs-shadow gaps
//! (`designs/streamed-decode-ranking.md` §3.7, §4, §8 A9).
//!
//! Each depth `j` in `0..DEPTHS` runs its own pools, turnover (`horizon::Time`)
//! and decode-miss window (`horizon::Window`) `BEHIND = DEPTHS - 1` steps behind
//! the log on **true routes** (every ahead token's actual route, stand rate 1):
//! a live lower bound `U_shadow(j)` that tracks the workload whatever depth the
//! run executes. When depth `j` executes, the gap `Δ_j = U_real − U_shadow(j)`
//! is measured into an `horizon::Aged` window on the bank-wide epoch; while `j`
//! does not run, `Δ_j` holds its last value with its age in tokens and
//! `U(j) = U_shadow(j) + Δ_j` follows the live shadow. Before `j` first runs,
//! `Δ_j` is `Delta::Unmeasured` (0), so `U(j)` is the lower bound and the regime
//! tries `j` at most once.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use super::super::directory::RoutedRead;
use super::super::horizon::{self, Advance, Horizon, Reader, RegimeAged, RegimeEpoch, RegimeWindow, Tier, Tokens};
use super::super::watcher::Step;
use super::super::DEPTHS;
use super::calibration::{Calibration, ShadowScratch};
use super::history::History;
use super::{Evidence, Pools, Rows};

/// How many complete decode steps behind the log the shadows read: the deepest
/// foresight measured, in tokens. Every decode step emits at least one token
/// (its exact row's), so every depth's true routes are logged when the step is
/// read.
pub(super) const BEHIND: usize = DEPTHS - 1;

/// Depth `j`'s term of `U` for the regime (design §3.7): `U(j) = U_shadow(j) + Δ_j`,
/// printed as `(U_shadow, Δ, age)` with every regime decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Gap {
    /// `U_shadow(j)`: the true-route shadow's decode misses a token, live at
    /// every depth whatever executes.
    pub shadow: f64,
    pub delta: Delta,
}

/// `Δ_j = U_real − U_shadow(j)`, a regime-scoped `RegimeAged` window on the
/// bank-wide epochs counted only on steps that execute depth `j` within the
/// same physical [`RegimeEpoch`] (design §3.7, A9).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Delta {
    /// `j` has never executed in the current physical regime: `Δ_j = 0`,
    /// `U(j)` is the lower bound.
    Unmeasured,
    /// Measured in `regime`; `age` is the tokens since a step last executed `j`
    /// (0 while it runs), the frozen gap's age while it does not. Inapplicable
    /// by construction once the bank's [`RegimeEpoch`] advances past `regime`.
    Measured { regime: RegimeEpoch, delta: f64, age: Tokens },
}

impl Gap {
    /// `U(j) = max(0, U_shadow(j) + Δ_j)` (`Δ_j = 0` while unmeasured).
    /// Misses per token are physically non-negative; clamping prevents a
    /// cold-start negative `Δ_j` from turning `U(j)` negative once the shadow
    /// warms up. Panics where the result is not finite.
    pub(crate) fn needed(self) -> f64 {
        let delta = match self.delta {
            Delta::Unmeasured => 0.0,
            Delta::Measured { delta, .. } => delta,
        };
        let raw = self.shadow + delta;
        assert!(raw.is_finite(), "non-finite gap: {self:?}");
        raw.max(0.0)
    }
}

impl fmt::Display for Gap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.delta {
            Delta::Unmeasured => write!(f, "(U_shadow={:.3}, Δ=unmeasured)", self.shadow),
            Delta::Measured { delta, age, .. } => {
                write!(f, "(U_shadow={:.3}, Δ={:+.3}, age={:.1})", self.shadow, delta, age.get())
            }
        }
    }
}

/// One re-entry comparison for assumption A9 (design §4, §8): the first window
/// of `Δ_j` measured after re-entering a previously frozen depth, against its
/// frozen value and age.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reentry {
    pub depth: usize,
    pub frozen: f64,
    pub age: Tokens,
    pub observed: f64,
    pub stderr: f64,
    pub samples: u64,
}

impl fmt::Display for Reentry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "A9 depth {} re-entry: frozen={:+.3} (age={:.1} tok) vs observed={:+.3} ± {:.3} (n={})",
            self.depth,
            self.frozen,
            self.age.get(),
            self.observed,
            self.stderr,
            self.samples,
        )
    }
}

/// What the ranking logged for its shadows (`Reuse::shadows`), in the order
/// logged: each read with its rows, its evidence kind and its step's position
/// on the token clock (`horizon::Clock`), and each resize of a group's pools.
pub(crate) enum ShadowFeed {
    Read {
        read: RoutedRead,
        rows: Option<Arc<Rows>>,
        evidence: Evidence,
        clock: Tokens,
    },
    Resize {
        group: usize,
        records: usize,
    },
}

/// One token's true route at a layer, `1..DEPTHS` tokens ahead of the step a
/// shadow is reading: either a keyed row's depth in `Rows`, or the unkeyed
/// experts the step read.
pub(super) enum TrueRoute<'a> {
    Row { rows: &'a Rows, depth: u8 },
    Unkeyed { experts: &'a [usize] },
}

/// A logged read the shadows have yet to read.
struct Logged {
    read: RoutedRead,
    rows: Option<Arc<Rows>>,
    evidence: Evidence,
}

impl Logged {
    /// Its true route at row depth `row_depth` (0 the exact row, `d > 0` an
    /// accepted verify row of depth `d`); none where no such row was logged.
    fn true_route(&self, row_depth: u8) -> Option<TrueRoute<'_>> {
        match (row_depth, self.rows.as_deref()) {
            (0, Some(rows)) if rows.has_depth(0) => Some(TrueRoute::Row { rows, depth: 0 }),
            (0, _) => Some(TrueRoute::Unkeyed { experts: &self.read.experts }),
            (depth, Some(rows)) if rows.has_depth(depth) => Some(TrueRoute::Row { rows, depth }),
            _ => None,
        }
    }
}

/// A step of the log the shadows have yet to read: its sequence, its clock
/// position (`Tokens::ZERO` for prompt-only steps), its reads in the order
/// logged, and whether `Shadows::history`/`layers` have already calibrated it.
struct Behind {
    sequence: Step,
    clock: Tokens,
    reads: Vec<Logged>,
    calibrated: bool,
}

impl Behind {
    fn is_decode(&self) -> bool {
        self.reads.iter().any(|logged| logged.evidence == Evidence::Decode)
    }
}

/// Decode misses and emitted tokens counted in one epoch of a shadow's
/// bank-wide turnover.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Missed {
    misses: u64,
    tokens: f64,
}

impl horizon::Tally for Missed {
    fn is_empty(&self) -> bool {
        self.tokens == 0.0
    }
}

/// Observations of `Δ_j = U_real − U_shadow(j)` in one bank-wide epoch, with
/// squared sum for A9's standard error.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DeltaTally {
    sum: f64,
    sum_sq: f64,
    count: u64,
}

impl horizon::Tally for DeltaTally {
    fn is_empty(&self) -> bool {
        self.count == 0
    }
}

impl DeltaTally {
    fn add(&mut self, value: f64) {
        self.sum += value;
        self.sum_sq += value * value;
        self.count += 1;
    }

    fn mean(previous: &Self, current: &Self) -> f64 {
        let count = previous.count + current.count;
        assert!(count > 0, "mean of an empty delta tally");
        (previous.sum + current.sum) / count as f64
    }

    fn single_mean(&self) -> f64 {
        assert!(self.count > 0, "mean of an empty delta tally");
        self.sum / self.count as f64
    }

    /// Standard error of the mean (0 when fewer than 2 samples).
    fn stderr(&self) -> f64 {
        if self.count < 2 {
            return 0.0;
        }
        let n = self.count as f64;
        let mean = self.sum / n;
        let variance = ((self.sum_sq - n * mean * mean) / (n - 1.0)).max(0.0);
        (variance / n).sqrt()
    }
}

/// One depth's shadow state: its pools, its own per-group and bank-wide
/// turnovers (`horizon::Time`), its decode-miss window (`U_shadow`), and its
/// next unread step index in [`Shadows::log`].
struct DepthShadow {
    pools: Pools,
    time: horizon::Time,
    missed: horizon::Window<Missed>,
    cursor: usize,
}

impl DepthShadow {
    fn new(experts: &[usize], records: &[usize]) -> Self {
        Self::with_pools(Pools::new(experts, records))
    }

    fn with_pools(pools: Pools) -> Self {
        let tiers: Vec<Vec<u64>> = pools.records.iter().map(|&count| vec![count as u64]).collect();
        Self {
            pools,
            time: horizon::Time::new(&tiers, 2),
            missed: horizon::Window::new(0),
            cursor: 0,
        }
    }
}

/// An in-progress A9 re-entry measurement for a depth that resumed after being
/// frozen within the same physical [`RegimeEpoch`].
#[derive(Clone, Copy, Debug)]
struct PendingReentry {
    regime: RegimeEpoch,
    frozen: f64,
    age: Tokens,
    entered_epoch: u64,
    fresh: DeltaTally,
}

/// The shadows of the bank at every depth of foresight (`0..DEPTHS`), [`BEHIND`]
/// decode steps behind the log on true routes, plus each depth's real-vs-shadow
/// gap `Δ_j`. They read apart from the live ranking, under no lock of its, from
/// what it logged for them ([`Self::read_log`]).
pub(crate) struct Shadows {
    /// Active maximum decode depth (`1..=DEPTHS`), sizing per-depth shadow
    /// pools, delta trackers, and per-layer calibration rings to the load's
    /// actual decode width.
    max_depths: usize,
    /// True-route calibration per layer (`Calibration::new_shadow_with_depth`:
    /// route and sample ring only; no `fell` or `far` tables).
    layers: Vec<Calibration>,
    /// Measured exponential-decay half-life history selector for true routes.
    history: History,
    groups: Vec<usize>,
    /// The steps logged the shadows have yet to read, the latest still logging.
    log: VecDeque<Behind>,
    /// Per-depth shadow pools, turnovers, and `U_shadow` windows (`0..max_depths`).
    depths: Vec<DepthShadow>,
    /// Per-depth front-pass `Δ_j = U_real − U_shadow(j)` keyed to the physical
    /// [`RegimeEpoch`] it was measured in and rolling on the bank-wide epoch.
    /// Any physical regime transition makes prior-regime deltas inapplicable
    /// by construction.
    deltas: Vec<RegimeAged<DeltaTally>>,
    /// Single shared live front-pass delta `Δ_front = U_real − U_shadow(k)`
    /// across all front depths in the current physical [`RegimeEpoch`], mirror
    /// of [`Self::verify_delta`]: eliminates per-depth `n = 1` winner's-curse
    /// freezing where single-step noise at depth `k >= 1` locks out `Front(0)`.
    front_delta: RegimeWindow<DeltaTally>,
    /// Single shared live verify-pass per-row delta
    /// `Δ_verify = (missed_total / (1 + k)) − U_shadow(k)` across all verify
    /// depths in the current physical [`RegimeEpoch`]. Aggregating across every
    /// verify depth eliminates per-depth `n = 1` winner's-curse freezing while
    /// `U_shadow(k)` + `shadow_verify_misses` + live `Stands` capture the
    /// exact depth-dependent foresight, sharing, and rejection costs.
    verify_delta: RegimeWindow<DeltaTally>,
    /// Last applied epoch from `Telemetry`'s synchronous verify-delta
    /// invalidation on `plain_reprobe` improvement.
    verify_delta_epoch: u64,
    /// The `(regime, depth)` executed on the previous front [`Self::executed`]
    /// call, for within-regime A9 re-entry detection.
    last_executed: Option<(RegimeEpoch, usize)>,
    /// Pending and latest completed A9 re-entry comparison per front depth.
    pending_reentry: Vec<Option<PendingReentry>>,
    reentries: Vec<Option<Reentry>>,
    /// Fixed-size scratch buffers reused across layers/steps in `prepare_shadow`.
    scratch: ShadowScratch,
}

impl Shadows {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new(experts: &[usize], groups: &[usize], records: &[usize]) -> Self {
        Self::new_with_pools(experts, groups, &Pools::new(experts, records))
    }

    /// Construct [`Shadows`] seeded with the live ranking's current resident
    /// `pools` at full `DEPTHS`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn new_with_pools(experts: &[usize], groups: &[usize], pools: &Pools) -> Self {
        Self::new_with_pools_and_depth(experts, groups, pools, DEPTHS)
    }

    /// Construct [`Shadows`] seeded with the live ranking's current resident
    /// `pools`, sized to `max_depths` (`1..=DEPTHS`).
    pub(super) fn new_with_pools_and_depth(
        experts: &[usize],
        groups: &[usize],
        pools: &Pools,
        max_depths: usize,
    ) -> Self {
        assert_eq!(experts.len(), groups.len(), "each layer has a group");
        assert!(groups.iter().all(|&group| group < pools.records.len()), "group out of range");
        let max_depths = max_depths.clamp(1, DEPTHS);
        let max_experts = experts.iter().copied().max().unwrap_or(0);
        Self {
            max_depths,
            layers: experts
                .iter()
                .map(|&count| Calibration::new_shadow_with_depth(count, 1, 0, max_depths))
                .collect(),
            history: History::new(experts),
            groups: groups.to_vec(),
            log: VecDeque::new(),
            depths: (0..max_depths).map(|_| DepthShadow::with_pools(pools.clone())).collect(),
            deltas: (0..max_depths).map(|_| RegimeAged::new(RegimeEpoch::ZERO, 0)).collect(),
            front_delta: RegimeWindow::new(RegimeEpoch::ZERO, 0),
            verify_delta: RegimeWindow::new(RegimeEpoch::ZERO, 0),
            verify_delta_epoch: 0,
            last_executed: None,
            pending_reentry: vec![None; max_depths],
            reentries: vec![None; max_depths],
            scratch: ShadowScratch::new(max_experts, max_depths),
        }
    }

    /// Fixed memory charge of the shadows' calibration tables and history
    /// selector for `experts` layers (constant in run length, design §1 bar 2, §4).
    pub(super) fn calibration_bytes(experts: &[usize], max_depths: usize) -> u64 {
        let cal: u64 = experts
            .iter()
            .map(|&count| Calibration::new_shadow_with_depth(count, 1, 0, max_depths).bytes())
            .sum();
        cal + History::new(experts).bytes()
    }

    /// Read what the ranking logged since ([`ShadowFeed`]), in order.
    pub(crate) fn read_log(&mut self, fed: Vec<ShadowFeed>) {
        self.read_log_while(fed, || true);
    }

    /// Read what the ranking logged since ([`ShadowFeed`]), in order, stopping
    /// cooperatively between items or ready steps once `keep_going()` returns
    /// false (e.g. watcher shutdown).
    pub(crate) fn read_log_while(&mut self, fed: Vec<ShadowFeed>, keep_going: impl Fn() -> bool) {
        for item in fed {
            if !keep_going() {
                break;
            }
            match item {
                ShadowFeed::Read { read, rows, evidence, clock } => {
                    self.log_while(Logged { read, rows, evidence }, clock, &keep_going);
                }
                ShadowFeed::Resize { group, records } => self.resize(group, records),
            }
        }
    }

    /// A step that executed `(verifies, depth)` measured `real` misses a token
    /// (`U_real` for front passes, or per-row `missed_total / (1 + depth)` for
    /// verify passes): counts `real − U_shadow(depth)` into its regime-scoped
    /// window on `(regime, epoch)` at clock `now` (design §3.7, A9).
    pub(crate) fn executed(&mut self, verifies: bool, depth: usize, real: f64, regime: RegimeEpoch, epoch: u64, now: Tokens) {
        assert!(depth < DEPTHS, "depth {depth} past {DEPTHS}");
        assert!(real.is_finite() && real >= 0.0, "invalid real misses a token: {real}");
        if depth >= self.max_depths {
            return;
        }
        let Some(shadow) = self.shadow_misses(depth) else {
            return;
        };
        let diff = real - shadow;
        assert!(diff.is_finite(), "non-finite delta: {real} - {shadow}");

        if verifies {
            self.verify_delta.count(regime, epoch).add(diff);
            return;
        }

        // Detect within-regime front depth switch for A9 re-entry tracking.
        // Cross-regime switches discard stale pending re-entries rather than
        // comparing deltas across different tier/residency regimes.
        if let Some((prev_regime, prev_depth)) = self.last_executed {
            if prev_regime != regime {
                self.pending_reentry.fill(None);
            } else if prev_depth != depth {
                self.finalize_reentry(prev_depth);
                if let Some(((prev_t, cur_t), age)) = self.deltas[depth].read(regime, epoch, now) {
                    self.pending_reentry[depth] = Some(PendingReentry {
                        regime,
                        frozen: DeltaTally::mean(prev_t, cur_t),
                        age,
                        entered_epoch: epoch,
                        fresh: DeltaTally::default(),
                    });
                }
            }
        }
        self.last_executed = Some((regime, depth));

        // Discard any pending re-entry from an older regime, and finalize one
        // whose first epoch in the same regime has completed.
        if self.pending_reentry[depth].is_some_and(|pending| pending.regime != regime) {
            self.pending_reentry[depth] = None;
        } else if self.pending_reentry[depth].is_some_and(|pending| epoch > pending.entered_epoch) {
            self.finalize_reentry(depth);
        }

        if let Some(pending) = &mut self.pending_reentry[depth] {
            pending.fresh.add(diff);
        }
        self.front_delta.count(regime, epoch).add(diff);
        self.deltas[depth].count(regime, epoch, now).add(diff);
    }

    /// Single shared live front-pass delta `Δ_front` in physical `regime` at
    /// bank-wide `epoch`, eliminating per-depth `n = 1` winner's-curse freezing.
    pub(crate) fn live_front_delta(&mut self, regime: RegimeEpoch, epoch: u64) -> Option<f64> {
        self.front_delta
            .read(regime, epoch)
            .map(|(previous, current)| DeltaTally::mean(previous, current))
    }

    /// Every `(form, depth)`'s `(U_shadow, Δ, age)` (`0 = front`, `1 = verify`)
    /// at physical regime `regime`, bank-wide epoch `epoch`, and clock `now`;
    /// none at a depth whose shadow has measured no token yet (design §3.7, A9).
    /// Deltas measured in an earlier physical regime are returned as
    /// `Delta::Unmeasured` by construction. Verify depths share one live
    /// regime-scoped per-row delta (`verify_delta`) so no single depth can
    /// freeze out others via single-step noise.
    pub(crate) fn gaps(&mut self, regime: RegimeEpoch, epoch: u64, now: Tokens) -> [[Option<Gap>; DEPTHS]; 2] {
        let shadows: [Option<f64>; DEPTHS] = std::array::from_fn(|depth| self.shadow_misses(depth));
        let front = std::array::from_fn(|depth| {
            let shadow = shadows[depth]?;
            let delta = match self.deltas[depth].read(regime, epoch, now) {
                None => Delta::Unmeasured,
                Some(((previous, current), age)) => Delta::Measured {
                    regime,
                    delta: DeltaTally::mean(previous, current),
                    age,
                },
            };
            Some(Gap { shadow, delta })
        });
        let shared_verify = self.verify_delta.read(regime, epoch).map(|(previous, current)| Delta::Measured {
            regime,
            delta: DeltaTally::mean(previous, current),
            age: Tokens::ZERO,
        });
        let verify = std::array::from_fn(|depth| {
            let shadow = shadows[depth]?;
            Some(Gap { shadow, delta: shared_verify.unwrap_or(Delta::Unmeasured) })
        });
        [front, verify]
    }

    /// `U_shadow(k)` at each depth `k` of foresight: the true-route shadow's
    /// decode misses a token over its bank-wide turnover window, [`BEHIND`]
    /// steps behind the log; none before a decode step has been read.
    pub(crate) fn misses(&mut self) -> [Option<f64>; DEPTHS] {
        std::array::from_fn(|depth| self.shadow_misses(depth))
    }

    /// Completed A9 re-entry comparisons since the last take (design §8 A9).
    pub(crate) fn take_reentries(&mut self) -> Vec<Reentry> {
        self.reentries.iter_mut().filter_map(Option::take).collect()
    }

    /// Memory charge of the shadows' calibration tables, history selector,
    /// sample rings, and pools, constant in run length (design §1 bar 2, §3.4, §4).
    pub(super) fn bytes(&self) -> u64 {
        let calibration: u64 = self.layers.iter().map(Calibration::bytes).sum();
        let pools: u64 = self.depths.iter().map(|shadow| shadow.pools.bytes()).sum();
        std::mem::size_of::<Self>() as u64 + calibration + self.history.bytes() + pools + self.scratch.bytes()
    }

    fn finalize_reentry(&mut self, depth: usize) {
        if let Some(pending) = self.pending_reentry[depth].take() {
            if pending.fresh.count > 0 {
                self.reentries[depth] = Some(Reentry {
                    depth,
                    frozen: pending.frozen,
                    age: pending.age,
                    observed: pending.fresh.single_mean(),
                    stderr: pending.fresh.stderr(),
                    samples: pending.fresh.count,
                });
            }
        }
    }

    fn shadow_misses(&mut self, depth: usize) -> Option<f64> {
        let shadow = self.depths.get_mut(depth)?;
        let epoch = shadow.time.lock().bank_epoch();
        let (previous, current) = shadow.missed.read(epoch)?;
        let tokens = previous.tokens + current.tokens;
        assert!(tokens > 0.0, "non-empty missed window has {tokens} tokens");
        let rate = (previous.misses + current.misses) as f64 / tokens;
        assert!(rate.is_finite(), "non-finite shadow misses: {rate}");
        Some(rate)
    }

    fn resize(&mut self, group: usize, records: usize) {
        for shadow in &mut self.depths {
            shadow.pools.fit(group, records);
            shadow.time.lock().resized(group, Tier::COMPUTE, records as u64);
        }
        // Additive deltas `Δ = U_real − U_shadow` measured at the previous slot
        // count are invalid after a resize; clearing them returns unexecuted
        // depths to `Needed::Shadow(U_shadow(k))` priced at the new bank size.
        self.deltas = (0..self.max_depths).map(|_| RegimeAged::new(RegimeEpoch::ZERO, 0)).collect();
        self.front_delta = RegimeWindow::new(RegimeEpoch::ZERO, 0);
        self.verify_delta = RegimeWindow::new(RegimeEpoch::ZERO, 0);
        self.pending_reentry.fill(None);
        self.last_executed = None;
    }

    /// Last applied verify-delta invalidation epoch.
    pub(crate) fn verify_delta_epoch(&self) -> u64 {
        self.verify_delta_epoch
    }

    /// Reset stale `verify_delta` on a verify re-probe improvement and advance
    /// the applied epoch so older queued verify observations are ignored.
    pub(crate) fn reset_verify_delta(&mut self, epoch: u64) {
        if epoch > self.verify_delta_epoch {
            self.verify_delta = RegimeWindow::new(RegimeEpoch::ZERO, 0);
            self.verify_delta_epoch = epoch;
        }
    }

    /// Log `logged` as the ranking logged it, its step at `clock`: a read of a
    /// new step completes the one before, and every depth whose foresight is
    /// ready steps progressively while `keep_going()` remains true.
    fn log_while(&mut self, logged: Logged, clock: Tokens, keep_going: &impl Fn() -> bool) {
        let sequence = logged.read.sequence;
        let new_step = self.log.back().is_none_or(|step| step.sequence != sequence);
        if new_step {
            assert!(
                self.log.back().is_none_or(|step| step.sequence < sequence),
                "the ranking logs steps in order: {sequence} after {:?}",
                self.log.back().map(|step| step.sequence),
            );
            self.log.push_back(Behind {
                sequence,
                clock,
                reads: Vec::new(),
                calibrated: false,
            });
        }
        self.log.back_mut().expect("the step logging").reads.push(logged);
        if new_step {
            self.step_ready(keep_going);
        }
    }

    /// Advance every depth progressively by available foresight (`depth 0` needs
    /// `1` decode step ahead for `next_clock`, `depth d >= 1` needs `d`
    /// complete decode steps ahead for true routes `1..=d`), popping front
    /// entries from `self.log` once every depth has consumed them.
    fn step_ready(&mut self, keep_going: &impl Fn() -> bool) {
        let mut ready_depths = Vec::with_capacity(self.max_depths);
        while keep_going() {
            let Some(step_idx) = self.next_ready_group(&mut ready_depths) else {
                break;
            };
            self.step_at(step_idx, &ready_depths);
            while self.depths.iter().all(|shadow| shadow.cursor > 0) {
                self.log.pop_front();
                for shadow in &mut self.depths {
                    shadow.cursor -= 1;
                }
            }
        }
    }

    /// Find the lowest complete step index `idx < self.log.len() - 1` that has
    /// at least one depth at `cursor == idx` with enough foresight to step it,
    /// populating `ready_depths` with all such depths in ascending order.
    fn next_ready_group(&self, ready_depths: &mut Vec<usize>) -> Option<usize> {
        ready_depths.clear();
        if self.log.len() < 2 {
            return None;
        }
        let complete_len = self.log.len() - 1;
        // Depths maintain non-increasing cursors (`cursor[0] >= ... >= cursor[max_depths - 1]`),
        // so scanning from deepest to shallowest visits unique cursor positions ascending.
        let mut prev_idx: Option<usize> = None;
        for d in (0..self.max_depths).rev() {
            let idx = self.depths[d].cursor;
            if idx >= complete_len || prev_idx == Some(idx) {
                continue;
            }
            prev_idx = Some(idx);
            let step = &self.log[idx];
            if !step.is_decode() {
                for (depth, shadow) in self.depths.iter().enumerate() {
                    if shadow.cursor == idx {
                        ready_depths.push(depth);
                    }
                }
                if !ready_depths.is_empty() {
                    return Some(idx);
                }
                continue;
            }
            let complete_decode_ahead = self
                .log
                .iter()
                .skip(idx + 1)
                .take(complete_len - (idx + 1))
                .filter(|behind| behind.is_decode())
                .count();
            let any_decode_ahead =
                complete_decode_ahead > 0 || self.log.back().is_some_and(Behind::is_decode);
            for (depth, shadow) in self.depths.iter().enumerate() {
                if shadow.cursor != idx {
                    continue;
                }
                let ready = if depth == 0 {
                    any_decode_ahead
                } else {
                    complete_decode_ahead >= depth
                };
                if ready {
                    ready_depths.push(depth);
                }
            }
            if !ready_depths.is_empty() {
                return Some(idx);
            }
        }
        None
    }

    /// Step `self.log[step_idx]` for `ready_depths` on true routes, calibrating
    /// `self.history` and `self.layers` once on the first visit.
    fn step_at(&mut self, step_idx: usize, ready_depths: &[usize]) {
        let calibrate = !self.log[step_idx].calibrated;
        self.log[step_idx].calibrated = true;
        if !self.log[step_idx].is_decode() {
            self.step_prompt_at(step_idx, ready_depths, calibrate);
            for &depth in ready_depths {
                self.depths[depth].cursor += 1;
            }
            return;
        }

        let complete_len = self.log.len() - 1;
        let max_d = ready_depths.iter().copied().max().unwrap_or(0);
        let decode_indices: Vec<usize> = ((step_idx + 1)..self.log.len())
            .filter(|&index| self.log[index].is_decode())
            .collect();
        let step_clock = self.log[step_idx].clock;
        let step_sequence = self.log[step_idx].sequence;
        let next_clock = self.log[decode_indices[0]].clock;
        let emitted = next_clock.since(step_clock);
        assert!(
            emitted.whole() >= 1,
            "decode step {} emitted {emitted:?}, below one token",
            step_sequence,
        );

        let spans: Vec<(u64, u64, usize)> = if max_d > 0 {
            let mut clocks: Vec<(Tokens, usize)> = Vec::with_capacity(1 + decode_indices.len());
            clocks.push((step_clock, step_idx));
            for idx in decode_indices {
                clocks.push((self.log[idx].clock, idx));
            }
            (0..clocks.len())
                .map(|i| {
                    let first = clocks[i].0.whole();
                    let span = clocks
                        .get(i + 1)
                        .map_or(1, |&(next, _)| next.whole().saturating_sub(first).max(1));
                    (first, span, clocks[i].1)
                })
                .collect()
        } else {
            Vec::new()
        };
        let at = step_clock.whole();

        // Register the decode step on every stepped depth shadow's clock &
        // turnovers, and snapshot each stepped depth's (τ, ā) per group once
        // for the step (§3.2).
        let group_count = self.depths[0].pools.records.len();
        let mut step_params: Vec<Vec<(Horizon, f64)>> = Vec::with_capacity(ready_depths.len());
        for &depth in ready_depths {
            let shadow = &mut self.depths[depth];
            let mut times = shadow.time.lock();
            times.register(step_sequence, Advance::Known(emitted));
            let params = (0..group_count)
                .map(|group| {
                    if shadow.pools.records[group] == 0 {
                        (Horizon::Unbounded, 1.0)
                    } else {
                        let horizon = times
                            .horizon(group, Tier::COMPUTE, Reader::Move)
                            .expect("decode step registered");
                        let a_bar = times
                            .tokens_per_step(group)
                            .expect("decode step registered");
                        (horizon, a_bar)
                    }
                })
                .collect();
            step_params.push(params);
        }

        let mut step_misses = [0u64; DEPTHS];
        for logged in &self.log[step_idx].reads {
            let layer = logged.read.layer;
            let group = self.groups[layer];
            let cal_epoch = self.depths[0].time.lock().group_epoch(group);
            if calibrate {
                if logged.evidence == Evidence::Decode {
                    let cap = self.depths[0].pools.records[group];
                    let slots = if cap == 0 {
                        0
                    } else {
                        self.depths[0].pools.layer_held(layer).max(self.layers[layer].active()).min(cap)
                    };
                    if let Some(rows) = logged.rows.as_deref().filter(|r| r.verifies() && r.row_count() > 1) {
                        for row in 0..rows.row_count() {
                            let row_experts = rows.row_experts(row);
                            self.history.read_decode(layer, logged.read.sequence, &row_experts, slots);
                        }
                    } else {
                        self.history.read_decode(layer, logged.read.sequence, &logged.read.experts, slots);
                    }
                }
                self.layers[layer].read_shadow(
                    logged.read.sequence,
                    &logged.read.experts,
                    logged.rows.as_deref(),
                    logged.evidence,
                    cal_epoch,
                    &self.history,
                    layer,
                );
            }

            // True routes for tokens `at + 1 ..= at + max_d` at this layer.
            let truths: Vec<TrueRoute<'_>> = (1..=max_d)
                .map_while(|ahead| {
                    let token = at + ahead as u64;
                    let &(first, _, log_idx) = spans
                        .iter()
                        .find(|&&(first, span, _)| token >= first && token < first + span)?;
                    let row_depth = u8::try_from(token - first).expect("row depth fits u8");
                    let target = if log_idx == step_idx {
                        logged
                    } else if log_idx < complete_len {
                        self.log[log_idx].reads.iter().find(|r| r.read.layer == layer)?
                    } else {
                        return None;
                    };
                    target.true_route(row_depth)
                })
                .collect();

            let prepared = self.layers[layer].prepare_shadow(
                &mut self.scratch,
                &truths,
                ready_depths,
                cal_epoch,
                &self.history,
                layer,
            );
            for (slot, &depth) in ready_depths.iter().enumerate() {
                let shadow = &mut self.depths[depth];
                let (horizon, a_bar) = step_params[slot][group];
                let lacked = if shadow.pools.records[group] == 0 {
                    logged.read.experts.len() as u64
                } else {
                    shadow.pools.read(layer, group, &logged.read.experts, |expert| {
                        prepared.rank(expert, depth, horizon, a_bar)
                    })
                };
                if logged.evidence == Evidence::Decode {
                    if shadow.pools.records[group] > 0 && lacked > 0 {
                        let mut times = shadow.time.lock();
                        for _ in 0..lacked {
                            times.moved(group, Tier::COMPUTE);
                        }
                    }
                    step_misses[depth] += lacked;
                }
            }
        }

        for &depth in ready_depths {
            let shadow = &mut self.depths[depth];
            let epoch = shadow.time.lock().bank_epoch();
            let tally = shadow.missed.count(epoch);
            tally.misses += step_misses[depth];
            tally.tokens += emitted.get();
            shadow.cursor += 1;
        }
    }

    /// Feed a prompt-only step's reads to calibration (once) and warm the
    /// stepped depths' pools without advancing decode clocks, turnovers, or
    /// miss windows (§3.2, §4).
    fn step_prompt_at(&mut self, step_idx: usize, ready_depths: &[usize], calibrate: bool) {
        for logged in &self.log[step_idx].reads {
            let layer = logged.read.layer;
            let group = self.groups[layer];
            let cal_epoch = self.depths[0].time.lock().group_epoch(group);
            if calibrate {
                self.layers[layer].read_shadow(
                    logged.read.sequence,
                    &logged.read.experts,
                    logged.rows.as_deref(),
                    logged.evidence,
                    cal_epoch,
                    &self.history,
                    layer,
                );
            }
            let prepared = self.layers[layer].prepare_shadow(
                &mut self.scratch,
                &[],
                ready_depths,
                cal_epoch,
                &self.history,
                layer,
            );
            for &depth in ready_depths {
                let shadow = &mut self.depths[depth];
                if shadow.pools.records[group] == 0 {
                    continue;
                }
                let (horizon, a_bar) = {
                    let times = shadow.time.lock();
                    match times.horizon(group, Tier::COMPUTE, Reader::Move) {
                        Some(h) => (h, times.tokens_per_step(group).expect("ā exists wherever τ does")),
                        None => (Horizon::Unbounded, 1.0),
                    }
                };
                let _ = shadow.pools.read(layer, group, &logged.read.experts, |expert| {
                    prepared.rank(expert, depth, horizon, a_bar)
                });
            }
        }
    }
}
