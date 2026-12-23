//! The load's decode passes as measured ([`Passes`]): the one record of
//! what a pass takes, of which every decision priced by a pass's time
//! reads its own figure, and none keeps another.
//!
//! - **Read-ahead admission & miss stall** ([`Passes::read_admission`],
//!   `perchcore_cost_model::ReadAdmission`): the seconds a pass parked per
//!   file miss (falling back to plain-pass stall), the drive line, and
//!   whether the drive is the binding term, by which every read ahead is
//!   admitted (`ReadAdmission::break_even`) and the hint gate values what
//!   its reads save (`gate::HintGate`).
//! - **The terms** ([`Measured`], `perchcore_cost_model::Terms`): a pass's
//!   busy seconds on each resource, by how many front rows it ran a
//!   sequence (its depth): its resident compute (its time less what it
//!   parked on the drive and what its misses served on the CPU or over the
//!   link held it, [`Pass::served`]); the drive's (the reads its exact rows
//!   needed, read ahead or on demand, along the drive's line,
//!   `seismic_io::Line`); beside a host tier the link's (its reads in place
//!   and the moves beside it), the CPU site's and host memory's; and its
//!   whole time; the moves' share of each layer the route's lines carry
//!   ([`Passes::moves`]), and the shares of the time a promotion's copy is
//!   priced beside ([`Passes::beside`]).
//! - **The regime** ([`Measured`]): what the pass is decided on
//!   (`perchcore_cost_model::Regime`, the domain's `TwoRowPricing`): the
//!   resident compute at each depth, of front and verify passes alike (the
//!   same rows compute alike); each term's seconds a miss of the memory the
//!   GPU computes from holds it ([`Pass::missed`]); the reads ahead nothing
//!   used, by the depth of the row whose name led them, at the drive's
//!   seconds a read, over the front passes that ran that depth; the stall a
//!   miss held a plain pass; whether the latest pass verified; and the
//!   guesses' stand rates, read from their one owner
//!   (`interest::Stands`).
//! - **The routes** ([`Routed`], [`Measured::routes`]): how a sequence's
//!   consecutive tokens share experts (the experts each lag's token adds to
//!   those of the tokens between) and the share of its picks the bank
//!   held, which price a depth the window holds no pass of
//!   (`perchcore_cost_model::FrontRoutes`).
//!
//! Every figure is a mean over the decode passes of the bank-wide turnover's
//! window (`horizon::Window` on `horizon::Times::bank_epoch`): a pass's
//! terms price every group's reads, so they roll on the bank-wide turnover
//! rather than any single group's.

use super::telemetry::FRONT_DEPTHS;
use crate::experts::horizon::{self, RegimeEpoch, RegimeWindow, Time};
use crate::experts::interest::{Form, Stands};
use perchcore_cost_model::{PathAdmission, ReadLine, Terms};
use std::ops::AddAssign;

/// One decode pass as timed: its launch's rows, its depth (the guessed rows
/// it ran a sequence, front or acceptable, 0 of a pass of none), whether
/// they were verify rows (`verifies`), its seconds, the seconds it
/// parked on its misses, its file misses, its exact rows' misses of the
/// memory the GPU computes from (`missed`: its file and host tier misses,
/// and on unified memory the reads ahead they used, which landed there),
/// the drive's reads they needed (`reads`: its file misses and the reads
/// ahead they used), the reads ahead its step spent that nothing used, by
/// the depth of the row whose name led them, those front and exact rows
/// led at index 0 and those verify rows led at 1 (`unused`, issued less
/// cancelled and used, so a step may show some below zero), its busy
/// seconds on every path and in-place tier, what its misses served on the
/// CPU or over the link held it past its hits (`served`), and what its
/// exact rows' routes showed. The paths and tiers: the drive's seconds of the reads its exact
/// rows needed; the link's of its reads in place and the moves beside them
/// (`link`), of which the moves' (`moved`, of `moved_records` records); the
/// CPU site's requests' (`cpu`); and host memory's reads and landings
/// (`memory`). None but the drive's on unified memory.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Pass {
    pub rows: u32,
    pub depth: usize,
    pub verifies: bool,
    pub seconds: f64,
    pub parked: f64,
    pub misses: f64,
    pub missed: f64,
    pub reads: f64,
    pub unused: [[f64; DEPTHS]; 2],
    pub drive: f64,
    pub link: f64,
    pub moved: f64,
    pub moved_records: f64,
    /// Opportunistic link staging busy seconds and record count, tracked
    /// separately from permanent `moved` (promotions/write-backs) so
    /// `POLICY_LINK_BUSY_NS` and promotion earning are never polluted.
    pub staged_link: f64,
    pub staged_records: f64,
    pub cpu: f64,
    pub memory: f64,
    pub served: f64,
    pub routed: Routed,
}

/// The lags a sequence's routes are measured at: one to the most front
/// rows a pass runs it.
pub(super) const LAGS: usize = DEPTHS - 1;

/// What a pass's exact rows' routes showed, summed over its streamed
/// layers: at each lag `j` (index `j − 1`), the experts its token chose
/// that none of its sequence's `j` tokens before chose (`fresh`), over the
/// layers whose tokens that far back were seen (`layers`); and its picks,
/// and those the bank held (resident or tier-held, every choice but a file
/// miss). A pass of several sequences' exact rows, which are not one
/// sequence's tokens, shows none.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Routed {
    pub fresh: [f64; LAGS],
    pub layers: [f64; LAGS],
    pub picks: f64,
    pub held: f64,
}

impl Routed {
    /// `self + routed`.
    fn add(&mut self, routed: &Routed) {
        for lag in 0..LAGS {
            self.fresh[lag] += routed.fresh[lag];
            self.layers[lag] += routed.layers[lag];
        }
        self.picks += routed.picks;
        self.held += routed.held;
    }
}

/// Sums of passes, field by field: a window's, and the verify passes among
/// them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sums {
    passes: f64,
    verifying: f64,
    by_depth: [[f64; DEPTHS]; 2],
    pass: Pass,
}

impl Pass {
    /// `self + pass`, of every summed field (a sum's rows, depth and form
    /// are none of a sum).
    fn add(&mut self, pass: &Pass) {
        self.seconds += pass.seconds;
        self.parked += pass.parked;
        self.misses += pass.misses;
        self.missed += pass.missed;
        self.reads += pass.reads;
        for (sum, unused) in self.unused.iter_mut().flatten().zip(pass.unused.iter().flatten()) {
            *sum += unused;
        }
        self.drive += pass.drive;
        self.link += pass.link;
        self.moved += pass.moved;
        self.moved_records += pass.moved_records;
        self.staged_link += pass.staged_link;
        self.staged_records += pass.staged_records;
        self.cpu += pass.cpu;
        self.memory += pass.memory;
        self.served += pass.served;
        self.routed.add(&pass.routed);
    }
}

impl Sums {
    /// One pass's.
    fn of(pass: &Pass) -> Self {
        let mut by_depth = [[0.; DEPTHS]; 2];
        by_depth[usize::from(pass.verifies)][pass.depth] = 1.;
        Self { passes: 1., verifying: f64::from(u8::from(pass.verifies)), by_depth, pass: Pass { rows: 0, depth: 0, verifies: false, ..*pass } }
    }

    /// `self + sums`.
    fn add(&mut self, sums: &Sums) {
        self.passes += sums.passes;
        self.verifying += sums.verifying;
        for (sum, other) in self.by_depth.iter_mut().flatten().zip(sums.by_depth.iter().flatten()) {
            *sum += other;
        }
        self.pass.add(&sums.pass);
    }

    /// The sum of a window's two tallies.
    fn over((previous, current): (&Sums, &Sums)) -> Self {
        let mut sum = *previous;
        sum += *current;
        sum
    }

    /// A pass's mean terms ([`Terms`]): its resident compute its time less
    /// what it parked and what its misses' service held it, every path's
    /// and tier's its busy seconds; none of no pass.
    fn terms(&self) -> Option<Terms> {
        let sum = &self.pass;
        assert!(
            sum.seconds + 1e-9 >= sum.parked,
            "parked time ({}) cannot exceed wall step time ({})",
            sum.parked,
            sum.seconds
        );
        let compute = ((sum.seconds - sum.parked).max(0.) - sum.served).max(0.);
        let terms = Terms { compute, drive: sum.drive, link: sum.link, cpu: sum.cpu, memory: sum.memory };
        (self.passes > 0.).then(|| terms.over(self.passes))
    }
}

impl horizon::Tally for Sums {
    fn is_empty(&self) -> bool {
        self.passes == 0.
    }
}

/// The depths a pass runs at: none to the most front rows the decode form
/// holds past an exact row.
pub(crate) const DEPTHS: usize = perchcore_kernels::constants::VERIFY_ROWS as usize;

/// Minimum number of verify pass samples at a depth before empirical verify
/// compute overrides the `LaunchPrices`-scaled front/plain prior. Prevents a
/// single cold first-ever `Verify(1)` pass from permanently poisoning verify
/// pricing across all depths.
pub(crate) const MIN_VERIFY_SAMPLES: u64 = 2;

/// Initial number of consecutive plain decode passes (`depth == 0, !verifies`)
/// before `TwoRowPricing` re-probes `Verify(1)` once verify has been proven
/// (`verify_samples.sum() >= MIN_VERIFY_SAMPLES`). Strictly exceeds Trigger A's
/// `RUNTIME_YIELD_PLAIN_STREAK` (32) so genuinely slow drafting yields cleanly
/// before re-probing, backing off exponentially (`64 -> 128 -> 256`) up to
/// [`MAX_REPROBE_INTERVAL`].
pub(crate) const PLAIN_REPROBE_INTERVAL: u64 = 64;

/// Prompt plain-streak re-probe cadence (without backoff) while total verify
/// samples in the current physical regime are still below [`MIN_VERIFY_SAMPLES`],
/// so an untested or single-sample verify pass is proven promptly instead of
/// waiting for [`PLAIN_REPROBE_INTERVAL`].
pub(crate) const UNPROVEN_PLAIN_REPROBE_INTERVAL: u64 = 4;

/// Initial number of consecutive verify passes before `TwoRowPricing`
/// re-measures plain decode (`BuiltForm::Plain`) to refresh a stale or
/// noisy `T(0)` baseline (especially on whole banks where `bank_epoch` never
/// advances). Confirmed-accurate baselines back off exponentially up to
/// [`MAX_REPROBE_INTERVAL`].
pub(crate) const VERIFY_REPROBE_INTERVAL: u64 = 32;

/// Maximum exponential backoff shift (`<< 4`, capped by [`MAX_REPROBE_INTERVAL`]).
const MAX_REPROBE_BACKOFF: u32 = 4;

/// Maximum backed-off re-probe interval in consecutive passes.
pub(crate) const MAX_REPROBE_INTERVAL: u64 = 256;

/// Minimum relative compute improvement (`< 0.90 × old`) required for a
/// re-probe to discard stale samples as a cleared cold/transient spike rather
/// than steady-state noise.
const REPROBE_IMPROVE_RATIO: f64 = 0.90;

impl AddAssign for Sums {
    fn add_assign(&mut self, other: Self) {
        self.add(&other);
    }
}

/// The decode passes timed over the bank-wide turnover's window, their
/// sums overall and by `(form, depth)`, and the latest pass — all keyed to
/// the physical [`RegimeEpoch`] they were measured in so stale prices from a
/// prior tier/residency regime are inapplicable by construction.
pub(super) struct Passes {
    time: Time,
    latest: Option<(RegimeEpoch, Pass)>,
    plain_streak: u64,
    plain_reprobe_backoff: u32,
    verify_streak: u64,
    verify_reprobe_backoff: u32,
    /// True after Pass 1 (unpipelined transition) of a 2-pass plain re-probe
    /// from a sustained verify streak: Pass 2 runs pipelined behind Pass 1 and
    /// measures true steady-state pipelined `T(0)`.
    verify_reprobe_active: bool,
    all: RegimeWindow<Sums>,
    sums: [Box<[RegimeWindow<Sums>]>; 2],
}

impl std::fmt::Debug for Passes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Passes").field("latest", &self.latest).finish_non_exhaustive()
    }
}

/// What the regime's pass is decided on (`perchcore_cost_model::Regime`),
/// as the decode passes of the latest turnover measured it: the streamed
/// layer count (`layers`), the latest's depth (`depth`,
/// the depth in effect) and whether it verified (`verifying`, after which
/// the next pass's chain is drafted to its own depth); a pass's mean terms
/// among the passes of each depth, front and verify alike
/// (`terms[k]`, none where the window holds no such pass), of which the
/// regime reads the resident compute; every term besides the GPU's over the
/// window (`paths`, none before a miss is counted): its seconds a miss
/// ([`Pass::missed`]), and on the drive's, the first, the seconds of a
/// pass's reads ahead nothing used that rows of each depth led, at its
/// seconds a read, of each form apart: a front pass's, its front and exact
/// rows' over the front passes that ran that depth, and a verify pass's,
/// its verify rows' lookahead hints' over the verify passes that ran it
/// (none where none did; their routes are the pass's own reads, counted in
/// `needed`); the seconds a miss held a plain pass past its compute, parked or
/// served (`stall`, none where no plain pass missed); the ranking's misses
/// a token emitted at each depth of foresight (`needed`, `Reuse::shadows`);
/// a front pass's first row's stand rate (`stand`, none unjudged, which
/// the regime prices at its bound 1); a verify pass's rows' stand rates, at
/// index `i − 1` row `i`'s given the rows before it stood (`accepts`, none
/// at a depth unjudged), each read from their one owner
/// (`interest::Stands`); and its routes: each lag's fresh experts, a layer's
/// mean (`fresh`, none where no pass saw a sequence's tokens that far
/// back), and the share of picks the bank held (`held`, none of no pick).
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    pub layers: usize,
    pub depth: usize,
    pub verifying: bool,
    pub terms: [Option<Terms>; DEPTHS],
    pub verify_terms: [Option<Terms>; DEPTHS],
    pub verify_samples: [u64; DEPTHS],
    pub plain_streak: u64,
    pub plain_reprobe_interval: u64,
    pub verify_streak: u64,
    pub verify_reprobe_interval: u64,
    pub verify_reprobe_active: bool,
    pub paths: Option<Vec<perchcore_cost_model::PathTerm>>,
    pub stall: Option<f64>,
    pub front_stall: [Option<f64>; FRONT_DEPTHS],
    pub verify_stall: [Option<f64>; FRONT_DEPTHS],
    pub needed: [[Option<perchcore_cost_model::Needed>; DEPTHS]; 2],
    pub stand: Option<f64>,
    pub accepts: [Option<f64>; FRONT_DEPTHS],
    pub fresh: [Option<f64>; LAGS],
    pub held: Option<f64>,
}

impl Measured {
    /// Whether a sustained plain streak has reached its current backed-off
    /// interval and should re-probe `Verify(1)`.
    pub fn plain_reprobe_due(&self) -> bool {
        self.plain_reprobe_interval > 0 && self.plain_streak >= self.plain_reprobe_interval
    }

    /// Whether a sustained verify streak has reached its current backed-off
    /// interval and should re-measure plain decode (`T(0)`).
    pub fn verify_reprobe_due(&self) -> bool {
        self.verify_reprobe_interval > 0 && self.verify_streak >= self.verify_reprobe_interval
    }

    /// Mean terms for `(verify, depth)`: verify passes use their own form's
    /// measurements once proven (`>= MIN_VERIFY_SAMPLES`) and otherwise
    /// extrapolate from front/plain passes so a single cold first-ever
    /// `Verify(1)` pass cannot permanently poison verify pricing.
    pub fn terms_for(&self, verify: bool, depth: usize) -> Option<Terms> {
        match verify {
            false => self.terms[depth],
            true => {
                if self.verify_samples[depth] >= MIN_VERIFY_SAMPLES {
                    self.verify_terms[depth].or(self.terms[depth])
                } else {
                    self.terms[depth].or_else(|| {
                        (!self.terms.iter().any(Option::is_some))
                            .then_some(self.verify_terms[depth])
                            .flatten()
                    })
                }
            }
        }
    }

    /// The routes a front pass reads its experts by
    /// (`perchcore_cost_model::FrontRoutes`): the fresh experts of each lag
    /// up to the first unmeasured one, beyond which routing is taken as
    /// independent, and the held share.
    pub fn routes(&self) -> perchcore_cost_model::FrontRoutes {
        perchcore_cost_model::FrontRoutes { fresh: self.fresh.iter().map_while(|fresh| *fresh).collect(), held: self.held }
    }
}

impl Passes {
    /// None timed, rolling on `time`'s physical regime and bank-wide turnover epochs.
    pub fn new(time: Time) -> Self {
        let (regime, epoch) = {
            let times = time.lock();
            (times.regime_epoch(), times.bank_epoch())
        };
        Self {
            time,
            latest: None,
            plain_streak: 0,
            plain_reprobe_backoff: 0,
            verify_streak: 0,
            verify_reprobe_backoff: 0,
            verify_reprobe_active: false,
            all: RegimeWindow::new(regime, epoch),
            sums: std::array::from_fn(|_| (0..DEPTHS).map(|_| RegimeWindow::new(regime, epoch)).collect()),
        }
    }

    fn total_verify_samples(&mut self, regime: RegimeEpoch, epoch: u64) -> u64 {
        (0..DEPTHS)
            .map(|depth| self.depth(true, depth, regime, epoch).passes as u64)
            .sum()
    }

    fn plain_reprobe_interval(&mut self, regime: RegimeEpoch, epoch: u64) -> u64 {
        if self.total_verify_samples(regime, epoch) < MIN_VERIFY_SAMPLES {
            UNPROVEN_PLAIN_REPROBE_INTERVAL
        } else {
            (PLAIN_REPROBE_INTERVAL << self.plain_reprobe_backoff.min(MAX_REPROBE_BACKOFF))
                .min(MAX_REPROBE_INTERVAL)
        }
    }

    fn verify_reprobe_interval(&self) -> u64 {
        (VERIFY_REPROBE_INTERVAL << self.verify_reprobe_backoff.min(MAX_REPROBE_BACKOFF))
            .min(MAX_REPROBE_INTERVAL)
    }

    fn regime_and_epoch(&self) -> (RegimeEpoch, u64) {
        let times = self.time.lock();
        (times.regime_epoch(), times.bank_epoch())
    }

    /// A decode pass was timed: counted into the bank-wide window overall
    /// and for its `(form, depth)` under the current physical regime.
    ///
    /// Returns `true` when a verify re-probe after a plain streak genuinely
    /// improved over the prior verify window and cleared `sums[1][pass.depth]`,
    /// signaling `Telemetry` to synchronously invalidate stale
    /// `Shadows::verify_delta`.
    pub fn timed(&mut self, pass: Pass) -> bool {
        assert!(pass.depth < DEPTHS, "a pass of depth {} past the decode form's rows", pass.depth);
        let (regime, epoch) = self.regime_and_epoch();
        if self.latest.is_some_and(|(prev_regime, _)| prev_regime != regime) {
            self.plain_streak = 0;
            self.plain_reprobe_backoff = 0;
            self.verify_streak = 0;
            self.verify_reprobe_backoff = 0;
            self.verify_reprobe_active = false;
        }
        let one = Sums::of(&pass);
        let new_compute = one.terms().map(|terms| terms.compute);
        let mut record_depth = true;
        let mut cleared_verify = false;
        if pass.verifies {
            self.verify_reprobe_active = false;
            let was_proven = self.total_verify_samples(regime, epoch) >= MIN_VERIFY_SAMPLES;
            let plain_interval = if was_proven {
                (PLAIN_REPROBE_INTERVAL << self.plain_reprobe_backoff.min(MAX_REPROBE_BACKOFF))
                    .min(MAX_REPROBE_INTERVAL)
            } else {
                UNPROVEN_PLAIN_REPROBE_INTERVAL
            };
            if self.plain_streak >= plain_interval {
                // Verify re-probe after a plain streak: only clear the re-probed
                // depth's verify window when compute, misses, or exposed stall
                // genuinely improved beyond noise (preserving proven deeper
                // verify depths like `sums[1][6]`); otherwise keep proven verify
                // windows intact and back off exponentially once proven.
                let old_sums = self.depth(true, pass.depth, regime, epoch);
                let old_compute = old_sums.terms().map(|terms| terms.compute);
                let compute_improved = match (new_compute, old_compute) {
                    (Some(new), Some(old)) => new < old * REPROBE_IMPROVE_RATIO,
                    (_, None) => true,
                    (None, Some(_)) => false,
                };
                let old_missed = (old_sums.passes > 0.0).then(|| old_sums.pass.missed / old_sums.passes);
                let new_missed = (one.passes > 0.0).then(|| one.pass.missed / one.passes);
                let missed_improved = match (new_missed, old_missed) {
                    (Some(new), Some(old)) if old > 0.0 => new < old * REPROBE_IMPROVE_RATIO,
                    _ => false,
                };
                let old_stall = (old_sums.pass.missed > 0.0).then(|| old_sums.pass.parked / old_sums.pass.missed);
                let new_stall = (one.pass.missed > 0.0).then(|| one.pass.parked / one.pass.missed);
                let stall_improved = match (new_stall, old_stall) {
                    (Some(new), Some(old)) if old > 0.0 => new < old * REPROBE_IMPROVE_RATIO,
                    _ => false,
                };
                if compute_improved || missed_improved || stall_improved {
                    self.sums[1][pass.depth] = RegimeWindow::new(regime, epoch);
                    self.plain_reprobe_backoff = 0;
                    cleared_verify = true;
                } else if was_proven {
                    self.plain_reprobe_backoff = self.plain_reprobe_backoff.saturating_add(1).min(MAX_REPROBE_BACKOFF);
                }
            } else if self.plain_streak == 0 {
                // Sustained verify (not a re-probe from plain): reset plain-side backoff.
                self.plain_reprobe_backoff = 0;
            }
            self.plain_streak = 0;
            self.verify_streak = self.verify_streak.saturating_add(1);
        } else if pass.depth == 0 {
            let verify_interval = self.verify_reprobe_interval();
            if self.verify_streak >= verify_interval {
                // Pass 1 of a 2-pass plain re-probe after a sustained verify
                // streak: this transition pass runs unpipelined out of Verify,
                // so skip recording its inflated unpipelined duration into
                // `sums[0][0]` and wait for Pass 2 (pipelined behind Pass 1) to
                // measure steady-state `T(0)`.
                self.verify_reprobe_active = true;
                record_depth = false;
            } else if self.verify_reprobe_active {
                // Pass 2 (pipelined) of the plain re-probe: replace a
                // stale/poisoned `T(0)` baseline when plain compute or
                // per-pass misses genuinely improved beyond noise; otherwise
                // accumulate and back off exponentially so genuinely fast
                // verify / front passes pay near-zero overhead.
                self.verify_reprobe_active = false;
                let old_sums = self.depth(false, 0, regime, epoch);
                let old_compute = old_sums.terms().map(|terms| terms.compute);
                let compute_improved = match (new_compute, old_compute) {
                    (Some(new), Some(old)) => new < old * REPROBE_IMPROVE_RATIO,
                    (_, None) => true,
                    (None, Some(_)) => false,
                };
                let old_missed = (old_sums.passes > 0.0).then(|| old_sums.pass.missed / old_sums.passes);
                let new_missed = (one.passes > 0.0).then(|| one.pass.missed / one.passes);
                let missed_improved = match (new_missed, old_missed) {
                    (Some(new), Some(old)) if old > 0.0 => new < old * REPROBE_IMPROVE_RATIO,
                    _ => false,
                };
                if compute_improved || missed_improved {
                    self.sums[0][0] = RegimeWindow::new(regime, epoch);
                    self.verify_reprobe_backoff = 0;
                } else {
                    self.verify_reprobe_backoff = self.verify_reprobe_backoff.saturating_add(1).min(MAX_REPROBE_BACKOFF);
                }
            } else if self.verify_streak == 0 {
                // Sustained plain (not a re-probe from verify): reset verify-side backoff.
                self.verify_reprobe_backoff = 0;
            }
            self.verify_streak = 0;
            self.plain_streak = self.plain_streak.saturating_add(1);
        } else {
            // Sustained `Form::Front(k >= 1)` passes also advance `verify_streak`
            // so a poisoned cold-start `Plain(0)` baseline cannot permanently
            // trap decode in multi-row front passes.
            self.plain_streak = 0;
            self.verify_reprobe_active = false;
            self.verify_streak = self.verify_streak.saturating_add(1);
        }
        *self.all.count(regime, epoch) += one;
        if record_depth {
            *self.sums[usize::from(pass.verifies)][pass.depth].count(regime, epoch) += one;
        }
        self.latest = Some((regime, pass));
        cleared_verify
    }

    /// One `(form, depth)`'s sums over its window within `regime` (keeping its
    /// last measured epoch while unrun in the same regime, and returning empty
    /// if `regime` has advanced).
    fn depth(&mut self, verify: bool, depth: usize, regime: RegimeEpoch, epoch: u64) -> Sums {
        self.sums[usize::from(verify)][depth].read(regime, epoch).map(Sums::over).unwrap_or_default()
    }

    /// Every pass of the bank-wide window in the current regime, together.
    fn all(&mut self) -> Sums {
        let (regime, epoch) = self.regime_and_epoch();
        self.all.read(regime, epoch).map(Sums::over).unwrap_or_default()
    }

    /// The mean terms a pass over the window ([`Terms`]) and the drive's
    /// seconds a read its exact rows needed: what a write-back into the
    /// host tier is priced on (`directory::WriteBack`). None before a pass
    /// that read is timed in the current regime.
    /// The mean terms a pass over the window ([`Terms`]), the drive's
    /// seconds a read its exact rows needed, and the exposed synchronous
    /// stall per demand miss (`parked / misses`, `0.0` when no misses parked):
    /// what a write-back into the host tier is priced on (`directory::WriteBack`).
    /// None before a pass that read is timed in the current regime.
    pub fn terms(&mut self) -> Option<(Terms, f64, f64)> {
        let all = self.all();
        let terms = all.terms()?;
        let demand_stall = if all.pass.misses > 0. { all.pass.parked / all.pass.misses } else { 0. };
        (all.pass.reads > 0.).then(|| (terms, all.pass.drive / all.pass.reads, demand_stall))
    }

    /// Per-pass cost terms whenever at least one decode pass has been timed
    /// (including 100%-RAM `tier_complete` loads where `all.pass.reads == 0`).
    pub fn pass_terms(&mut self) -> Option<Terms> {
        self.all().terms()
    }

    /// What a Drive-path read ahead is admitted by over the window
    /// ([`PathAdmission`]), given the drive's measured read line (`drive_line`).
    pub fn read_admission(&mut self, drive_line: Option<ReadLine>) -> PathAdmission {
        let (regime, epoch) = self.regime_and_epoch();
        let all = self.all.read(regime, epoch).map(Sums::over).unwrap_or_default();
        let plain = self.depth(false, 0, regime, epoch).pass;
        let terms = all.terms().unwrap_or_default();
        let demand_stall = (all.pass.misses > 0.).then(|| all.pass.parked / all.pass.misses);
        let plain_stall = (plain.missed > 0.).then(|| plain.parked / plain.missed);
        PathAdmission::drive(terms, drive_line, demand_stall, plain_stall)
    }

    /// What a Link-path opportunistic staging move is admitted by over the
    /// window ([`PathAdmission`]), given the copy engine's measured transfer
    /// line (`link_line`).
    pub fn link_admission(&mut self, link_line: Option<ReadLine>) -> PathAdmission {
        let (regime, epoch) = self.regime_and_epoch();
        let all = self.all.read(regime, epoch).map(Sums::over).unwrap_or_default();
        let plain = self.depth(false, 0, regime, epoch).pass;
        let terms = all.terms().unwrap_or_default();
        let demand_stall = (all.pass.missed > 0.).then(|| all.pass.served / all.pass.missed);
        let plain_stall = (plain.missed > 0.).then(|| plain.served / plain.missed);
        PathAdmission::link(terms, link_line, demand_stall, plain_stall)
    }

    /// The latest pass's rows, and a pass's mean time over the window: what
    /// a break of the pipeline of queued steps costs at most. None before a
    /// pass is timed in the current regime.
    pub fn latest(&mut self) -> Option<(u32, f64)> {
        let (regime, epoch) = self.regime_and_epoch();
        let latest = self.latest.filter(|(r, _)| *r == regime).map(|(_, pass)| pass)?;
        let all = self.all.read(regime, epoch).map(Sums::over).unwrap_or_default();
        (all.passes > 0.).then(|| (latest.rows, all.pass.seconds / all.passes))
    }

    /// The permanent promotion/write-back moves beside a decode step over the
    /// window: the seconds they held the link and the records they read; none
    /// before a pass is timed. Excludes opportunistic `staged_link` so
    /// `POLICY_LINK_BUSY_NS` is never polluted.
    pub fn moves(&mut self) -> Option<(f64, f64)> {
        let all = self.all();
        (all.passes > 0.).then(|| (all.pass.moved / all.passes, all.pass.moved_records / all.passes))
    }

    /// The shares of the decode's time over the window a promotion's copy
    /// is priced beside (`assessment::Beside`): the CPU site's reading host
    /// memory, and the link's reads in place; none of either before a pass
    /// is timed.
    pub fn beside(&mut self) -> crate::assessment::Beside {
        let Pass { seconds, link, moved, staged_link, cpu, .. } = self.all().pass;
        match seconds > 0. {
            true => crate::assessment::Beside {
                cpu: (cpu / seconds).clamp(0., 1.),
                link: ((link - moved - staged_link) / seconds).clamp(0., 1.),
            },
            false => crate::assessment::Beside::default(),
        }
    }

    /// What the regime is decided on ([`Measured`]), beside the streamed layer
    /// count (`layers`), the ranking's misses at each depth of foresight
    /// (`needed`), and the guesses' stand rates as their one owner (`stands`)
    /// holds them: the first front row's and a verify pass's rows'; none before
    /// a pass is timed.
    pub fn measured(&mut self, layers: usize, needed: [[Option<perchcore_cost_model::Needed>; DEPTHS]; 2], stands: &Stands) -> Option<Measured> {
        let (regime, epoch) = self.regime_and_epoch();
        let latest = self.latest.filter(|(r, _)| *r == regime).map(|(_, pass)| pass)?;
        let all = self.all.read(regime, epoch).map(Sums::over)?;
        let routed = all.pass.routed;
        // Each depth's unused reads ahead per pass of each form that ran that
        // depth: exact-row lookahead hints (`depth == 0`, `Basis::Hint`,
        // always stored under `unused[0][0]`) run on ALL passes (both front
        // and verify), so their waste is divided by `all.passes` and shared by
        // both forms; deeper rows (`depth >= 1`) are divided by the passes of
        // their own form that ran that depth (`AheadUse`). Each of the 4
        // resources (`drive`, `link`, `cpu`, `memory`) attributes wasted reads
        // proportionally via its own per-read cost (`seconds / all.pass.reads`
        // when `all.pass.reads > 0.`).
        let unused_per_pass = |verify: bool| {
            let form = usize::from(verify);
            (0..DEPTHS)
                .map(|depth| {
                    if depth == 0 {
                        (all.passes > 0.).then(|| all.pass.unused[0][0] / all.passes)
                    } else {
                        let passes: f64 = all.by_depth[form][depth..DEPTHS].iter().sum();
                        (passes > 0.).then(|| all.pass.unused[form][depth] / passes)
                    }
                })
                .collect::<Vec<_>>()
        };
        let unused_front = unused_per_pass(false);
        let unused_verify = unused_per_pass(true);
        let paths = (all.pass.missed > 0.).then(|| {
            let terms = Terms { compute: 0., drive: all.pass.drive, link: all.pass.link, cpu: all.pass.cpu, memory: all.pass.memory };
            let scale = |unused: &[Option<f64>], per_read: f64| unused.iter().map(|count| count.map(|n| n * per_read)).collect();
            let path = |seconds: f64| {
                let per_read = if all.pass.reads > 0. { seconds / all.pass.reads } else { 0. };
                perchcore_cost_model::PathTerm {
                    seconds: seconds / all.pass.missed,
                    wasted: perchcore_cost_model::Waste {
                        front: scale(&unused_front, per_read),
                        verify: scale(&unused_verify, per_read),
                    },
                }
            };
            terms.each_path().into_iter().map(path).collect()
        });
        let plain = self.depth(false, 0, regime, epoch).pass;
        let front_terms: [Option<Terms>; DEPTHS] =
            std::array::from_fn(|depth| self.depth(false, depth, regime, epoch).terms());
        let verify_sums: [Sums; DEPTHS] =
            std::array::from_fn(|depth| self.depth(true, depth, regime, epoch));
        let verify_terms: [Option<Terms>; DEPTHS] =
            std::array::from_fn(|depth| verify_sums[depth].terms());
        let verify_samples: [u64; DEPTHS] =
            std::array::from_fn(|depth| verify_sums[depth].passes as u64);
        let has_front = front_terms.iter().any(Option::is_some);
        let terms = std::array::from_fn(|depth| {
            front_terms[depth].or_else(|| {
                (!has_front || verify_samples[depth] >= MIN_VERIFY_SAMPLES)
                    .then_some(verify_terms[depth])
                    .flatten()
            })
        });
        let plain_reprobe_interval = self.plain_reprobe_interval(regime, epoch);
        Some(Measured {
            layers,
            depth: latest.depth,
            verifying: latest.verifies,
            terms,
            verify_terms,
            verify_samples,
            plain_streak: self.plain_streak,
            plain_reprobe_interval,
            verify_streak: self.verify_streak,
            verify_reprobe_interval: self.verify_reprobe_interval(),
            verify_reprobe_active: self.verify_reprobe_active,
            paths,
            stall: (plain.missed > 0.).then(|| plain.parked / plain.missed),
            front_stall: std::array::from_fn(|idx| {
                let pass = self.depth(false, idx + 1, regime, epoch).pass;
                (pass.missed > 0.).then(|| pass.parked / pass.missed)
            }),
            verify_stall: std::array::from_fn(|idx| {
                let depth = idx + 1;
                if verify_samples[depth] < MIN_VERIFY_SAMPLES {
                    return None;
                }
                let pass = verify_sums[depth].pass;
                (pass.missed > 0.).then(|| pass.parked / pass.missed)
            }),
            needed,
            stand: stands.live_rate(1, Form::Front),
            accepts: std::array::from_fn(|depth| stands.live_rate(depth + 1, Form::Verify)),
            fresh: std::array::from_fn(|lag| (routed.layers[lag] > 0.).then(|| routed.fresh[lag] / routed.layers[lag])),
            held: (routed.picks > 0.).then(|| (routed.held / routed.picks).clamp(0., 1.)),
        })
    }
}
