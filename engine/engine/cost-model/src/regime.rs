//! The form and depth of a streamed decode pass: the regime's pass.
//!
//! A pass at depth `k` runs its exact row and `k` guessed rows on the
//! sequence's chain of guesses, in one of two forms (§7.1). Each reads the
//! same experts per token it emits; they differ in what the guessed rows
//! compute and what the pass emits.
//!
//! - **Front rows** only name the next `k` tokens' experts ahead of need:
//!   each skips what its step does not hold, and is recomputed exact by a
//!   later pass, so the pass emits one token and takes
//!
//!   `T(k) = max(C(1 + k), max_i (U_i(k) + W_i(k))·t_i) + S(k)`
//!
//!   the GPU's pass beside every other term ([`PathTerm`], one each of
//!   [`crate::Terms::each_path`]: the drive's, and beside a host tier the
//!   link's, the CPU's and host memory's), and the stall of the misses
//!   nothing named in time ([`Regime::time`]).
//! - **Verify rows** wait for every expert their tokens route to, and are
//!   accepted wherever their guesses stand: the pass emits `1 + a(k)`
//!   tokens, `a(k) = Σ_{j≤k} Π_{i≤j} σ_i` of its rows' guesses standing,
//!   `σ_i` the stand rate of row `i` given the rows before it stood. It
//!   reads every expert its rows route to, `U_i(k)·t_i` a token emitted,
//!   none missed unnamed (no `S`: every row waits); `U` counts the reads of
//!   its rows past the first fall among them, so its own waste `W'_i(k)` is
//!   only the moves no row of it reads, its rows' lookahead hints' that
//!   nothing used. Its verdict decides the next pass's tokens, so
//!   no pass is queued behind it: the host's turn between it and the next
//!   pass, which drafts the next guesses, is time the GPU idles, `O`. A
//!   token takes ([`Regime::verify_time`])
//!
//!   `V(k) = (max(C(1 + k), max_i ((1 + a(k))·U_i(k) + W'_i(k))·t_i) + O) / (1 + a(k))`
//!
//! The pass is the form and depth that take least a token emitted
//! ([`Regime::pass`]), chosen afresh at every pass the host builds.
//!
//! - **U is the ranking's, replayed at every depth.** `U(k)` is the misses
//!   of the memory the GPU computes from a token emitted, where its ranking
//!   foresees `k` tokens ahead: the live placement's own shadows at each
//!   depth, fed the step's routes as they come, counting every measure in
//!   the tokens the steps emitted (`Reuse::shadows`). A front pass emits
//!   one token, so its `U` is its pass's; a verify pass's misses are
//!   `(1 + a(k))·U`. Naming
//!   ahead lowers U only by what it keeps placed; a move named early is a
//!   move still. Each such miss holds each term its measured seconds
//!   (`U_i·t_i = U·seconds_i`): the tiers below are placed by no foresight,
//!   so the share of the misses each path carries is the one measured.
//! - **W is the moves nothing used,** by the depth of the row whose name led
//!   them (an exact row's hints at 0): a fallen guess's routes and the
//!   lookahead hints of every row, measured, of each form apart ([`Waste`]):
//!   a front pass's front and exact rows', `W`, and a verify pass's verify
//!   rows' lookahead hints, `W'` (their routes are its own reads, in `U`).
//!   `W_i(k)` and `W'_i(k)` each sum the depths a depth-`k` pass runs,
//!   `0..=k`.
//! - **S is the stall of the misses nothing named in time.** At depth 0
//!   every miss is one; at depth `k ≥ 1` the previous pass's first front
//!   row named the step's experts, and its misses go unnamed where that
//!   row's guess fell, `1 − σ_1`. Each costs the stall a miss held a plain
//!   pass. One pass of lead suffices: a move takes far less than a pass,
//!   and where a path is saturated its own term binds, not S.
//! - **Depth 0 is one pass in either form,** the plain pass, which is
//!   queued behind its predecessor as a front pass is: it is priced as
//!   front. A verify pass runs as deep as the load verifies
//!   ([`Regime::accepts`]).
//! - **One prior, the bound of what a depth saves.** A depth no pass has
//!   run has no verdict and no waste measured: its stands are priced as
//!   standing (`σ = 1`) and its waste as none, the most such rows could
//!   save, so the regime tries the depth where it pays on that bound, and
//!   the first passes there measure it. The shadows price its U on the true
//!   routes, a lower bound on its `U` and so the same bound on what it
//!   saves: the one-time exploration bound, which the first pass that runs
//!   the depth replaces for good with the routes the run measures
//!   (`Reuse::shadows`). A stall no plain pass measured is
//!   priced as none, which only a plain pass, the one that measures it,
//!   gains by; and a host turn no verify pass measured as none, which only
//!   a verify pass, the one that measures it, gains by.
//!
//! No change of depth is priced, since none costs a pass: a queued pass
//! only gets shallower (`ExecutorDomain::queue_successor`), and a pass gets
//! deeper only where the host builds it for its own reasons. No change of
//! form is priced either: the pass that leaves front rows for verify rows
//! is one the host builds, whose turn is the verify form's `O`.
//! Where no path term or stall exceeds what the rows add to the GPU's, and
//! no stand pays a verify pass's turn, the depth is 0 and the pass is plain.

use crate::{PathKind, ReadLine, Terms};

/// One term besides the GPU's pass ([`crate::Terms::each_path`]): `seconds`,
/// what a miss of the memory the GPU computes from holds it (`t_i` times
/// the moves over it a miss makes); and `wasted`, a pass's seconds on it
/// of moves nothing used, by its form and the depth of the rows that led
/// them ([`Waste`]).
#[derive(Clone, Debug, PartialEq)]
pub struct PathTerm {
    pub seconds: f64,
    pub wasted: Waste,
}

/// A pass's seconds on one term of moves nothing used, of each form: at
/// index `j`, `front`, a front pass's that its rows of depth `j` led (its
/// exact rows' hints at 0), and `verify`, a verify pass's that its verify
/// rows of depth `j` led (none at 0, which a verify pass shares with the
/// plain pass's exact row); none where no pass of that form ran that
/// depth, for every depth the decode form holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Waste {
    pub front: Vec<Option<f64>>,
    pub verify: Vec<Option<f64>>,
}

/// A depth's misses per token (`Regime::needed`):
/// - `Shadow(u)`: true-route shadow before the depth has executed (misses per
///   true row, excluding discarded verify rows). A verify pass of `1 + k` rows
///   reads `(1 + k) * u` experts (`((1 + k) / emitted) * u` per emitted token).
/// - `Executed(u)`: measured once the depth has executed (`Shadows::executed`),
///   which already divides all `1 + k` rows' misses by `emitted`, so a verify
///   pass reads `emitted * u` experts (`u` per emitted token).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Needed {
    Shadow(f64),
    Executed(f64),
}

impl Needed {
    /// The numeric misses per token.
    pub fn misses(self) -> f64 {
        match self {
            Self::Shadow(u) | Self::Executed(u) => u,
        }
    }
}

/// Each form's misses per token across depths (`Regime::needed`), mirroring
/// [`Waste`]: `front` (`Form::Front`) and `verify` (`Form::Verify`), each
/// holding either the shared unexecuted true-route shadow (`Needed::Shadow`)
/// or that form's own measured misses per emitted token (`Needed::Executed`).
#[derive(Clone, Debug, PartialEq)]
pub struct NeededByForm {
    pub front: Vec<Needed>,
    pub verify: Vec<Needed>,
}

impl NeededByForm {
    /// Both forms initialized with the same `needed` vector.
    pub fn both(needed: Vec<Needed>) -> Self {
        Self { front: needed.clone(), verify: needed }
    }
}

/// Per-layer route-sharing statistics for pricing unexecuted verify passes
/// (`Needed::Shadow`): `layers` is the number of streamed routed layers (`L`),
/// and `fresh[j - 1]` is the mean fresh experts per layer introduced by lag
/// `j >= 1` relative to the preceding `j` tokens (matching
/// [`crate::FrontRoutes::fresh`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VerifyRoutes {
    pub layers: usize,
    pub fresh: Vec<f64>,
}

/// Per-layer VRAM working-set geometry for streamed MoE verify passes.
///
/// All quantities are per target routed MoE layer (mean across target layers
/// when heterogeneous), normalized per sequence in a concurrent batch:
/// - `vram_slots`: live VRAM expert slots per layer (e.g. `~37` on DS4 5090-128g).
/// - `total_experts`: total routed experts per layer (e.g. `256` or `384`).
/// - `selected`: experts selected per token per layer (`top_k`, e.g. `8`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VramWorkingSet {
    pub vram_slots: f64,
    pub total_experts: f64,
    pub selected: f64,
}

/// Host turn overhead after a verify pass: `fixed` seconds per turn (reconciling
/// the verify pass and preparing the next launch) plus `per_step` seconds per
/// chained drafting step executed by the head transaction (`O(k) = fixed + k * per_step`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VerifyOverhead {
    pub fixed: f64,
    pub per_step: f64,
}

impl VerifyOverhead {
    /// Fixed-only overhead (`per_step = 0.0`).
    pub fn fixed(seconds: f64) -> Self {
        Self { fixed: seconds, per_step: 0.0 }
    }

    /// Overhead in seconds for a verify pass at depth `k`.
    pub fn at(self, k: usize) -> f64 {
        self.fixed + k as f64 * self.per_step
    }
}

/// What the pass is decided on, each a pass's mean over the latest
/// measured decode passes: at index `k`, `resident`, the resident pass's
/// compute at depth `k`, `C(1 + k)` (measured where the window holds such
/// passes, else priced), for every depth the launch may run; at index `k`,
/// `needed`, each form's misses a token emitted makes where its ranking
/// foresees `k` tokens ahead (`U(k)`, [`NeededByForm`]), for every depth the
/// decode form holds; `stand`, a front
/// pass's first row's stand rate (`σ_1`, none before a verdict); at index
/// `i − 1`, `accepts`, a verify pass's row `i`'s stand rate given the rows
/// before it stood (`σ_i`, none before a verdict), for every depth the load
/// verifies; `stall`, the seconds a miss held a plain pass past its compute
/// (none before one is measured); `front_stall`, at index `k - 1`, the
/// measured exposed park stall seconds per miss of a front pass at depth
/// `k >= 1` (`None` before depth `k` is measured, empty before any front
/// depth is measured); `overhead`, the seconds from a verify
/// pass's completion to the next pass's start (`O(k) = fixed + k * per_step`,
/// none before one is measured); `paths`, every term besides the GPU's; and
/// `routes`, the per-layer route sharing used to deduplicate unexecuted
/// shadow verify rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Regime {
    pub resident: Vec<f64>,
    pub verify_resident: Vec<f64>,
    pub needed: NeededByForm,
    pub stand: Option<f64>,
    pub accepts: Vec<Option<f64>>,
    pub stall: Option<f64>,
    pub front_stall: Vec<Option<f64>>,
    pub verify_stall: Vec<Option<f64>>,
    pub overhead: Option<VerifyOverhead>,
    pub paths: Vec<PathTerm>,
    pub routes: VerifyRoutes,
}

/// The form and depth of a pass the host builds ([`Regime::pass`]): `k`
/// front rows, or `k` verify rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Front(usize),
    Verify(usize),
}

impl Form {
    /// The guessed rows it runs beside its exact row.
    pub fn depth(self) -> usize {
        match self {
            Self::Front(depth) | Self::Verify(depth) => depth,
        }
    }
}

impl Regime {
    /// The front rows a front pass wants: the depth whose pass takes least
    /// ([`Self::time`]), the shallowest of equals. A pass queued behind
    /// another is front, and runs it.
    pub fn depth(&self) -> usize {
        (0..self.resident.len()).fold(0, |best, k| if self.time(k) < self.time(best) { k } else { best })
    }

    /// The pass the host builds next: the form and depth whose pass takes
    /// least a token emitted ([`Self::token_time`]), the shallowest of
    /// equals, and front of equals at a depth. Verify passes range over the
    /// depths from 1 the launch may run and the load verifies.
    pub fn pass(&self) -> Form {
        let verifies = self.accepts.len().min(self.resident.len().saturating_sub(1));
        let forms = (0..self.resident.len()).flat_map(|k| std::iter::once(Form::Front(k)).chain((1..=verifies).contains(&k).then_some(Form::Verify(k))));
        forms.fold(Form::Front(0), |best, form| if self.token_time(form) < self.token_time(best) { form } else { best })
    }

    /// The time a token `form`'s pass emits takes: a front pass's whole
    /// time ([`Self::time`]), as it emits one; a verify pass's
    /// ([`Self::verify_time`]).
    pub fn token_time(&self, form: Form) -> f64 {
        match form {
            Form::Front(k) => self.time(k),
            Form::Verify(k) => self.verify_time(k),
        }
    }

    /// Exposed park stall seconds per miss for a front pass at depth `k`:
    /// - At `k == 0` (plain decode): `self.stall.unwrap_or(0.)`.
    /// - At `k >= 1`: uses the deepest measured front depth in `1..=k` from
    ///   `self.front_stall`, or if none at `<= k` is measured, the shallowest
    ///   measured deeper front depth in `(k + 1)..` (a shallower front pass
    ///   has less overlap lead, never more, so a deeper measured exposed stall
    ///   lower-bounds shallower depths too). Before any front depth `>= 1` is
    ///   measured, falls back to the optimistic prior
    ///   `(1. - rate(self.stand)) * self.stall.unwrap_or(0.)`.
    fn front_stall_per_miss(&self, k: usize) -> f64 {
        if k == 0 {
            return self.stall.unwrap_or(0.);
        }
        let end = k.min(self.front_stall.len());
        if let Some(measured) = self.front_stall[..end].iter().rev().flatten().copied().next() {
            return measured;
        }
        if let Some(deeper) = self.front_stall[end..].iter().flatten().copied().next() {
            return deeper;
        }
        (1. - rate(self.stand)) * self.stall.unwrap_or(0.)
    }

    /// Exposed park stall seconds per miss for a verify pass at depth `k >= 1`,
    /// mirroring [`Self::front_stall_per_miss`]: deepest measured verify depth
    /// in `1..=k`, else shallowest measured deeper verify depth, else `0.0`
    /// before any verify depth is measured.
    fn verify_stall_per_miss(&self, k: usize) -> f64 {
        if k == 0 {
            return self.stall.unwrap_or(0.);
        }
        let end = k.min(self.verify_stall.len());
        if let Some(measured) = self.verify_stall[..end].iter().rev().flatten().copied().next() {
            return measured;
        }
        if let Some(deeper) = self.verify_stall[end..].iter().flatten().copied().next() {
            return deeper;
        }
        0.
    }

    /// Resident GPU compute seconds for a verify pass at depth `k`: uses
    /// `self.verify_resident[k]` when populated, falling back to `self.resident[k]`.
    fn verify_compute(&self, k: usize) -> f64 {
        self.verify_resident.get(k).copied().unwrap_or(self.resident[k])
    }

    /// `T(k)`: the time of a front pass at depth `k`.
    ///
    /// Exposed park stall serializes with GPU compute (`C(1 + k) + D_exposed(k)`),
    /// while the pass is also lower-bounded by every path's bandwidth term
    /// `(U_i(k) + W_i(k)) · t_i`:
    ///
    /// `T(k) = max(C(1 + k) + D_exposed(k), max_i (U_i(k) + W_i(k)) · t_i)`
    ///
    /// Plain decode (`k = 0`) therefore prices `max(C(1) + D_exposed(0), D(1) + W(0))`
    /// without double-counting exposed I/O on top of `D(1)`, and `Form::Front(k)`
    /// beats `Form::Front(0)` only when the I/O it actually hides exceeds the
    /// extra compute `C(1 + k) - C(1)` (and any wasted path traffic).
    pub fn time(&self, k: usize) -> f64 {
        let depths = self.priced(k);
        let needed = self.needed.front[k].misses();
        let exposed = needed * self.front_stall_per_miss(k);
        let paths = self.paths.iter().map(|path| path.time(needed, k, depths));
        paths.fold(self.resident[k] + exposed, f64::max)
    }

    /// Expected tokens emitted by a verify pass at depth `k ≥ 1`: its exact
    /// row's, and each row's whose guess stands with every guess before it.
    /// An unmeasured deeper row carries forward the last measured shallower
    /// conditional stand rate (1 before any depth is measured), since
    /// conditional acceptance decays with depth rather than jumping back to 1.
    fn verify_emitted(&self, k: usize) -> f64 {
        assert!(
            (1..=self.accepts.len()).contains(&k),
            "a regime prices verify rows at a depth its load verifies: {k} of {self:?}"
        );
        1. + self.accepts[..k]
            .iter()
            .scan((1., 1.), |(standing, bound), &accepts| {
                let row = match accepts {
                    Some(accepts) => {
                        let measured = rate(Some(accepts));
                        *bound = measured;
                        measured
                    }
                    None => *bound,
                };
                *standing *= row;
                Some(*standing)
            })
            .sum::<f64>()
    }

    /// The target verify pass duration at depth `k ≥ 1` (`max(C(1 + k), read)`),
    /// without host turn `overhead` or dividing by `emitted`.
    pub fn verify_pass_time(&self, k: usize) -> f64 {
        self.verify_pass_time_in_vram(k, None)
    }

    /// The target verify pass duration at depth `k ≥ 1` (`max(C(1 + k), read)`),
    /// accounting for VRAM working-set thrashing when `vram` is provided.
    pub fn verify_pass_time_in_vram(&self, k: usize, vram: Option<VramWorkingSet>) -> f64 {
        self.verify_pass_and_emitted_in_vram(k, vram).0
    }

    /// Prior target-launch durations for plain decode (`index 0`) and
    /// `1 + k`-row verify passes (`index k` for `1..=max_k`).
    pub fn verify_prior(&self, max_k: usize) -> Vec<f64> {
        self.verify_prior_in_vram(max_k, None)
    }

    /// Prior target-launch durations for plain decode (`index 0`) and
    /// `1 + k`-row verify passes (`index k` for `1..=max_k`), accounting for
    /// VRAM working-set thrashing when `vram` is provided.
    pub fn verify_prior_in_vram(&self, max_k: usize, vram: Option<VramWorkingSet>) -> Vec<f64> {
        let mut prior = Vec::with_capacity(1 + max_k);
        prior.push(self.time(0));
        for k in 1..=max_k {
            prior.push(self.verify_pass_time_in_vram(k, vram));
        }
        prior
    }

    /// Exposed path I/O seconds for plain decode (`k == 0`) or a `1 + k`-row
    /// verify pass (`k >= 1`), without taking `max` with resident compute.
    /// Returns `0.0` when `self.paths` is empty (resident / whole bank).
    pub fn verify_io_seconds(&self, k: usize) -> f64 {
        self.verify_io_seconds_in_vram(k, None)
    }

    /// Exposed path I/O seconds for plain decode (`k == 0`) or a `1 + k`-row
    /// verify pass (`k >= 1`), accounting for VRAM working-set thrashing when
    /// `vram` is provided. Returns `0.0` when `self.paths` is empty.
    pub fn verify_io_seconds_in_vram(&self, k: usize, vram: Option<VramWorkingSet>) -> f64 {
        let depths = self.priced(k);
        if k == 0 {
            let needed = self.needed.front[0].misses();
            return self
                .paths
                .iter()
                .map(|path| path.time(needed, 0, depths))
                .fold(0., f64::max);
        }
        let emitted = self.verify_emitted(k);
        let pass_misses = match self.needed.verify[k] {
            Needed::Shadow(u) => self.shadow_verify_misses_in_vram(u, k, vram),
            Needed::Executed(u) => emitted * u,
        };
        self.paths
            .iter()
            .map(|path| path.read(pass_misses, depths) + sum(&path.wasted.verify[..=k]))
            .fold(0., f64::max)
    }

    /// Expected marginal stall seconds saved by each trailing front row
    /// `m = 0..max_front` (`depth = m + 1`) whose branch stands, derived from
    /// live single-token misses, measured stall (`stall` / `front_stall`),
    /// single-token resident compute `C_step` (`resident[0]`), placement-foresight
    /// miss reduction (`needed.front`), and route-sharing fresh-expert ratios
    /// (`routes.fresh`). Returns an empty `Vec` when resident (`paths.is_empty()`)
    /// or `max_front == 0`.
    ///
    /// - When `front_stall` has measurements, depths `1..=deepest_measured`
    ///   credit only measured incremental stall reduction (never hallucinating
    ///   savings past a measured plateau), and unexplored deeper depths hide
    ///   any remaining unhidden stall using the step pipeline overlap model
    ///   `min(remaining_exposed, step_overlap * fresh_ratio(m))` so cumulative
    ///   stall credit never exceeds total plain exposed stall `U(0) * plain_per_miss`.
    /// - Before any front depth is measured (`front_stall` has no `Some`),
    ///   applies [`pipeline_front_stall_saved`] from `U(0) * plain_per_miss`
    ///   and `C_step * min(1, plain_per_miss / t_read)`, weighted by
    ///   `(routes.fresh[m] / routes.fresh[0]).clamp(0.0, 1.0)`.
    ///
    /// Maximum single-step overlap window (in seconds) that one front row can
    /// read in parallel with resident compute on the binding path without
    /// extending the current pass's critical path: shared by both
    /// [`Self::front_stall_saved_by_row`] and [`Self::front_waste_per_row`] so
    /// unmeasured waste never exceeds the wire time a front row can issue.
    ///
    /// On a single path whose compulsory demand wire time is `d_wire = U(0) * t_read`,
    /// only the idle drive slack `(C_step - d_wire)+` is free to hide future
    /// misses. When `d_wire >= C_step` (saturated path), moving `X` seconds of
    /// reads from the next pass into this pass adds `+X` to this pass's critical
    /// path and subtracts at most `-X` from the next (`net <= 0` even at 100%
    /// survival, and strictly negative when guesses fall).
    fn front_step_overlap(&self) -> f64 {
        let max_path_secs = self
            .paths
            .iter()
            .map(|path| path.seconds)
            .fold(0.0, f64::max)
            .max(0.0);
        let plain_per_miss = self.stall.unwrap_or(max_path_secs).max(0.0);
        let c_step = self.resident.first().copied().unwrap_or(0.0).max(0.0);
        let needed_0 = self.needed.front.first().map_or(0.0, |n| n.misses()).max(0.0);
        let d_wire = needed_0 * max_path_secs;
        let idle_drive = (c_step - d_wire).max(0.0);
        if max_path_secs > 0.0 {
            idle_drive * (plain_per_miss / max_path_secs).min(1.0)
        } else {
            idle_drive
        }
    }

    pub fn front_stall_saved_by_row(&self, max_front: usize) -> Vec<f64> {
        if max_front == 0 || self.paths.is_empty() || self.needed.front.is_empty() {
            return Vec::new();
        }
        let needed_0 = self.needed.front[0].misses().max(0.0);
        let max_path_secs = self
            .paths
            .iter()
            .map(|path| path.seconds)
            .fold(0.0, f64::max)
            .max(0.0);
        let plain_per_miss = self.stall.unwrap_or(max_path_secs).max(0.0);
        let step_overlap = self.front_step_overlap();
        let fresh_ratios: Vec<f64> = match self.routes.fresh.first().copied().filter(|&f0| f0 > 0.0) {
            Some(f0) => self
                .routes
                .fresh
                .iter()
                .map(|&fm| (fm / f0).clamp(0.0, 1.0))
                .collect(),
            None => Vec::new(),
        };
        let deepest_measured = self
            .front_stall
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, s)| s.map(|_| i + 1));

        let Some(deepest) = deepest_measured else {
            let total_exposed = needed_0 * plain_per_miss;
            return pipeline_front_stall_saved(total_exposed, step_overlap, &fresh_ratios, max_front);
        };

        let last_ratio = fresh_ratios.last().copied().unwrap_or(1.0);
        let mut prev_exposed = plain_per_miss;
        let mut out = Vec::with_capacity(max_front);
        for d in 1..=max_front {
            let stall_saved = if d <= deepest {
                let cur_exposed = self.front_stall_per_miss(d).clamp(0.0, prev_exposed);
                let delta = needed_0 * (prev_exposed - cur_exposed).max(0.0);
                prev_exposed = cur_exposed;
                delta
            } else {
                let m = d - 1;
                let ratio = fresh_ratios.get(m).copied().unwrap_or(last_ratio).clamp(0.0, 1.0);
                let remaining_secs = needed_0 * prev_exposed;
                let delta = remaining_secs.min(step_overlap * ratio).max(0.0);
                prev_exposed = if needed_0 > 0.0 {
                    ((remaining_secs - delta) / needed_0).max(0.0)
                } else {
                    0.0
                };
                delta
            };
            let u_prev = self.needed.front.get(d - 1).map_or(needed_0, |n| n.misses());
            let u_cur = self.needed.front.get(d).map_or(u_prev, |n| n.misses());
            let placement_saved = (u_prev - u_cur).max(0.0) * max_path_secs;
            out.push(stall_saved + placement_saved);
        }
        out
    }

    /// Expected stall seconds saved by the first trailing front row (`m = 0`)
    /// whose guess stands, derived from [`Self::front_stall_saved_by_row`].
    /// Returns `0.0` when resident.
    pub fn front_stall_saved_per_row(&self) -> f64 {
        self.front_stall_saved_by_row(1).first().copied().unwrap_or(0.0)
    }

    /// Cumulative branch survival `S_d = Π_{i=1..=d} σ_i` at 1-based `depth`,
    /// using measured `accepts` (falling back to `stand` at depth 1 and
    /// carrying forward the last measured shallower conditional rate, or `1.0`
    /// before any verdict).
    fn cumulative_stand(&self, depth: usize) -> f64 {
        let mut standing = 1.0f64;
        let mut bound = 1.0f64;
        for idx in 0..depth {
            let measured = self
                .accepts
                .get(idx)
                .copied()
                .flatten()
                .or(if idx == 0 { self.stand } else { None });
            let row = match measured {
                Some(accepts) => {
                    let r = rate(Some(accepts));
                    bound = r;
                    r
                }
                None => bound,
            };
            standing *= row;
        }
        standing
    }

    /// Expected wasted path seconds of one trailing front row at `depth >= 1`
    /// whose guess falls, derived from measured `PathTerm::wasted.front[depth]`
    /// (falling back to the expected wasted fraction `(1 - S_depth)` of the
    /// front row's bounded step-overlap read window
    /// `min(needed_0 * path.seconds, step_overlap)` before waste at `depth` is
    /// measured — matching [`Self::front_stall_saved_by_row`] so cold waste
    /// never exceeds the wire time a front row can actually issue). Returns
    /// `0.0` when resident.
    pub fn front_waste_per_row(&self, depth: usize) -> f64 {
        if self.paths.is_empty() || self.needed.front.is_empty() {
            return 0.0;
        }
        let needed_0 = self.needed.front[0].misses();
        let fall_prob = (1.0 - self.cumulative_stand(depth)).clamp(0.0, 1.0);
        let step_overlap = self.front_step_overlap();
        self.paths
            .iter()
            .map(|path| {
                path.wasted
                    .front
                    .get(depth)
                    .and_then(|&w| w)
                    .unwrap_or_else(|| {
                        let full = needed_0 * path.seconds;
                        let issued = if step_overlap > 0.0 { full.min(step_overlap) } else { full };
                        fall_prob * issued
                    })
            })
            .fold(0.0, f64::max)
    }

    /// Expected distinct experts touched per target layer by a `1 + k`-row
    /// verify pass: row 0 selects `d_0 = selected.max(fresh[0])` experts and
    /// each subsequent row `j in 1..=k` adds `fresh[j - 1]` distinct experts
    /// (carrying forward the last measured `fresh` past `fresh.len()`), clamped
    /// to `total_experts`. Returns `None` when route-sharing stats are absent.
    pub fn distinct_experts_per_layer(&self, k: usize, selected: f64, total_experts: f64) -> Option<f64> {
        let &f1 = self.routes.fresh.first()?;
        if self.routes.layers == 0 || f1 <= 0.0 || total_experts <= 0.0 {
            return None;
        }
        let last = *self.routes.fresh.last().expect("non-empty");
        let fresh_sum: f64 = (1..=k)
            .map(|j| self.routes.fresh.get(j - 1).copied().unwrap_or(last))
            .sum();
        let d0 = selected.max(f1);
        Some((d0 + fresh_sum).min(total_experts))
    }

    /// Two-step active working set `W_2(k) = D(k) + M_base(k)` per target
    /// layer for a `1 + k`-row verify pass with single-token misses `u`.
    /// Returns `(distinct, m_base, two_step)` or `None` when route-sharing
    /// stats are absent.
    fn two_step_working_set(&self, u: f64, k: usize, vram: VramWorkingSet) -> Option<(f64, f64, f64)> {
        let &f1 = self.routes.fresh.first()?;
        if self.routes.layers == 0 || f1 <= 0.0 || vram.total_experts <= 0.0 {
            return None;
        }
        let layers = self.routes.layers as f64;
        let u_l = u / layers;
        let p_miss = (u_l / f1).min(1.0);
        let last = *self.routes.fresh.last().expect("non-empty");
        let fresh_sum: f64 = (1..=k)
            .map(|j| self.routes.fresh.get(j - 1).copied().unwrap_or(last))
            .sum();
        let m_base = u_l + fresh_sum * p_miss;
        let distinct = (vram.selected.max(f1) + fresh_sum).min(vram.total_experts);
        Some((distinct, m_base, distinct + m_base))
    }

    /// Largest per-sequence row count `1 + k` (`k in 0..=max_k`) whose
    /// two-step active working set fits in per-layer VRAM without evicting
    /// the preceding step's experts (`W_2(k) = D(k) + M_base(k) <= vram.vram_slots`),
    /// using the exact same two-step boundary as [`Self::shadow_verify_misses_in_vram`].
    ///
    /// Returns `None` when VRAM holds the whole layer (`vram_slots >= total_experts`),
    /// when route-sharing stats are absent, or when even the widest priced
    /// verify pass (`1 + max_k` rows) fits in VRAM without two-step thrashing.
    pub fn vram_knee_rows(&self, max_k: usize, vram: VramWorkingSet) -> Option<usize> {
        if vram.vram_slots <= 0.0 || vram.total_experts <= vram.vram_slots {
            return None;
        }
        let fallback_u = self.needed.front.first().map_or(0.0, |n| n.misses());
        let u_at = |k: usize| {
            self.needed
                .verify
                .get(k)
                .map_or(fallback_u, |n| n.misses())
        };
        let (_, _, widest_w2) = self.two_step_working_set(u_at(max_k), max_k, vram)?;
        if widest_w2 <= vram.vram_slots {
            return None;
        }
        let mut best_k = 0usize;
        for k in 0..=max_k {
            if let Some((_, _, w2)) = self.two_step_working_set(u_at(k), k, vram) {
                if w2 <= vram.vram_slots {
                    best_k = k;
                } else {
                    break;
                }
            }
        }
        Some(1 + best_k)
    }

    /// Total distinct misses across all `1 + k` rows of an unexecuted verify
    /// pass whose single-token shadow misses are `u`.
    ///
    /// With `L = routes.layers` streamed layers and `fresh[j - 1]` the mean
    /// fresh experts per layer at lag `j >= 1`, row 0 incurs `u_l = u / L`
    /// misses and each subsequent row `j in 1..=k` adds
    /// `fresh_at(j) * (u_l / fresh_at(1)).min(1.0)` distinct misses (carrying
    /// forward the last measured `fresh` for lags past `fresh.len()`).
    /// Degrades cleanly to `(1 + k) * u` when `layers == 0`, `fresh` is empty,
    /// or `fresh[0] <= 0.0`.
    pub fn shadow_verify_misses(&self, u: f64, k: usize) -> f64 {
        self.shadow_verify_misses_in_vram(u, k, None)
    }

    /// Total distinct misses across all `1 + k` rows of an unexecuted verify
    /// pass whose single-token shadow misses are `u`, accounting for per-layer
    /// VRAM working-set thrashing when `vram` is provided.
    ///
    /// Let `D(k) = min(E, max(selected, f_1) + Σ_{j=1..=k} f_j)` be the
    /// distinct experts touched per layer in a `1 + k`-row pass and
    /// `M_base(k) = u_l + p_0 * Σ_{j=1..=k} f_j` be the baseline misses under
    /// single-token temporal locality `p_0 = (u_l / f_1).min(1)`.
    ///
    /// Across two consecutive steps, the active union of step `t - 1`'s
    /// working set and step `t`'s incoming misses is `W_2(k) = D(k) + M_base(k)`.
    /// - When `W_2(k) <= S` (`S = vram_slots`), step `t`'s misses fit in the
    ///   remaining VRAM slots without evicting step `t - 1`'s experts: zero
    ///   thrashing penalty (`M(k) = M_base(k)`).
    /// - When `W_2(k) > S`, step `t`'s loads evict a fraction
    ///   `φ(k) = min(1, (W_2(k) - S) / D(k))` of step `t - 1`'s working set,
    ///   pushing the miss count linearly toward the memoryless capacity-only
    ///   rate `p_cold = 1 - S / E`:
    ///   `M(k) = max(M_base(k) + φ(k) * (D(k) * p_cold - M_base(k))^+, (D(k) - S)^+)`.
    pub fn shadow_verify_misses_in_vram(&self, u: f64, k: usize, vram: Option<VramWorkingSet>) -> f64 {
        let Some(&f1) = self.routes.fresh.first() else {
            return (1 + k) as f64 * u;
        };
        if self.routes.layers == 0 || f1 <= 0.0 {
            return (1 + k) as f64 * u;
        }
        let layers = self.routes.layers as f64;
        let u_l = u / layers;
        let p_miss = (u_l / f1).min(1.0);
        let last = *self.routes.fresh.last().expect("non-empty");
        let fresh_sum: f64 = (1..=k)
            .map(|j| self.routes.fresh.get(j - 1).copied().unwrap_or(last))
            .sum();
        let m_base = u_l + fresh_sum * p_miss;
        let Some(v) = vram.filter(|v| v.vram_slots > 0.0 && v.total_experts > v.vram_slots) else {
            return layers * m_base;
        };
        let Some((distinct, m_base, two_step)) = self.two_step_working_set(u, k, v) else {
            return layers * m_base;
        };
        if two_step <= v.vram_slots || distinct <= 0.0 {
            return layers * m_base;
        }
        let phi = ((two_step - v.vram_slots) / distinct).min(1.0);
        let p_cold = (1.0 - v.vram_slots / v.total_experts).clamp(0.0, 1.0);
        let m_cold = distinct * p_cold;
        let m_thrash = m_base + phi * (m_cold - m_base).max(0.0);
        let capacity_floor = (distinct - v.vram_slots).max(0.0);
        layers * m_thrash.max(capacity_floor).min(distinct)
    }

    fn verify_pass_and_emitted(&self, k: usize) -> (f64, f64) {
        self.verify_pass_and_emitted_in_vram(k, None)
    }

    fn verify_pass_and_emitted_in_vram(&self, k: usize, vram: Option<VramWorkingSet>) -> (f64, f64) {
        let depths = self.priced(k);
        let emitted = self.verify_emitted(k);
        // An unexecuted shadow measures misses per true row, whereas a verify
        // pass runs and reads all `1 + k` rows (including discarded rows past
        // the first fall), deduplicated across shared experts via `routes`.
        // Once executed, `needed.verify[k]` already divides all `1 + k` rows'
        // misses by `emitted`.
        let pass_misses = match self.needed.verify[k] {
            Needed::Shadow(u) => self.shadow_verify_misses_in_vram(u, k, vram),
            Needed::Executed(u) => emitted * u,
        };
        let exposed = pass_misses * self.verify_stall_per_miss(k);
        let read = self
            .paths
            .iter()
            .map(|path| path.read(pass_misses, depths) + sum(&path.wasted.verify[..=k]))
            .fold(0., f64::max);
        ((self.verify_compute(k) + exposed).max(read), emitted)
    }

    /// `V(k)`: the time a token of a verify pass at depth `k ≥ 1` takes,
    /// its pass's plus depth-scaled host turn overhead over the tokens it emits.
    pub fn verify_time(&self, k: usize) -> f64 {
        assert!(
            self.overhead.is_none_or(|o| o.fixed >= 0. && o.per_step >= 0.),
            "a regime prices verify rows with non-negative overhead: {k} of {self:?}"
        );
        let (pass, emitted) = self.verify_pass_and_emitted(k);
        // Before the host turn is measured, 0 is its lower bound: verify
        // is tried once at that bound, after which the measured host turn
        // replaces it.
        (pass + self.overhead.map_or(0., |o| o.at(k))) / emitted
    }

    /// The decode form's depths, once `k` is checked among those the
    /// launch may run and every figure is checked a rate or a time.
    fn priced(&self, k: usize) -> usize {
        let depths = self.needed.front.len();
        assert!(
            self.needed.verify.len() == depths
                && k < self.resident.len()
                && self.resident.len() <= depths
                && (self.verify_resident.is_empty() || self.verify_resident.len() == self.resident.len())
                && self.accepts.len() < depths
                && self.stall.is_none_or(|stall| stall >= 0.)
                && self.front_stall.len() < depths
                && self.front_stall.iter().flatten().all(|&stall| stall >= 0.)
                && self.verify_stall.len() < depths
                && self.verify_stall.iter().flatten().all(|&stall| stall >= 0.),
            "a regime prices depth {k} among those its launch may run: {self:?}"
        );
        depths
    }
}

/// Step-pipeline marginal stall-saved curve for `max_front` unmeasured
/// trailing front rows given:
/// - `remaining_exposed`: remaining unhidden exposed stall in seconds,
/// - `step_overlap`: stall seconds hidden by one step of pipeline compute lead
///   (`C_step * min(1, plain_per_miss / t_read)`, equal to `C_step` when
///   `plain_per_miss == t_read`),
/// - `fresh_ratios`: optional per-depth fresh-expert ratios `fresh[m] / fresh[0]`
///   in `[0, 1]` (carrying forward the last entry past `fresh_ratios.len()`, or
///   `1.0` when empty).
///
/// Each depth `m = 0..max_front` adds one step of compute overlap weighted by
/// its fresh-expert ratio, bounded by `remaining_exposed`:
/// `saved[m] = min(remaining_exposed, step_overlap * fresh_ratio(m))`.
/// Strictly bounded (`sum <= remaining_exposed`) with zero arbitrary decay constants.
pub fn pipeline_front_stall_saved(
    remaining_exposed: f64,
    step_overlap: f64,
    fresh_ratios: &[f64],
    max_front: usize,
) -> Vec<f64> {
    if !remaining_exposed.is_finite()
        || remaining_exposed <= 0.0
        || !step_overlap.is_finite()
        || step_overlap < 0.0
        || max_front == 0
    {
        return Vec::new();
    }
    let last_ratio = fresh_ratios.last().copied().unwrap_or(1.0);
    let mut remaining = remaining_exposed;
    let mut out = Vec::with_capacity(max_front);
    for m in 0..max_front {
        let ratio = fresh_ratios
            .get(m)
            .copied()
            .unwrap_or(last_ratio)
            .clamp(0.0, 1.0);
        let saved = remaining.min(step_overlap * ratio).max(0.0);
        remaining = (remaining - saved).max(0.0);
        out.push(saved);
    }
    out
}

/// A stand rate as priced: as measured, standing before a verdict (the
/// prior, [`Regime`]).
fn rate(stand: Option<f64>) -> f64 {
    let stand = stand.unwrap_or(1.);
    assert!((0. ..=1.).contains(&stand), "a stand rate: {stand}");
    stand
}

impl PathTerm {
    /// `(U(k) + W(k))·t` on this term, at `needed` misses a token at depth
    /// `k`, of a decode form `depths` deep: a front pass's, which emits one.
    fn time(&self, needed: f64, k: usize, depths: usize) -> f64 {
        self.read(needed, depths) + sum(&self.wasted.front[..=k])
    }

    /// `U·t` on this term, at `needed` misses a token emitted, of a decode
    /// form `depths` deep.
    fn read(&self, needed: f64, depths: usize) -> f64 {
        assert!(self.wasted.front.len() == depths && self.wasted.verify.len() == depths && self.seconds >= 0., "a term priced at every depth: {self:?}");
        needed * self.seconds
    }
}

/// Waste's seconds over depths, an unmeasured depth's as none (its bound,
/// [`Regime`]).
fn sum(wasted: &[Option<f64>]) -> f64 {
    wasted.iter().map(|wasted| wasted.unwrap_or(0.)).sum()
}

/// The single owner of speculative transfer admission and demand-miss stall
/// pricing across any streaming path (`PathKind::Drive` for NVMe -> RAM and
/// `PathKind::Link` for RAM / peer -> VRAM), evaluated purely on measured
/// quantities (`terms`, `line`, `demand_stall`, `plain_stall`).
///
/// Issuing a speculative transfer of `bytes` consumes pipelined path bandwidth
/// `t_bw = b / P_peak` (`ReadLine::transfer_seconds`). Given `idle` seconds
/// of remaining idle compute / draft-window slack, `overlap = min(t_bw, idle)`
/// is hidden behind compute, leaving net critical-path cost `w_net = (t_bw - overlap)`
/// when `path` (or any shared [`crate::ContentionDomain`] such as Host DDR5)
/// binds (`Terms::binds_path`) and `0` otherwise. If the expert is used
/// (probability `p`), it avoids a demand stall `s_demand`. Expected step time
/// decreases iff `w_net - p * s_demand <= 0`, i.e. `p >= (w_net / s_demand).min(1.0)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PathAdmission {
    pub path: PathKind,
    pub terms: Terms,
    pub line: Option<ReadLine>,
    pub demand_stall: Option<f64>,
    pub plain_stall: Option<f64>,
    /// Measured host DDR transfer time per byte (`1 / B_joint` or `1 / B_mem`,
    /// seconds/byte) on discrete hosts; `None` on unified memory or before
    /// host memory lines are observed. Used to price actual DDR contention of
    /// `PathKind::Drive` landings (`bytes / B_host`) when `host_memory_binds()`.
    pub host_memory_secs_per_byte: Option<f64>,
}

/// Backward-compatible alias for [`PathAdmission`].
pub type ReadAdmission = PathAdmission;

impl PathAdmission {
    /// Construct a Drive-path (`NVMe -> RAM`) admission pricer.
    pub fn drive(terms: Terms, line: Option<ReadLine>, demand_stall: Option<f64>, plain_stall: Option<f64>) -> Self {
        Self { path: PathKind::Drive, terms, line, demand_stall, plain_stall, host_memory_secs_per_byte: None }
    }

    /// Construct a Link-path (`RAM / peer -> VRAM`) admission pricer.
    pub fn link(terms: Terms, line: Option<ReadLine>, demand_stall: Option<f64>, plain_stall: Option<f64>) -> Self {
        Self { path: PathKind::Link, terms, line, demand_stall, plain_stall, host_memory_secs_per_byte: None }
    }

    /// Attach the measured host DDR transfer time per byte (`1 / B_host`).
    pub fn with_host_memory_secs_per_byte(mut self, secs_per_byte: Option<f64>) -> Self {
        self.host_memory_secs_per_byte = secs_per_byte.filter(|&s| s.is_finite() && s > 0.0);
        self
    }

    /// Host DDR transfer time `bytes / B_host` (`0.0` on unified memory or
    /// before measured).
    pub fn host_memory_seconds(&self, bytes: u64) -> f64 {
        self.host_memory_secs_per_byte.map_or(0.0, |spb| bytes as f64 * spb)
    }

    /// Pipelined marginal bandwidth time `t_bw = b / P_peak` for `bytes`
    /// (`0.0` before the path line is measured).
    pub fn transfer_seconds(&self, bytes: u64) -> f64 {
        self.line.map_or(0.0, |line| line.transfer_seconds(bytes as f64))
    }

    /// Whether this path (via its own transport domain or a shared physical
    /// contention domain such as Host DDR5) is the binding resource.
    pub fn binds(&self) -> bool {
        self.terms.binds_path(self.path)
    }

    /// Whether the shared `ContentionDomain::HostMemory` (DDR5) is itself a
    /// binding resource (`terms.time() > 0.0 && terms.memory >= terms.time()`).
    pub fn host_memory_binds(&self) -> bool {
        let peak = self.terms.time();
        peak > 0.0 && self.terms.memory >= peak
    }

    /// Whether the `PathKind::Drive` transport itself (NVMe / storage) is the
    /// binding resource (`terms.time() > 0.0 && terms.drive >= terms.time()`).
    ///
    /// Distinct from [`Self::binds`], which is also true when a shared
    /// `ContentionDomain::HostMemory` (DDR5) binds while the drive itself
    /// still has idle overlap headroom during non-drive pass time.
    pub fn drive_binds(&self) -> bool {
        let peak = self.terms.time();
        peak > 0.0 && self.terms.drive >= peak
    }

    /// Whether exposed synchronous demand misses on this path are actively
    /// parking decode steps (`demand_stall > 0.0`), even when pipelined
    /// `terms.drive < terms.compute`.
    pub fn has_exposed_stall(&self) -> bool {
        self.demand_stall.is_some_and(|s| s > 0.0)
    }

    /// Remaining idle overlap window across `rem_layers` of `layers` when this
    /// path (including any shared contention domain such as HostMemory) has
    /// genuine compute slack: `0.0` when `self.binds()` or `layers == 0`, else
    /// `(rem_layers as f64 / layers as f64) * self.slack_seconds()`.
    pub fn shared_idle_window(&self, rem_layers: usize, layers: usize) -> f64 {
        if self.binds() || layers == 0 {
            0.0
        } else {
            (rem_layers as f64 / layers as f64) * self.slack_seconds()
        }
    }

    /// Per-step idle path slack `(T - path_term).max(0.0)` where `T = terms.time()`
    /// is the full overlapped pass duration (`max(compute, drive, link, cpu, memory)`):
    /// `0.0` whenever `self.binds()` (including when `drive_binds()` or
    /// `host_memory_binds()`), and positive whenever another resource (such as
    /// GPU compute or PCIe link DMA) dominates the pass and leaves this path
    /// idle headroom to overlap speculative reads.
    pub fn slack_seconds(&self) -> f64 {
        (self.terms.time() - self.terms.path_term(self.path)).max(0.0)
    }

    /// Per-layer idle path slack `((T - path_term).max(0.0)) / L` (`0.0` when
    /// `layers == 0` or the path binds).
    pub fn layer_idle(&self, layers: usize) -> f64 {
        if layers == 0 {
            0.0
        } else {
            self.slack_seconds() / layers as f64
        }
    }

    /// Maximum speculative prefetch bytes per step that fit inside the idle
    /// path slack without pushing `(U + W) * t_bw` past `T = terms.time()`:
    /// `B_budget = (T - path_term).max(0.0) * P_peak`
    /// (`0` when the path binds or before `line` is measured).
    pub fn prefetch_byte_budget(&self) -> u64 {
        let slack = self.slack_seconds();
        if slack <= 0.0 {
            return 0;
        }
        let Some(line) = self.line else {
            return 0;
        };
        let secs_per_byte = line.seconds_per_byte();
        if secs_per_byte <= 0.0 {
            return 0;
        }
        let bytes = (slack / secs_per_byte).floor();
        if bytes.is_finite() && bytes > 0.0 {
            bytes.min(u64::MAX as f64) as u64
        } else {
            0
        }
    }
}

/// Typed byte count crossing the speculative-read admission boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Bytes(pub u64);

impl Bytes {
    pub const ZERO: Self = Self(0);

    #[inline]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Typed duration (or signed critical-path saving) in seconds crossing the
/// speculative-read admission boundary. Inner value is private so callers
/// cannot bypass finiteness / non-negativity constructors.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Seconds(f64);

impl Seconds {
    pub const ZERO: Self = Self(0.0);

    #[inline]
    pub fn new(seconds: f64) -> Self {
        assert!(seconds.is_finite(), "seconds must be finite, got {seconds}");
        Self(seconds)
    }

    #[inline]
    pub fn non_negative(seconds: f64) -> Self {
        assert!(
            seconds.is_finite() && seconds >= 0.0,
            "seconds must be finite and non-negative, got {seconds}"
        );
        Self(seconds)
    }

    #[inline]
    pub const fn as_f64(self) -> f64 {
        self.0
    }

    #[inline]
    pub fn is_positive(self) -> bool {
        self.0 > 0.0
    }
}

/// Typed throughput in bytes per second. Inner value is private and guaranteed
/// finite and strictly positive by [`Self::new`].
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct BytesPerSecond(f64);

impl BytesPerSecond {
    #[inline]
    pub fn new(bps: f64) -> Option<Self> {
        (bps.is_finite() && bps > 0.0).then_some(Self(bps))
    }

    #[inline]
    pub const fn as_f64(self) -> f64 {
        self.0
    }

    #[inline]
    pub fn to_seconds_per_byte(self) -> SecondsPerByte {
        SecondsPerByte(1.0 / self.0)
    }
}

/// Typed marginal wire time in seconds per byte (`1 / BytesPerSecond`). Inner
/// value is private and guaranteed finite and non-negative by [`Self::new`].
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct SecondsPerByte(f64);

impl SecondsPerByte {
    #[inline]
    pub fn new(spb: f64) -> Option<Self> {
        (spb.is_finite() && spb >= 0.0).then_some(Self(spb))
    }

    #[inline]
    pub const fn as_f64(self) -> f64 {
        self.0
    }

    #[inline]
    pub fn for_bytes(self, bytes: Bytes) -> Seconds {
        Seconds::non_negative(bytes.0 as f64 * self.0)
    }
}

/// Executor-owned snapshot of a streaming path's remaining idle window and
/// already-queued mandatory + speculative wire service.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PathQueueSnapshot {
    /// Remaining idle window on the path (e.g. `DraftWindow` or measured
    /// inter-layer compute gap when no active demand reads occupy the path).
    pub idle_window: Seconds,
    /// Total remaining wire service of ALL unfinished inbound reads on the
    /// path (both active mandatory demand and already-issued speculative reads,
    /// each counted once).
    pub queued_service: Seconds,
}

impl PathQueueSnapshot {
    #[inline]
    pub fn new(idle_window: Seconds, queued_service: Seconds) -> Self {
        assert!(idle_window.0 >= 0.0 && queued_service.0 >= 0.0);
        Self { idle_window, queued_service }
    }

    /// Remaining free slack after all already-queued mandatory and speculative
    /// service drains (`(idle_window - queued_service).max(0.0)`).
    #[inline]
    pub fn free_slack(&self) -> Seconds {
        Seconds((self.idle_window.0 - self.queued_service.0).max(0.0))
    }

    /// Consume `service` seconds of newly-admitted speculative wire time.
    #[inline]
    pub fn consume(&mut self, service: Seconds) {
        assert!(service.0.is_finite() && service.0 >= 0.0);
        self.queued_service = Seconds(self.queued_service.0 + service.0);
    }
}

/// Expected critical-path stall saved by avoiding one demand miss of
/// `bytes`: live `demand_stall`, falling back to `plain_stall` (so 100%
/// prefetch hit rate never collapses to `break_even == 1.0`), then to the
/// unpipelined path transfer time `λ + b / P_peak`.
impl PathAdmission {
    /// Whether `PathKind::Drive` exceeds GPU compute (`drive >= compute`) with
    /// live exposed per-layer demand stalls (`demand_stall > 0`), even when
    /// another transport (e.g. PCIe H2D `link` on discrete CUDA) is even larger
    /// than `drive` so `self.binds()` is false.
    pub fn drive_exceeds_compute(&self) -> bool {
        self.path == PathKind::Drive
            && self.terms.drive > 0.0
            && self.terms.drive >= self.terms.compute
            && self.demand_stall.is_some_and(|s| s > 0.0)
    }

    /// Unhidden critical-path service in seconds incurred by issuing a
    /// speculative transfer of `bytes` given `free_slack`:
    /// - `0.0` when `!self.binds() && !self.drive_exceeds_compute()`.
    /// - Otherwise `w_path.max(w_mem)` where `w_path = (t_bw - min(t_bw, free_slack))`
    ///   is the unhidden wire transfer on this path and `w_mem` is the
    ///   unavoidable shared `HostMemory` bus service when `PathKind::Drive`
    ///   shares a binding `ContentionDomain::HostMemory`.
    pub fn unhidden_service_seconds(&self, bytes: Bytes, free_slack: Seconds) -> Seconds {
        let free_slack = Seconds::non_negative(free_slack.0);
        if !self.binds() && !self.drive_exceeds_compute() {
            return Seconds::ZERO;
        }
        let t_bw = self.transfer_seconds(bytes.0);
        let w_path = (t_bw - t_bw.min(free_slack.0)).max(0.0);
        let w_mem = if self.path == PathKind::Drive && self.host_memory_binds() {
            self.host_memory_seconds(bytes.0)
        } else {
            0.0
        };
        Seconds::non_negative(w_path.max(w_mem))
    }

    /// Expected critical-path stall saved by avoiding one demand miss of
    /// `bytes`: live `demand_stall`, falling back to `plain_stall` (so 100%
    /// prefetch hit rate never collapses to `break_even == 1.0`), then to the
    /// unpipelined path transfer time `λ + b / P_peak`.
    pub fn effective_stall(&self, bytes: u64) -> Option<f64> {
        self.demand_stall
            .or(self.plain_stall)
            .or_else(|| self.line.map(|line| line.seconds(bytes)))
    }

    /// Single-owner signed expected critical-path saving in seconds of issuing
    /// a speculative read of `bytes` with calibrated hit probability `p`,
    /// compared against waiting for demand, given `free_slack` seconds of
    /// remaining idle path time:
    ///
    ///   `saving = p * s_demand - w_net`  (when `self.binds()`)
    ///   `saving = p * (s_demand + w_net) - w_net`  (when `!self.binds() && self.drive_exceeds_compute()`)
    ///
    /// where `w_net = self.unhidden_service_seconds(bytes, free_slack)` is the
    /// unhidden critical-path service consumed on the binding resource whether
    /// the read hits or misses (conservation of bytes), and `s_demand` is
    /// `effective_stall(bytes)`.
    ///
    /// Both [`Self::admits`] and [`Self::break_even`] are derived directly from
    /// this single score.
    pub fn expected_saving_seconds(&self, p: f64, bytes: Bytes, free_slack: Seconds) -> Seconds {
        let p = p.clamp(0.0, 1.0);
        let w_net = self.unhidden_service_seconds(bytes, free_slack).0;
        let s_demand = self
            .effective_stall(bytes.0)
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(0.0);
        if !self.binds() && self.drive_exceeds_compute() {
            Seconds::new(p * (s_demand + w_net) - w_net)
        } else {
            Seconds::new(p * s_demand - w_net)
        }
    }

    /// Single-owner signed expected critical-path saving normalized into
    /// miss-equivalent uses (`expected_saving_seconds / s_demand`), for
    /// victim-eviction comparison in `Directory::claim_carryover`.
    ///
    /// Strictly positive iff `expected_saving_seconds(p, bytes, free_slack) > 0`
    /// (and `p > 0.0`).
    pub fn expected_saving_uses(&self, p: f64, bytes: Bytes, free_slack: Seconds) -> f64 {
        let p = p.clamp(0.0, 1.0);
        if p <= 0.0 {
            return 0.0;
        }
        let w_net = self.unhidden_service_seconds(bytes, free_slack).0;
        if w_net == 0.0 {
            return p;
        }
        match self.effective_stall(bytes.0) {
            Some(s_demand) if s_demand.is_finite() && s_demand > 0.0 => {
                self.expected_saving_seconds(p, bytes, free_slack).0 / s_demand
            }
            _ => -1.0,
        }
    }

    /// Minimum hit probability `p ∈ [0.0, 1.0]` at which issuing a speculative
    /// read of `bytes` achieves `expected_saving_seconds >= 0.0`, derived from
    /// [`Self::expected_saving_seconds`].
    ///
    /// Returns `None` when the read is **never profitable** even at `p = 1.0`
    /// (unhidden critical-path service `w_net` strictly exceeds `s_demand`, or
    /// `s_demand <= 0.0` while `w_net > 0.0`). Never clamps an unprofitable
    /// ratio down to `1.0`.
    pub fn break_even(&self, bytes: Bytes, free_slack: Seconds) -> Option<f64> {
        let w_net = self.unhidden_service_seconds(bytes, free_slack).0;
        if w_net == 0.0 {
            return Some(0.0);
        }
        match self.effective_stall(bytes.0) {
            Some(s_demand) if s_demand.is_finite() && s_demand > 0.0 => {
                if !self.binds() && self.drive_exceeds_compute() {
                    Some(w_net / (s_demand + w_net))
                } else if w_net <= s_demand {
                    Some(w_net / s_demand)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Whether a speculative transfer of `bytes` used with probability `p` is
    /// admitted given `free_slack` seconds of remaining idle path time:
    /// exact single-owner decision `break_even(bytes, free_slack).is_some_and(|be| p >= be)`.
    /// Rejects `p = 1.0` whenever `w_net > s_demand` (`break_even == None`).
    pub fn admits(&self, p: f64, bytes: Bytes, free_slack: Seconds) -> bool {
        let p = p.clamp(0.0, 1.0);
        self.break_even(bytes, free_slack).is_some_and(|be| p >= be)
    }

    /// One-shot latency `λ` of this path's measured `ReadLine` (`Seconds::ZERO`
    /// before the line is measured). Used by `executor` once when starting from
    /// an empty queue, never summed across pipelined reads.
    pub fn latency_seconds(&self) -> Seconds {
        Seconds::non_negative(self.line.map_or(0.0, |line| line.latency_seconds()))
    }
}

impl PathAdmission {

    /// Critical-path stall of `reads` demand misses fetched together at a
    /// layer (`reads * demand_stall.or(plain_stall).unwrap_or(0.0)`).
    ///
    /// # Panics
    /// Where `reads` is non-finite or negative.
    pub fn layer_stall(&self, reads: f64) -> f64 {
        assert!(reads.is_finite() && reads >= 0.0, "layer_stall reads must be finite and non-negative, got {reads}");
        reads * self.demand_stall.or(self.plain_stall).unwrap_or(0.0)
    }
}
