//! Placement: the one ranking of what the bank holds, and the one owner of
//! how a group's records are split across its layers (`designs/streamed-decode-ranking.md`
//! §3.4, §3.7). It decides every residency choice (the store's demand victims,
//! its reserve's and a shrink's, a prompt group's seeds; beside a host tier
//! the bank's promotions and their victims), and prices every bank size
//! (`Stack`'s miss curve). A tier that covers every expert keeps them all, so
//! it reads them in the order the steps need them, by layer and index
//! (`Directory::cover_order`), with no choice for the ranking to make.
//!
//! Each tier's turnover `τ` and tokens per decode step `ā` come from their
//! single owner (`horizon::Time`), and front-row stand rates `r_f` from their
//! single owner (`interest::Stands`). Each layer's routing calibration
//! (`calibration::Calibration`) maintains O(1)-memory epoch-windowed tables
//! (`route`, `fell`, `history`, `far`) ordered by route/history position with
//! tie-class spreading.
//!
//! An expert's expected uses within `τ` tokens (`Expected { n, s }`, both
//! finite by construction) are computed via the exact first-fall decomposition
//! over the latest step's front rows `1..=d` for leads `g ≤ L = DEPTHS` and
//! the calibrated history rate `p_∞` past `L` (A1), with `S = Σ_{h ≤ τ/ā} N_h`
//! breaking ties in favour of sooner uses. At `Horizon::Unbounded` (an
//! observer before the first move, or a prompt seed before any decode step),
//! `Expected` carries the exact `τ → ∞` limit order `(p_∞, Σ_{g ≤ L} (p_g − p_∞))`.
//!
//! Shadows of the bank at every depth of foresight (`shadows::Shadows`) run on
//! true routes `BEHIND` steps behind the log, tracking `U_shadow(j)` and the
//! frozen gap `Δ_j = U_real − U_shadow(j)` with its age (A9).

mod calibration;
mod history;
mod shadows;

use calibration::Calibration;
use history::History;
pub(crate) use shadows::{Delta, Gap, ShadowFeed, Shadows};

use super::directory::RoutedRead;
use super::horizon::{self, Reader, Tier};
use super::interest::Stands;
use super::watcher::Step;
use super::yielding::Yielding;
use super::DEPTHS;
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, MutexGuard};

/// What a read logged into the ranking is evidence of: a decode step's
/// reads, whose outcomes calibrate decode reuse, or a prompt group's union,
/// which seeds the `prompt` table and is never a decode outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evidence {
    Decode,
    Prompt,
}

/// How a target decode read obtains its position on the target token
/// [`horizon::Clock`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TargetClock {
    /// Pre-captured while the step was still live on `Clock`'s ring.
    Stamped(horizon::Tokens),
    /// Look up `read.sequence` via strict `Clock::at(step)` (panics if missing).
    Lookup,
}

/// Typed domain and clock sample for a read entering [`Reuse`].
///
/// `TargetDecode` and `DraftDecode` share the exact same ranking, history,
/// calibration, and pool-accounting path, while only `TargetDecode` and
/// `Prompt` carry a target clock sample for [`shadows::Shadows`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReadKind {
    /// Target decode or grouped target verify step on the target token clock.
    TargetDecode(TargetClock),
    /// Banked draft decode step (`StepRoute::DraftDecode`): updates shared
    /// ranking/accounting without touching the target token clock or shadows.
    DraftDecode,
    /// Prompt-phase read (`Tokens::ZERO` on the shadow feed).
    Prompt,
}

impl ReadKind {
    fn evidence(self) -> Evidence {
        match self {
            Self::TargetDecode(_) | Self::DraftDecode => Evidence::Decode,
            Self::Prompt => Evidence::Prompt,
        }
    }
}

/// A step's rows at one layer as placement reads them: each row's depth (0
/// an exact row's, `j` a guessed row's routing the token `j` past its
/// exact row's), whether its guessed rows are verify rows (`verifies`, a
/// pass's rows being of one form), how many each chooses, and each
/// expert's prior `π` and choice indicator per row, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    pub(super) experts: usize,
    pub(super) choices: usize,
    pub(super) depths: Vec<u8>,
    /// Number of token rows contributing to this sample (`depths.len()` for
    /// per-row `Rows::of`; `sum(count) / choices` for `Rows::union`).
    pub(super) contributing_rows: f64,
    pub(super) verifies: bool,
    pub(super) priors: Vec<f32>,
    pub(super) chosen: Vec<bool>,
}

impl Rows {
    /// The rows of `keys`, `[rows, E]` row-major, each row's selection key
    /// of every expert as its route ranked them (a NaN as −∞, ties to the
    /// higher expert), each choosing `choices`, their depths `depths`. A
    /// row's prior of an expert is its key's share of the row's keys,
    /// scaled to the row's `K` choices (the fused form's softmax
    /// probability `K·p`, the general form's biased score as the route
    /// selects by it), at most 1.
    pub fn of(choices: usize, depths: &[u8], keys: &[f32]) -> Self {
        assert!(!depths.is_empty() && keys.len().is_multiple_of(depths.len()), "{} keys of {} rows", keys.len(), depths.len());
        let experts = keys.len() / depths.len();
        assert!(choices > 0 && choices <= experts, "a row chooses {choices} of {experts}");
        let mut priors = vec![0.0f32; keys.len()];
        let mut chosen = vec![false; keys.len()];
        let mut order = (0..experts).collect::<Vec<_>>();
        for (row, keys) in keys.chunks(experts).enumerate() {
            let key = |expert: usize| if keys[expert].is_nan() { f32::NEG_INFINITY } else { keys[expert] };
            order.sort_unstable_by(|&left, &right| key(right).total_cmp(&key(left)).then(right.cmp(&left)));
            let row_chosen = &mut chosen[row * experts..][..experts];
            for &expert in &order[..choices] {
                row_chosen[expert] = true;
            }
            let mass = keys.iter().map(|&key| f64::from(key.max(0.0))).sum::<f64>();
            let row_priors = &mut priors[row * experts..][..experts];
            if mass > 0.0 {
                for (prior, &key) in row_priors.iter_mut().zip(keys) {
                    *prior = (choices as f64 * f64::from(key.max(0.0)) / mass).min(1.0) as f32;
                }
            } else {
                // No key above zero: the choice is all the row says.
                for &expert in &order[..choices] {
                    row_priors[expert] = 1.0;
                }
            }
        }
        Self {
            experts,
            choices,
            contributing_rows: depths.len() as f64,
            depths: depths.to_vec(),
            verifies: false,
            priors,
            chosen,
        }
    }

    /// A prompt group's union of `experts` experts, whose keys are unknown:
    /// each routed expert's choices `routed` over the group's rows, its
    /// prior its share of them scaled to a row's `choices`, the prompt's
    /// own rate of choosing it.
    pub fn union(experts: usize, choices: usize, routed: &[(usize, u32)]) -> Self {
        let total = routed.iter().map(|&(_, count)| f64::from(count)).sum::<f64>();
        let contributing_rows = if choices > 0 && total > 0.0 {
            (total / choices as f64).max(1.0)
        } else {
            1.0
        };
        let mut priors = vec![0.0f32; experts];
        let mut chosen = vec![false; experts];
        for &(expert, count) in routed {
            chosen[expert] = true;
            if total > 0.0 {
                priors[expert] = (choices as f64 * f64::from(count) / total).min(1.0) as f32;
            }
        }
        Self {
            experts,
            choices,
            depths: vec![0],
            contributing_rows,
            verifies: false,
            priors,
            chosen,
        }
    }

    /// Mask out any expert outside `[start, end)` after true top-`k` / softmax
    /// scoring so EP-sharded ranks record exact probabilities for owned experts
    /// and never pollute `History`, `Calibration`, or `Reuse` with unowned ones.
    pub(crate) fn restrict_owned(&mut self, start: usize, end: usize) {
        let rows = self.depths.len();
        let experts = self.experts;
        for row in 0..rows {
            let base = row * experts;
            for expert in 0..experts {
                if !(start..end).contains(&expert) {
                    self.priors[base + expert] = 0.0;
                    self.chosen[base + expert] = false;
                }
            }
        }
    }

    /// Effective number of token rows that contributed to this sample (at least 1).
    pub(super) fn contributing_rows(&self) -> f64 {
        self.contributing_rows.max(1.0)
    }

    pub(super) fn experts(&self) -> usize {
        self.experts
    }

    pub(super) fn verifies(&self) -> bool {
        self.verifies
    }

    pub(super) fn deepest(&self) -> u8 {
        self.depths.iter().copied().max().unwrap_or(0)
    }

    pub(super) fn has_depth(&self, depth: u8) -> bool {
        self.depths.contains(&depth)
    }

    /// Number of rows in this layer's routing keys.
    pub(in crate::experts) fn row_count(&self) -> usize {
        self.depths.len()
    }

    /// Chosen expert indices of row `row` (`0..self.row_count()`), ascending.
    pub(in crate::experts) fn row_experts(&self, row: usize) -> Vec<usize> {
        let start = row * self.experts;
        self.chosen[start..start + self.experts]
            .iter()
            .enumerate()
            .filter_map(|(expert, &picked)| picked.then_some(expert))
            .collect()
    }

}

/// A decode step's selection keys as its routes wrote them
/// (`streaming_words.seismic`'s keys): `K` choices a row, each row's depth
/// (0 an exact row's, `j` a guessed row's of a request whose exact row is
/// in the step `j` positions before it), whether its guessed rows are
/// verify rows, each request's and its first exact row's position, and
/// per streamed layer every row's key of every expert, `[rows, E]`
/// row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct StepKeys {
    pub choices: usize,
    pub depths: Vec<u8>,
    pub verifies: bool,
    pub positions: Arc<[(u64, u64)]>,
    pub layers: Vec<Vec<f32>>,
    /// Per-layer static EP owned expert range `[start, end)` on `P >= 2` ranks;
    /// `None` when unsharded (`P = 1`).
    pub layer_owned: Option<Arc<[Option<(usize, usize)>]>>,
}

impl StepKeys {
    /// `layer`'s rows as placement reads them ([`Rows::of`]), masked to this
    /// rank's statically owned expert range when EP-sharded.
    pub fn rows(&self, layer: usize) -> Rows {
        let mut rows = Rows { verifies: self.verifies, ..Rows::of(self.choices, &self.depths, &self.layers[layer]) };
        if let Some((start, end)) = self
            .layer_owned
            .as_deref()
            .and_then(|ranges| ranges.get(layer).copied().flatten())
        {
            rows.restrict_owned(start, end);
        }
        rows
    }

    /// Filter `self` to only rows where `keep[row]` is true, stripping rejected
    /// speculative draft rows past the verify verdict's `accepted` count.
    pub fn filter_rows(&self, keep: &[bool]) -> Self {
        assert_eq!(keep.len(), self.depths.len(), "keep mask length {} != rows {}", keep.len(), self.depths.len());
        let row_count = self.depths.len();
        let depths: Vec<u8> = self
            .depths
            .iter()
            .zip(keep)
            .filter_map(|(&depth, &k)| k.then_some(depth))
            .collect();
        let layers: Vec<Vec<f32>> = self
            .layers
            .iter()
            .map(|layer_keys| {
                if layer_keys.is_empty() || row_count == 0 {
                    return Vec::new();
                }
                let experts = layer_keys.len() / row_count;
                let mut out = Vec::with_capacity(depths.len() * experts);
                for (row, &k) in keep.iter().enumerate() {
                    if k {
                        out.extend_from_slice(&layer_keys[row * experts..(row + 1) * experts]);
                    }
                }
                out
            })
            .collect();
        Self {
            choices: self.choices,
            depths,
            verifies: self.verifies,
            positions: self.positions.clone(),
            layers,
            layer_owned: self.layer_owned.clone(),
        }
    }
}

/// An expert's expected uses (design §3.4), the rank's key before its last
/// read, both finite by construction. At a finite `τ`: `n = N`, its expected
/// uses within `τ`, and `s = S = Σ_{h ≤ τ/ā} N_h`, its uses within every
/// shorter horizon summed (the sooner use kept). At
/// [`horizon::Horizon::Unbounded`]: `N`'s exact `τ → ∞` limit order,
/// `n = p_∞` and `s = Σ_{g ≤ L} (p_g − p_∞)`. Expectations taken at different
/// horizons are never compared.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Expected {
    n: f64,
    s: f64,
}

impl Expected {
    /// Zero expected uses.
    pub(super) const ZERO: Self = Self { n: 0.0, s: 0.0 };

    /// Panics where `n` or `s` is not finite: an invariant violation
    /// (design §1 bar 3).
    pub fn new(n: f64, s: f64) -> Self {
        assert!(n.is_finite() && s.is_finite(), "non-finite Expected({n}, {s})");
        let n = if n == 0.0 { 0.0 } else { n };
        let s = if s == 0.0 { 0.0 } else { s };
        Self { n, s }
    }

    /// `N` (or `p_∞` at the limit order): what a promotion's earning reads at
    /// `τ_0` (`Directory::earning`).
    pub fn uses(self) -> f64 {
        self.n
    }

    /// `S` (or `Σ_{g ≤ L} (p_g − p_∞)` at the limit order): the sooner-use
    /// tie-break.
    pub fn sooner(self) -> f64 {
        self.s
    }

    /// Scale expected uses by `visits` (the physical stack's logical visit
    /// frequency per decode step, `>= 1`) so looped stacks earn capacity
    /// proportional to marginal expected uses per charged byte.
    pub fn scaled(self, visits: usize) -> Self {
        assert!(visits >= 1, "visit count must be positive");
        if visits == 1 {
            return self;
        }
        let scale = visits as f64;
        Self::new(self.n * scale, self.s * scale)
    }

    /// Normalize expected uses by `footprint` (record byte size or granule
    /// count) so pooled eviction ranks by hits-per-byte
    /// (`expert-streaming.md` §5 & §7).
    pub fn normalized(self, footprint: u64) -> Self {
        assert!(footprint > 0, "record footprint must be positive");
        if footprint == 1 {
            return self;
        }
        let inv = 1.0 / footprint as f64;
        Self::new(self.n * inv, self.s * inv)
    }

    /// Add an intra-step (same-step, lead 0) expected use `same_step` ∈ [0, 1]
    /// from an earlier visit of the same physical stack in the current step.
    pub(super) fn with_same_step(self, same_step: f64, horizon: horizon::Horizon, a_bar: f64) -> Self {
        if same_step == 0.0 {
            return self;
        }
        assert!(same_step.is_finite() && (0.0..=1.0).contains(&same_step), "invalid same-step probability {same_step}");
        match horizon {
            horizon::Horizon::Tokens(tau) => {
                let m = (tau.get() / a_bar).floor();
                Self::new(self.n + same_step, self.s + (m + 1.0) * same_step)
            }
            horizon::Horizon::Unbounded => Self::new(self.n, self.s + same_step),
        }
    }
}

impl Eq for Expected {}

impl PartialOrd for Expected {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Lexicographic `(n, s)`, least first.
impl Ord for Expected {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.n.total_cmp(&other.n).then(self.s.total_cmp(&other.s))
    }
}

/// An expert's rank, least first: its expected uses `(N, S)`, then its last
/// read, so experts nothing tells apart rank by what was read later. The one
/// order every choice of what to keep compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Rank {
    expected: Expected,
    last: Option<Step>,
}

impl Rank {
    pub(super) fn new(expected: Expected, last: Option<Step>) -> Self {
        Self { expected, last }
    }

    /// The step that last read the expert, if one has.
    pub fn last(self) -> Option<Step> {
        self.last
    }

    pub(super) fn expected(self) -> Expected {
        self.expected
    }
}

/// An absent expert candidate for cross-burst / idle-window foresight
/// (`Reuse::next_step_candidates`), carrying its live-calibrated next-step
/// probability `p_next` (`lead_probs[0]`) alongside its full-turnover `Rank`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NextCandidate {
    pub layer: usize,
    pub expert: usize,
    pub p_next: f64,
    pub rank: Rank,
}

/// A read the ranking has not logged yet: its step (a decode landing's, or
/// a running prompt group's latest). Later reads order after earlier ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Unlogged {
    pub step: Step,
}

impl Unlogged {
    pub fn at(step: Step) -> Self {
        Self { step }
    }
}

/// The share of whole lead `g ≥ 1` within a horizon of `horizon_steps = τ / ā`
/// decode steps: whole to its last whole lead, the fraction of the next.
pub(super) fn share(horizon_steps: f64, g: usize) -> f64 {
    (horizon_steps - (g - 1) as f64).clamp(0.0, 1.0)
}

/// Conditional front-row stand rates `r_f` for `f = 1..DEPTHS` (0-indexed:
/// `rates[f - 1] = r_f`).
pub(super) type StandRates = [f64; DEPTHS - 1];

/// Read conditional front-row stand rates `r_1..r_{DEPTHS-1}` from `stands`.
/// Unjudged depths read their bound 1.0 (design §3.3).
///
/// Must NOT be called while holding `horizon::Time::lock()`, as
/// `Stands::front_rates` acquires that lock internally.
pub(super) fn front_rates(stands: &Stands) -> StandRates {
    stands.front_rates()
}

/// First-fall decomposition of `p_g` for `g = 1..=DEPTHS` (design §3.4):
///
/// `p_g = Σ_{f=1}^{min(g,d)} σ_{f-1} (1 − r_f) · Fell_{g-f+1}(c_{f-1}) + σ_{min(g,d)} · E_g`
///
/// where `E_g = [row g chose e]` for `g ≤ d`, else `Route_{g-d}(c_d)`.
pub(super) fn lead_probs(
    calibration: &Calibration,
    expert: usize,
    rates: &StandRates,
    epoch: u64,
) -> [f64; DEPTHS] {
    lead_probs_for(calibration, expert, rates, epoch, Tier::COMPUTE)
}

/// [`lead_probs`] parameterized by `tier` so host-tier rankings fall back to
/// the host-tier (`V + H`) history calibration table when a separate host tier
/// exists.
pub(super) fn lead_probs_for(
    calibration: &Calibration,
    expert: usize,
    rates: &StandRates,
    epoch: u64,
    tier: Tier,
) -> [f64; DEPTHS] {
    let form = calibration.latest_form().unwrap_or(calibration::Form::Front);
    let d = calibration.latest_front_depth();
    assert!(d < DEPTHS, "front depth {d} must be below DEPTHS ({DEPTHS})");
    if d == 0 {
        return std::array::from_fn(|index| calibration.route_prob_for(form, index + 1, 0, expert, epoch, tier));
    }
    let mut sigma = [1.0f64; DEPTHS];
    let mut fall_weight = [0.0f64; DEPTHS - 1];
    for f in 1..=d {
        let r_f = rates[f - 1];
        fall_weight[f - 1] = sigma[f - 1] * (1.0 - r_f);
        sigma[f] = sigma[f - 1] * r_f;
    }
    std::array::from_fn(|index| {
        let g = index + 1;
        let m = g.min(d);
        let mut p = 0.0;
        for f in 1..=m {
            let w = fall_weight[f - 1];
            if w > 0.0 {
                p += w * calibration.fell_prob(g - f + 1, f - 1, expert, epoch);
            }
        }
        if sigma[m] > 0.0 {
            let e_g = if g <= d {
                f64::from(u8::from(calibration.row_chose(g, expert)))
            } else {
                calibration.route_prob_for(form, g - d, d, expert, epoch, tier)
            };
            p += sigma[m] * e_g;
        }
        p.clamp(0.0, 1.0)
    })
}

/// Aggregate per-lead probabilities `probs` (`g = 1..=DEPTHS`) and history rate
/// `p_inf` (`g > DEPTHS`, A1) into [`Expected`] at `horizon` and `a_bar`, with
/// an optional single-lead replacement `(g_0, p)` (used for [`Unlogged`] with
/// `p = 1.0` and [`Reuse::expected_with`] with the ledger's `p`).
///
/// Closed-form O(L) evaluation: no loop over `τ`.
pub(super) fn expected_from(
    probs: [f64; DEPTHS],
    p_inf: f64,
    horizon: horizon::Horizon,
    a_bar: f64,
    override_lead: Option<(usize, f64)>,
) -> Expected {
    assert!(a_bar.is_finite() && a_bar > 0.0, "invalid tokens per step {a_bar}");
    assert!(p_inf.is_finite() && (0.0..=1.0).contains(&p_inf), "invalid history rate {p_inf}");
    let delta = override_lead.map(|(lead, p)| {
        assert!(lead >= 1, "lead must be at least 1");
        assert!(p.is_finite() && (0.0..=1.0).contains(&p), "invalid override probability {p}");
        let old = if lead <= DEPTHS { probs[lead - 1] } else { p_inf };
        (lead, p - old)
    });
    match horizon {
        horizon::Horizon::Tokens(tau) => {
            let h_steps = tau.get() / a_bar;
            let m = h_steps.floor();
            let mut n = (h_steps - DEPTHS as f64).max(0.0) * p_inf;
            let tail = (m - DEPTHS as f64).max(0.0);
            let mut s = tail * (tail + 1.0) * 0.5 * p_inf;
            for (index, &p_g) in probs.iter().enumerate() {
                let g = index + 1;
                n += share(h_steps, g) * p_g;
                s += (m - index as f64).max(0.0) * p_g;
            }
            if let Some((lead, diff)) = delta {
                n += share(h_steps, lead) * diff;
                s += (m - (lead - 1) as f64).max(0.0) * diff;
            }
            Expected::new(n, s)
        }
        horizon::Horizon::Unbounded => {
            // Exact τ → ∞ limit of N: (τ/ā) * p_∞ + Σ_{g ≤ L} (p_g − p_∞) + override diff.
            let mut excess = probs.iter().map(|&p_g| p_g - p_inf).sum::<f64>();
            if let Some((_, diff)) = delta {
                excess += diff;
            }
            Expected::new(p_inf, excess)
        }
    }
}

/// Convenience: compute [`Expected`] directly from `calibration`, `expert`,
/// `rates`, `horizon`, `a_bar`, `epoch`, and optional single-lead replacement.
#[allow(clippy::too_many_arguments)]
pub(super) fn expected_for(
    calibration: &Calibration,
    expert: usize,
    rates: &StandRates,
    horizon: horizon::Horizon,
    a_bar: f64,
    epoch: u64,
    override_lead: Option<(usize, f64)>,
) -> Expected {
    expected_for_visits(calibration, expert, rates, horizon, a_bar, epoch, 1, override_lead, Tier::COMPUTE)
}

/// [`expected_for`] evaluated using `tier`'s measured history half-life and
/// calibration table (`Tier::COMPUTE` at VRAM capacity `V`, `Tier::HOST` at
/// combined `V + H` capacity).
#[allow(clippy::too_many_arguments)]
pub(super) fn expected_for_tier(
    calibration: &Calibration,
    expert: usize,
    rates: &StandRates,
    horizon: horizon::Horizon,
    a_bar: f64,
    epoch: u64,
    override_lead: Option<(usize, f64)>,
    tier: Tier,
) -> Expected {
    expected_for_visits(calibration, expert, rates, horizon, a_bar, epoch, 1, override_lead, tier)
}

/// Compute [`Expected`] for a physical stack visited `visits >= 1` times per
/// decode step using `tier`'s measured history half-life and calibration table.
/// A single-visit `override_lead = Some((g, p))` replaces ONE of the `visits`
/// visits at step lead `g` with `p`, leaving the remaining `visits - 1` visits
/// at their baseline probability `old` (`(v - 1)*old + p`).
#[allow(clippy::too_many_arguments)]
pub(super) fn expected_for_visits(
    calibration: &Calibration,
    expert: usize,
    rates: &StandRates,
    horizon: horizon::Horizon,
    a_bar: f64,
    epoch: u64,
    visits: usize,
    override_lead: Option<(usize, f64)>,
    tier: Tier,
) -> Expected {
    let probs = lead_probs_for(calibration, expert, rates, epoch, tier);
    let p_inf = calibration.history_prob_for(expert, epoch, tier);
    if visits <= 1 {
        return expected_from(probs, p_inf, horizon, a_bar, override_lead);
    }
    let adjusted_override = override_lead.map(|(lead, p)| {
        assert!(lead >= 1, "lead must be at least 1");
        assert!(p.is_finite() && (0.0..=1.0).contains(&p), "invalid override probability {p}");
        let old = if lead <= DEPTHS { probs[lead - 1] } else { p_inf };
        let eff = (((visits - 1) as f64) * old + p) / (visits as f64);
        (lead, eff)
    });
    expected_from(probs, p_inf, horizon, a_bar, adjusted_override).scaled(visits)
}

/// An expert's place in its group's order, least first.
type Placed = (Rank, usize, usize);

/// Sentinel index in [`Pools::pos`] for an expert not currently held in its group's pool.
const NOT_HELD: usize = usize::MAX;

/// Each group's records as a pool of what is read: the experts each holds,
/// by the rank each was placed at, and how many it holds at most.
///
/// Backed by an indexed binary min-heap per group (ordered by strict total
/// order `Placed = (Rank, layer, expert)`) so rank updates sift in place in
/// contiguous memory instead of removing and re-inserting into a `BTreeSet`.
#[derive(Clone, Debug)]
pub(super) struct Pools {
    pub(super) records: Vec<usize>,
    held: Vec<Vec<Placed>>,
    pos: Vec<Vec<usize>>,
    layer_held: Vec<usize>,
}

impl Pools {
    pub(super) fn new(experts: &[usize], records: &[usize]) -> Self {
        Self {
            records: records.to_vec(),
            held: records.iter().map(|&cap| Vec::with_capacity(cap)).collect(),
            pos: experts.iter().map(|&experts| vec![NOT_HELD; experts]).collect(),
            layer_held: vec![0; experts.len()],
        }
    }

    #[inline]
    pub(super) fn layer_held(&self, layer: usize) -> usize {
        self.layer_held[layer]
    }

    #[inline]
    fn sift_up(&mut self, group: usize, mut idx: usize) {
        let heap = &mut self.held[group];
        let entry = heap[idx];
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if entry < heap[parent] {
                let moved = heap[parent];
                heap[idx] = moved;
                self.pos[moved.1][moved.2] = idx;
                idx = parent;
            } else {
                break;
            }
        }
        heap[idx] = entry;
        self.pos[entry.1][entry.2] = idx;
    }

    #[inline]
    fn sift_down(&mut self, group: usize, mut idx: usize) {
        let heap = &mut self.held[group];
        let len = heap.len();
        let entry = heap[idx];
        loop {
            let left = 2 * idx + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let smallest = if right < len && heap[right] < heap[left] { right } else { left };
            if heap[smallest] < entry {
                let moved = heap[smallest];
                heap[idx] = moved;
                self.pos[moved.1][moved.2] = idx;
                idx = smallest;
            } else {
                break;
            }
        }
        heap[idx] = entry;
        self.pos[entry.1][entry.2] = idx;
    }

    #[inline]
    fn pop_min(&mut self, group: usize) -> Option<Placed> {
        let heap = &mut self.held[group];
        if heap.is_empty() {
            return None;
        }
        let min = heap.swap_remove(0);
        self.pos[min.1][min.2] = NOT_HELD;
        self.layer_held[min.1] -= 1;
        if !heap.is_empty() {
            let top = heap[0];
            self.pos[top.1][top.2] = 0;
            self.sift_down(group, 0);
        }
        Some(min)
    }

    #[inline]
    fn push(&mut self, group: usize, entry: Placed) {
        let idx = self.held[group].len();
        self.held[group].push(entry);
        self.pos[entry.1][entry.2] = idx;
        self.layer_held[entry.1] += 1;
        self.sift_up(group, idx);
    }

    /// `layer`'s read of `experts` in group `group`, `rank` each of the
    /// layer's experts' rank now: its held experts move to their ranks, and
    /// each it lacks enters, least ranked first, into the record of the
    /// pool's least ranked expert where it is full. How many it lacked.
    pub(super) fn read(&mut self, layer: usize, group: usize, experts: &[usize], rank: impl Fn(usize) -> Rank) -> u64 {
        let num_experts = self.pos[layer].len();
        for expert in 0..num_experts {
            let idx = self.pos[layer][expert];
            if idx != NOT_HELD {
                let was = self.held[group][idx].0;
                let now = rank(expert);
                if now != was {
                    self.held[group][idx].0 = now;
                    if now < was {
                        self.sift_up(group, idx);
                    } else {
                        self.sift_down(group, idx);
                    }
                }
            }
        }
        let mut lacked = experts
            .iter()
            .copied()
            .filter(|&expert| self.pos[layer][expert] == NOT_HELD)
            .map(|expert| (rank(expert), expert))
            .collect::<Vec<_>>();
        lacked.sort_unstable();
        for &(rank, expert) in &lacked {
            if self.held[group].len() >= self.records[group] {
                if self.pop_min(group).is_none() {
                    continue;
                }
            }
            if self.held[group].len() < self.records[group] {
                self.push(group, (rank, layer, expert));
            }
        }
        lacked.len() as u64
    }

    /// Group `group` holds `records` from now: its least ranked leave until
    /// it fits.
    pub(super) fn fit(&mut self, group: usize, records: usize) {
        self.records[group] = records;
        while self.held[group].len() > records {
            self.pop_min(group).expect("a pool past its records holds one");
        }
    }

    /// Fixed memory charge of the pool structures (constant in run length).
    pub(super) fn bytes(&self) -> u64 {
        let pos: usize = self.pos.iter().map(|layer| layer.len() * std::mem::size_of::<usize>()).sum();
        let records = (self.records.len() + self.layer_held.len()) * std::mem::size_of::<usize>();
        let cap: usize = self.records.iter().map(|&records| records * std::mem::size_of::<Placed>()).sum();
        (pos + records + cap) as u64
    }
}

/// Every streamed layer's experts ranked by their expected uses within
/// their group's turnover, as the routes calibrate them.
pub struct Reuse {
    layers: Vec<Calibration>,
    /// Measured exponential-decay half-life history selector (single owner of `p_∞`).
    history: History,
    /// Each layer's group, and each group's member layers.
    groups: Vec<usize>,
    members: Vec<usize>,
    /// Each physical stack's record footprint (byte size or granule count,
    /// always `> 0`) for hits-per-byte normalized pooled eviction.
    footprints: Vec<u64>,
    /// Each physical stack's logical visit frequency per decode step (`>= 1`).
    visit_counts: Vec<usize>,
    /// Last decode visit logged per physical stack (`(step, visit_ord, experts)`),
    /// used to observe ordered visit-pair carryover (`Pass 1 -> Pass 2`,
    /// `Pass 2 -> Pass 3`) from exact routed experts.
    last_visit_read: Vec<(Step, usize, Vec<usize>)>,
    /// Per physical stack, empirical `(hits, seen)` EWMA for each ordered
    /// adjacent visit transition `from_ord -> from_ord + 1` within a step
    /// (`len = visit_counts[stack].saturating_sub(1)`).
    cross_pass_pairs: Vec<Vec<(f64, f64)>>,
    /// Active intra-step cross-pass foresight per physical stack: experts
    /// routed at an earlier visit of the stack in `step` with calibrated
    /// probability `p` of reuse at `dest_visit` in the same step.
    intra_step: Vec<HashMap<usize, (Step, usize, f64)>>,
    /// The pools of what is read.
    pools: Pools,
    /// Per-group host-tier record count (`0` on single-store / UMA banks).
    /// Used together with `pools.records[group]` to measure the combined
    /// `V + H` working-set half-life for `Tier::HOST` eviction.
    host_records: Vec<usize>,
    /// Shared time owner (clock, per-(group, tier) turnovers, epochs).
    time: horizon::Time,
    /// Cached tier-0 Move horizon per group for the latest logged step:
    /// a step reads τ once at its first log so every layer ranks at one value.
    step_horizon: Vec<Option<(Step, horizon::Horizon, f64)>>,
    /// The one owner of stand rates, read for front-row foresight.
    stands: Stands,
    /// Each group's experts by their ranks, least first, each layer's
    /// experts at their ranks as their layer was last read: what prices
    /// every pool size ([`Self::depth`]) and what the bank is asked to hold
    /// ([`Self::in_top`]).
    order: Vec<Vec<Placed>>,
    ranks: Vec<Vec<Rank>>,
    /// Layers whose `ranks[layer]` changed since their group's `order` and
    /// `top` were last rebuilt ([`Self::read_layer`], [`Self::finish_batch`]).
    dirty: Vec<bool>,
    top: Vec<Vec<bool>>,
    /// Live pooled `in_top` count per layer, maintained in O(1) by [`Self::retop`].
    top_count: Vec<usize>,
    /// The (layer, expert)s whose membership of what the bank is asked to
    /// hold changed since they were last taken ([`Self::take_changes`]).
    changed: BTreeSet<(usize, usize)>,
    /// The reads logged ([`Self::reads`]).
    reads: u64,
    /// Active maximum decode depth (`1..=DEPTHS`), sizing per-layer calibration
    /// rings and shadow depth pools to the load's actual decode width.
    max_depths: usize,
    /// What the shadows have yet to read of the log ([`Self::shadows`]),
    /// none before they are made.
    shadowed: Option<Vec<ShadowFeed>>,
}

/// The one ranking, shared by its feed (`Stack`, which reads it in the
/// device's order, one hold a read) and everything that ranks by it (the
/// directory, whose demand claims a parked request waits on): the feed is
/// its background, so a claim waits at most one read's hold, never the
/// whole feed (a read of each of a decode step's streamed layers).
#[derive(Clone)]
pub struct Ranking(Arc<Yielding<Reuse>>);

/// A lock-free per-group snapshot of `(horizon, a_bar, epoch, front_rates)`
/// for ranking experts of `group` at `(tier, reader)` without re-acquiring
/// `horizon::Time` or `interest::Stands` on every record.
#[derive(Clone, Copy)]
pub struct Ranker<'a> {
    reuse: &'a Reuse,
    group: usize,
    tier: Tier,
    horizon: horizon::Horizon,
    a_bar: f64,
    epoch: u64,
    rates: StandRates,
}

impl<'a> Ranker<'a> {
    /// [`Reuse::expected`] for `layer` (a member of this ranker's group)
    /// using the snapshotted `(horizon, a_bar, epoch, rates)`.
    pub fn expected(&self, layer: usize, expert: usize, read: Option<Unlogged>) -> Expected {
        self.expected_with_override(layer, expert, read.map(|read| (read.step, 1.0)))
    }

    /// [`Reuse::expected`] for `layer` with an optional `(step, p)` lead
    /// probability floor: raises the expert's probability at `step`'s lead to
    /// at least `p` (`old.max(p)`) without ever penalizing an expert whose
    /// routing/history probability already exceeds `p`.
    pub fn expected_with_floor(&self, layer: usize, expert: usize, read: Option<(Step, f64)>) -> Expected {
        debug_assert_eq!(
            self.reuse.groups[layer], self.group,
            "ranker for group {} called on layer {layer} of group {}",
            self.group, self.reuse.groups[layer],
        );
        let calibration = &self.reuse.layers[layer];
        let probs = lead_probs_for(calibration, expert, &self.rates, self.epoch, self.tier);
        let p_inf = calibration.history_prob_for(expert, self.epoch, self.tier);
        let override_lead = read.and_then(|(step, p)| {
            let lead = self.reuse.lead_of(layer, step)?;
            let old = if lead <= DEPTHS { probs[lead - 1] } else { p_inf };
            Some((lead, old.max(p)))
        });
        expected_from(probs, p_inf, self.horizon, self.a_bar, override_lead)
    }

    /// [`Reuse::expected`] for `layer` with an optional `(step, p)` lead
    /// probability override (e.g. `p = 1.0` for unlogged future/prompt reads).
    pub fn expected_with_override(&self, layer: usize, expert: usize, read: Option<(Step, f64)>) -> Expected {
        debug_assert_eq!(
            self.reuse.groups[layer], self.group,
            "ranker for group {} called on layer {layer} of group {}",
            self.group, self.reuse.groups[layer],
        );
        let override_lead = read.and_then(|(step, p)| self.reuse.lead_of(layer, step).map(|lead| (lead, p)));
        expected_for_visits(
            &self.reuse.layers[layer],
            expert,
            &self.rates,
            self.horizon,
            self.a_bar,
            self.epoch,
            self.reuse.visit_counts[layer],
            override_lead,
            self.tier,
        )
        .with_same_step(self.reuse.same_step(layer, expert), self.horizon, self.a_bar)
    }

    /// Prompt-aware expected uses for `layer`'s `expert` during an in-flight
    /// Expected uses of `layer`'s `expert` during an in-flight chunked
    /// prompt group that has recency-weighted routing mass `weight` out of
    /// `layer_weight` total recency mass at `layer` across `sample_total`
    /// unweighted choices. Uses the same Bayesian blend
    /// (`w * prompt_rate + (1 - w) * prior_rate`) as [`Reuse::rank_union`] and
    /// [`Reuse::seed_held_rank`], evaluated on this ranker's `(horizon, a_bar)`
    /// scale so experts across seen and unseen layers of the group compare
    /// directly without flat `p = 1.0` ties.
    pub fn prompt_expected(
        &self,
        layer: usize,
        expert: usize,
        weight: f64,
        layer_weight: f64,
        sample_total: f64,
    ) -> Expected {
        debug_assert_eq!(
            self.reuse.groups[layer], self.group,
            "ranker for group {} called on layer {layer} of group {}",
            self.group, self.reuse.groups[layer],
        );
        let calibration = &self.reuse.layers[layer];
        let active = calibration.active() as f64;
        let w = Reuse::prompt_seed_weight(sample_total, active, self.horizon, calibration.decode_count());
        let prompt_rate = if layer_weight > 0.0 {
            (active * weight / layer_weight).min(1.0)
        } else {
            0.0
        };
        let prior_rate = calibration.history_prob_for(expert, self.epoch, self.tier);
        let p_inf = (w * prompt_rate + (1.0 - w) * prior_rate).clamp(0.0, 1.0);
        expected_from([p_inf; DEPTHS], p_inf, self.horizon, self.a_bar, None)
    }

    /// The step that last read `layer`'s `expert` in the logged history, if any.
    #[inline]
    pub fn last(&self, layer: usize, expert: usize) -> Option<Step> {
        self.reuse.layers[layer].last_read(expert)
    }

    /// The record footprint (byte size or granule count) of `layer`.
    #[inline]
    pub fn footprint(&self, layer: usize) -> u64 {
        self.reuse.footprints[layer]
    }

    /// Footprint-normalized rank for `(layer, expert)` with explicit `unlogged`
    /// future-read override and `last` recency hint.
    #[inline]
    pub fn rank_at(&self, layer: usize, expert: usize, unlogged: Option<Unlogged>, last: Option<Step>) -> Rank {
        self.rank_at_with_override(layer, expert, unlogged.map(|u| (u.step, 1.0)), last)
    }

    /// Footprint-normalized rank for `(layer, expert)` with an optional
    /// `(step, p)` lead probability override and `last` recency hint.
    #[inline]
    pub fn rank_at_with_override(&self, layer: usize, expert: usize, override_read: Option<(Step, f64)>, last: Option<Step>) -> Rank {
        let expected = self.expected_with_override(layer, expert, override_read).normalized(self.reuse.footprints[layer]);
        Rank::new(expected, self.reuse.layers[layer].last_read(expert).max(last))
    }

    /// [`Reuse::rank`] for `layer` (a member of this ranker's group)
    /// using the snapshotted `(horizon, a_bar, epoch, rates)`, normalized by
    /// the layer's record footprint (hits-per-byte).
    pub fn rank(&self, layer: usize, expert: usize, read: Option<Unlogged>) -> Rank {
        self.rank_at(layer, expert, read, read.map(|read| read.step))
    }
}

impl Reuse {
    /// No read logged of layers of `experts` experts each, in bank groups
    /// `groups`, whose pools hold `records` records each, timed by `time`,
    /// with uniform record footprint 1.
    pub fn new(experts: &[usize], groups: &[usize], records: &[usize], time: horizon::Time) -> Self {
        Self::with_footprints_and_depth(experts, groups, records, &vec![1; experts.len()], time, DEPTHS)
    }

    /// [`Self::new`] sized to `max_depths` (`1..=DEPTHS`).
    pub fn with_depth(
        experts: &[usize],
        groups: &[usize],
        records: &[usize],
        time: horizon::Time,
        max_depths: usize,
    ) -> Self {
        Self::with_footprints_and_depth(experts, groups, records, &vec![1; experts.len()], time, max_depths)
    }

    /// [`Self::new`] with per-stack record `footprints` (byte size or granule
    /// count, each `> 0`) for hits-per-byte normalized pooled eviction.
    pub fn with_footprints(
        experts: &[usize],
        groups: &[usize],
        records: &[usize],
        footprints: &[u64],
        time: horizon::Time,
    ) -> Self {
        Self::with_footprints_and_depth(experts, groups, records, footprints, time, DEPTHS)
    }

    /// [`Self::new`] with per-stack record `footprints` and `max_depths` (`1..=DEPTHS`).
    pub fn with_footprints_and_depth(
        experts: &[usize],
        groups: &[usize],
        records: &[usize],
        footprints: &[u64],
        time: horizon::Time,
        max_depths: usize,
    ) -> Self {
        assert_eq!(experts.len(), groups.len(), "each layer has its group");
        assert_eq!(experts.len(), footprints.len(), "each layer has its footprint");
        assert!(footprints.iter().all(|&f| f > 0), "every record footprint must be positive");
        let max_depths = max_depths.clamp(1, DEPTHS);
        let mut members = vec![0; records.len()];
        groups.iter().for_each(|&group| members[group] += 1);
        let none = Rank::new(Expected::ZERO, None);
        let mut order = vec![Vec::new(); records.len()];
        for (layer, (&experts, &group)) in experts.iter().zip(groups).enumerate() {
            order[group].extend((0..experts).map(|expert| (none, layer, expert)));
        }
        order.iter_mut().for_each(|order| order.sort_unstable());
        let epochs: Vec<u64> = {
            let times = time.lock();
            (0..records.len()).map(|group| times.group_epoch(group)).collect()
        };
        let layers = experts
            .iter()
            .zip(groups)
            .map(|(&experts, &group)| Calibration::with_depth(experts, 1, epochs[group], max_depths))
            .collect();
        let stands = Stands::new(time.clone());
        let history = History::new(experts);
        Self {
            layers,
            history,
            groups: groups.to_vec(),
            members,
            footprints: footprints.to_vec(),
            visit_counts: vec![1; experts.len()],
            last_visit_read: vec![(0, 0, Vec::new()); experts.len()],
            cross_pass_pairs: vec![Vec::new(); experts.len()],
            intra_step: vec![HashMap::new(); experts.len()],
            pools: Pools::new(experts, records),
            host_records: vec![0; records.len()],
            time,
            step_horizon: vec![None; records.len()],
            stands,
            order,
            ranks: experts.iter().map(|&experts| vec![none; experts]).collect(),
            dirty: vec![false; experts.len()],
            top: experts.iter().map(|&experts| vec![false; experts]).collect(),
            top_count: vec![0; experts.len()],
            changed: BTreeSet::new(),
            reads: 0,
            max_depths,
            shadowed: None,
        }
    }

    /// [`Self::new`], shared.
    pub fn ranking(experts: &[usize], groups: &[usize], records: &[usize], time: horizon::Time) -> Ranking {
        Self::ranking_with_depth(experts, groups, records, time, DEPTHS)
    }

    /// [`Self::with_depth`], shared.
    pub fn ranking_with_depth(
        experts: &[usize],
        groups: &[usize],
        records: &[usize],
        time: horizon::Time,
        max_depths: usize,
    ) -> Ranking {
        Ranking(Arc::new(Yielding::new(Self::with_depth(experts, groups, records, time, max_depths))))
    }

    /// [`Self::with_footprints`], shared.
    pub fn ranking_with_footprints(
        experts: &[usize],
        groups: &[usize],
        records: &[usize],
        footprints: &[u64],
        time: horizon::Time,
    ) -> Ranking {
        Self::ranking_with_footprints_and_depth(experts, groups, records, footprints, time, DEPTHS)
    }

    /// [`Self::with_footprints_and_depth`], shared.
    pub fn ranking_with_footprints_and_depth(
        experts: &[usize],
        groups: &[usize],
        records: &[usize],
        footprints: &[u64],
        time: horizon::Time,
        max_depths: usize,
    ) -> Ranking {
        Ranking(Arc::new(Yielding::new(Self::with_footprints_and_depth(
            experts,
            groups,
            records,
            footprints,
            time,
            max_depths,
        ))))
    }

    /// The record footprint (byte size or granule count) of `layer`.
    pub fn footprint(&self, layer: usize) -> u64 {
        self.footprints[layer]
    }

    /// Configure each physical stack's logical visit frequency per decode step
    /// (`>= 1`), resizing per-stack ordered visit-pair carryover trackers and
    /// immediately reranking groups if any reads have already been logged.
    pub fn set_visit_counts(&mut self, visit_counts: &[usize]) {
        assert_eq!(visit_counts.len(), self.layers.len(), "each physical stack has its visit count");
        assert!(visit_counts.iter().all(|&v| v >= 1), "every visit count must be positive");
        if self.visit_counts == visit_counts {
            return;
        }
        self.visit_counts = visit_counts.to_vec();
        for (stack, &visits) in visit_counts.iter().enumerate() {
            self.cross_pass_pairs[stack].resize(visits.saturating_sub(1), (0.0, 0.0));
        }
        if self.reads > 0 {
            let rates = front_rates(&self.stands);
            for layer in 0..self.layers.len() {
                let group = self.groups[layer];
                let (horizon, a_bar, epoch) = self.horizon_of(group, Tier::COMPUTE, Reader::Move);
                let calibration = &self.layers[layer];
                let footprint = self.footprints[layer];
                let visits = self.visit_counts[layer];
                self.ranks[layer] = (0..calibration.experts())
                    .map(|expert| {
                        let expected = expected_for_visits(calibration, expert, &rates, horizon, a_bar, epoch, visits, None, Tier::COMPUTE)
                            .with_same_step(self.same_step(layer, expert), horizon, a_bar)
                            .normalized(footprint);
                        Rank::new(expected, calibration.last_read(expert))
                    })
                    .collect();
                self.dirty[layer] = true;
            }
            self.finish_batch();
        }
    }

    /// Logical visit frequency per decode step for physical stack `layer`.
    pub fn visit_count(&self, layer: usize) -> usize {
        self.visit_counts[layer]
    }

    /// Empirical ordered-visit-pair carryover probability for `stack`'s
    /// transition `from_ord -> from_ord + 1` (e.g. `0` for `Pass 1 -> Pass 2`,
    /// `1` for `Pass 2 -> Pass 3`), or `None` before any transition has been
    /// observed.
    pub fn cross_pass_rate(&self, stack: usize, from_ord: usize) -> Option<f64> {
        let &(hits, seen) = self.cross_pass_pairs.get(stack)?.get(from_ord)?;
        (seen > 0.0).then(|| (hits / seen).clamp(0.0, 1.0))
    }

    /// Register intra-step cross-pass foresight for `(stack, expert)` in
    /// `step` targeting `dest_visit` with calibrated probability `p` of reuse
    /// at that subsequent visit within the same step, preventing self-eviction
    /// between visits.
    pub fn set_intra_step(&mut self, stack: usize, expert: usize, step: Step, dest_visit: usize, p: f64) {
        assert!(p.is_finite() && (0.0..=1.0).contains(&p), "invalid cross-pass probability {p}");
        if p == 0.0 || self.layers[stack].latest_step().is_some_and(|latest| step <= latest) {
            return;
        }
        let entry = self.intra_step[stack].entry(expert).or_insert((step, dest_visit, p));
        if (step, dest_visit) > (entry.0, entry.1) || ((step, dest_visit) == (entry.0, entry.1) && p > entry.2) {
            *entry = (step, dest_visit, p);
        }
    }

    /// Clear expired intra-step cross-pass foresight for `stack` through
    /// `(through_step, through_visit)` once that visit has passed.
    pub fn clear_intra_step(&mut self, stack: usize, through_step: Step, through_visit: usize) {
        if !self.intra_step[stack].is_empty() {
            self.intra_step[stack].retain(|_, &mut (step, dest_visit, _)| (step, dest_visit) > (through_step, through_visit));
        }
    }

    /// Expire intra-step cross-pass foresight across all stacks for any step
    /// where `expired(step)` holds (e.g. ended or aborted steps).
    pub fn expire_intra_step(&mut self, mut expired: impl FnMut(Step) -> bool) {
        for map in &mut self.intra_step {
            if !map.is_empty() {
                map.retain(|_, &mut (step, _, _)| !expired(step));
            }
        }
    }

    /// Active intra-step cross-pass probability for `(stack, expert)`, or 0.0
    /// if none or if its step has already been logged/passed.
    fn same_step(&self, stack: usize, expert: usize) -> f64 {
        if self.intra_step[stack].is_empty() {
            return 0.0;
        }
        let latest = self.layers[stack].latest_step();
        self.intra_step[stack]
            .get(&expert)
            .filter(|&&(step, _, _)| latest.is_none_or(|l| step > l))
            .map_or(0.0, |&(_, _, p)| p)
    }

    /// The ranking `ranking` holds now, held ahead of its feed.
    pub fn of(ranking: &Ranking) -> MutexGuard<'_, Self> {
        ranking.0.hold("the reuse ranking")
    }

    /// The ranking `ranking` holds now, for its feed's next read: once no
    /// other holder waits for it ([`Ranking`]).
    pub fn feeding(ranking: &Ranking) -> MutexGuard<'_, Self> {
        ranking.0.background("the reuse ranking")
    }

    /// The load's time handle and stand-rates owner, shared with the ledger,
    /// gate, and telemetry.
    pub(in crate::experts) fn rates(&self) -> (horizon::Time, Stands) {
        (self.time.clone(), self.stands.clone())
    }

    /// Read `(horizon, a_bar)` for `(group, tier, reader)` from [`horizon::Time`].
    /// Before the first decode step (when `Times::horizon` returns `None`),
    /// falls back to `Horizon::Unbounded` and `ā = 1.0`. Wherever `τ` exists,
    /// `ā` must also exist (same window invariant).
    fn horizon_of(&self, group: usize, tier: Tier, reader: Reader) -> (horizon::Horizon, f64, u64) {
        let times = self.time.lock();
        let epoch = times.group_epoch(group);
        let (horizon, a_bar) = match times.horizon(group, tier, reader) {
            Some(horizon) => (horizon, times.tokens_per_step(group).expect("ā exists wherever τ does")),
            None => (horizon::Horizon::Unbounded, 1.0),
        };
        (horizon, a_bar, epoch)
    }

    /// The step-cached tier-0 Move `(horizon, a_bar)` for `group` at `step`
    /// (design §3.2: a step reads τ once at its first log, so all its layers
    /// rank at one value), plus the group's epoch and, when shadows are
    /// attached and `kind` belongs to the target token clock, its typed
    /// `(Evidence, Tokens)` shadow sample (`None` for `ReadKind::DraftDecode`).
    fn step_horizon_at(&mut self, group: usize, step: Step, kind: ReadKind) -> (horizon::Horizon, f64, u64, Option<(Evidence, horizon::Tokens)>) {
        let times = self.time.lock();
        let epoch = times.group_epoch(group);
        let shadow_sample = match (self.shadowed.is_some(), kind) {
            (true, ReadKind::TargetDecode(TargetClock::Stamped(at))) => Some((Evidence::Decode, at)),
            (true, ReadKind::TargetDecode(TargetClock::Lookup)) => Some((Evidence::Decode, times.clock.at(step))),
            (true, ReadKind::Prompt) => Some((Evidence::Prompt, horizon::Tokens::ZERO)),
            (true, ReadKind::DraftDecode) | (false, _) => None,
        };
        let (horizon, a_bar) = match self.step_horizon[group] {
            Some((at, horizon, a_bar)) if at >= step => (horizon, a_bar),
            _ => {
                let (horizon, a_bar) = match times.horizon(group, Tier::COMPUTE, Reader::Move) {
                    Some(horizon) => (horizon, times.tokens_per_step(group).expect("ā exists wherever τ does")),
                    None => (horizon::Horizon::Unbounded, 1.0),
                };
                self.step_horizon[group] = Some((step, horizon, a_bar));
                (horizon, a_bar)
            }
        };
        (horizon, a_bar, epoch, shadow_sample)
    }

    /// Lead `g ≥ 1` of target step `step` past `layer`'s latest logged step.
    /// Before the layer's first log, taken at lead 1 (design §3.4).
    /// Returns `None` if the log has already reached or passed `step`.
    pub(crate) fn lead_of(&self, layer: usize, step: Step) -> Option<usize> {
        match self.layers[layer].latest_step() {
            None => Some(1),
            Some(latest) => step.checked_sub(latest).filter(|&lead| lead > 0).map(|lead| usize::try_from(lead).expect("lead fits usize")),
        }
    }

    /// Log the route's `read` (each expert once, ascending), its rows'
    /// keys `rows` where known, and whether it is decode or prompt evidence:
    /// returns each expert's depth in slots before the read ([`Self::depth`]).
    pub fn read(&mut self, read: &RoutedRead, rows: Option<Arc<Rows>>, evidence: Evidence) -> Vec<usize> {
        let kind = match evidence {
            Evidence::Decode => ReadKind::TargetDecode(TargetClock::Lookup),
            Evidence::Prompt => ReadKind::Prompt,
        };
        self.read_kind(read, rows, kind)
    }

    /// Log `read` under its typed [`ReadKind`] and immediately rebuild its
    /// group's ranking order.
    pub(crate) fn read_kind(&mut self, read: &RoutedRead, rows: Option<Arc<Rows>>, kind: ReadKind) -> Vec<usize> {
        let depths = self.read_layer(read, rows, kind);
        self.rerank_group(self.groups[read.layer]);
        depths
    }

    /// Log one layer's read and update its `history`, calibration, `pools`,
    /// and `ranks[layer]`, deferring the group-wide `order` rebuild and
    /// `retop` until [`Self::finish_batch`]. If the same layer is already
    /// dirty from an earlier read in the same batch, its group is rebuilt
    /// first so `depths` reflects the prior read.
    pub(crate) fn read_layer(&mut self, read: &RoutedRead, rows: Option<Arc<Rows>>, kind: ReadKind) -> Vec<usize> {
        assert!(read.experts.windows(2).all(|pair| pair[0] < pair[1]), "a read lists each expert once, ascending");
        self.reads += 1;
        let (layer, group) = (read.layer, self.groups[read.layer]);
        if self.dirty[layer] {
            self.rerank_group(group);
        }
        let depths = read.experts.iter().map(|&expert| self.depth(layer, expert)).collect();
        let (horizon, a_bar, epoch, shadow_sample) = self.step_horizon_at(group, read.sequence, kind);
        let far_lead = match horizon {
            horizon::Horizon::Tokens(tau) => Some((tau.get() / a_bar).ceil().max(1.0) as usize),
            horizon::Horizon::Unbounded => None,
        };
        let choices = usize::try_from(read.choices).expect("choices fits usize");
        match kind.evidence() {
            Evidence::Decode => {
                // Observe ordered visit-pair carryover (`Pass 1 -> Pass 2`,
                // `Pass 2 -> Pass 3`) for shared physical stacks when
                // successive visits of the same decode step are logged.
                if self.visit_counts[layer] > 1 {
                    let (prev_step, prev_ord, ref prev_experts) = self.last_visit_read[layer];
                    if prev_step == read.sequence && !prev_experts.is_empty() {
                        let pair_idx = prev_ord;
                        if let Some(pair) = self.cross_pass_pairs[layer].get_mut(pair_idx) {
                            let (mut i, mut j, mut hits) = (0usize, 0usize, 0usize);
                            while i < prev_experts.len() && j < read.experts.len() {
                                match prev_experts[i].cmp(&read.experts[j]) {
                                    std::cmp::Ordering::Equal => {
                                        hits += 1;
                                        i += 1;
                                        j += 1;
                                    }
                                    std::cmp::Ordering::Less => i += 1,
                                    std::cmp::Ordering::Greater => j += 1,
                                }
                            }
                            const DECAY: f64 = 0.95;
                            pair.0 = pair.0 * DECAY + hits as f64;
                            pair.1 = pair.1 * DECAY + prev_experts.len() as f64;
                        }
                        self.last_visit_read[layer] = (read.sequence, prev_ord + 1, read.experts.clone());
                    } else if read.sequence > prev_step {
                        self.last_visit_read[layer] = (read.sequence, 0, read.experts.clone());
                    }
                }
                let active = rows.as_deref().map_or(choices, |r| r.choices);
                if active > 0 {
                    self.layers[layer].set_active(active);
                }
                let form = if rows.as_deref().is_some_and(Rows::verifies) {
                    calibration::Form::Verify
                } else {
                    calibration::Form::Front
                };
                let slots = self.history_slots(layer, group);
                let host_slots = self.history_host_slots(layer, group, slots);
                if let Some(rows) = rows.as_deref().filter(|r| r.verifies() && r.row_count() > 1) {
                    for row in 0..rows.row_count() {
                        let row_experts = rows.row_experts(row);
                        self.history.read_decode_tiered(layer, read.sequence, &row_experts, slots, host_slots);
                    }
                } else {
                    self.history.read_decode_tiered(layer, read.sequence, &read.experts, slots, host_slots);
                }
                self.layers[layer].log_decode(
                    read.sequence,
                    form,
                    rows.as_deref(),
                    &read.experts,
                    epoch,
                    far_lead,
                    &self.history,
                    layer,
                );
            }
            Evidence::Prompt => {
                if let Some(rows) = rows.as_deref() {
                    self.layers[layer].log_prompt(read.sequence, rows, &self.history, layer);
                } else {
                    let counts: Vec<(usize, u32)> = read.experts.iter().map(|&e| (e, 1)).collect();
                    let union = Rows::union(self.layers[layer].experts(), choices.max(1), &counts);
                    self.layers[layer].log_prompt(read.sequence, &union, &self.history, layer);
                }
            }
        }
        // Prune any intra-step credits from steps at or before `read.sequence`
        // so stale credits from aborted or un-cleared steps never leak.
        if !self.intra_step[layer].is_empty() {
            self.intra_step[layer].retain(|_, &mut (step, _, _)| step > read.sequence);
        }
        // Release time lock already happened above; safe to read stands now.
        let rates = front_rates(&self.stands);
        let calibration = &self.layers[layer];
        let footprint = self.footprints[layer];
        let visits = self.visit_counts[layer];
        let ranks: Vec<Rank> = (0..calibration.experts())
            .map(|expert| {
                let expected = expected_for_visits(calibration, expert, &rates, horizon, a_bar, epoch, visits, None, Tier::COMPUTE)
                    .with_same_step(self.same_step(layer, expert), horizon, a_bar)
                    .normalized(footprint);
                Rank::new(expected, calibration.last_read(expert))
            })
            .collect();
        self.pools.read(layer, group, &read.experts, |expert| ranks[expert]);
        self.ranks[layer] = ranks;
        self.dirty[layer] = true;
        if let (Some(shadowed), Some((evidence, clock))) = (&mut self.shadowed, shadow_sample) {
            shadowed.push(ShadowFeed::Read { read: read.clone(), rows, evidence, clock });
        }
        depths
    }

    /// Rebuild `order` and `top` once for every group that had at least one
    /// layer updated by [`Self::read_layer`].
    pub(crate) fn finish_batch(&mut self) {
        for group in 0..self.order.len() {
            self.rerank_group(group);
        }
    }

    /// Record that `step`'s front row `first_fall` (1-based, `1..DEPTHS`) was
    /// the first guessed row to fall at physical stack `layer`: counts its
    /// `fell` table against the outcomes following `step` (design §3.4).
    pub fn fell(&mut self, layer: usize, step: Step, first_fall: usize) {
        let group = self.groups[layer];
        let epoch = self.time.lock().group_epoch(group);
        self.layers[layer].record_fell(step, first_fall, epoch);
    }

    /// Record that `step`'s front row `first_fall` fell across every physical
    /// stack tracked by this ranking (safe for looped models where visit count
    /// exceeds physical stack count).
    pub fn fell_all(&mut self, step: Step, first_fall: usize) {
        for stack in 0..self.layers.len() {
            self.fell(stack, step, first_fall);
        }
    }

    /// Rebuild `self.order[group]` and `self.top` once for every dirty layer
    /// in `group`. Returns true if any layer in `group` was dirty.
    fn rerank_group(&mut self, group: usize) -> bool {
        let dirty_count = self
            .groups
            .iter()
            .enumerate()
            .filter(|&(layer, &g)| g == group && self.dirty[layer])
            .count();
        if dirty_count == 0 {
            return false;
        }
        if dirty_count == self.members[group] {
            let order = &mut self.order[group];
            order.clear();
            for (layer, &g) in self.groups.iter().enumerate() {
                if g == group {
                    self.dirty[layer] = false;
                    order.extend(self.ranks[layer].iter().enumerate().map(|(expert, &rank)| (rank, layer, expert)));
                }
            }
            order.sort_unstable();
        } else {
            let mut entering = Vec::new();
            for (layer, &g) in self.groups.iter().enumerate() {
                if g == group && self.dirty[layer] {
                    entering.extend(self.ranks[layer].iter().enumerate().map(|(expert, &rank)| (rank, layer, expert)));
                }
            }
            entering.sort_unstable();
            let order = std::mem::take(&mut self.order[group]);
            let mut merged = Vec::with_capacity(order.len());
            let mut entering = entering.into_iter().peekable();
            for placed in order.into_iter().filter(|&(_, of, _)| !self.dirty[of]) {
                while let Some(next) = entering.next_if(|next| *next < placed) {
                    merged.push(next);
                }
                merged.push(placed);
            }
            merged.extend(entering);
            self.order[group] = merged;
            for (layer, &g) in self.groups.iter().enumerate() {
                if g == group {
                    self.dirty[layer] = false;
                }
            }
        }
        self.retop(group);
        true
    }

    /// Live pooled slot share for `layer`'s half-life Mattson stack: its live
    /// `in_top` count floored at `k` (active choices per row), capped at its
    /// group's capacity (0 when the group holds no records).
    #[inline]
    fn history_slots(&self, layer: usize, group: usize) -> usize {
        let cap = self.pools.records[group];
        if cap == 0 {
            return 0;
        }
        self.top_count[layer].max(self.layers[layer].active()).min(cap)
    }

    /// Combined `V + H` per-layer slot budget for `Tier::HOST`'s Mattson stack.
    /// Returns `compute_slots` when the group has no separate host tier
    /// (`host_records[group] == 0`), keeping UMA / single-store banks free of
    /// any second stack.
    #[inline]
    fn history_host_slots(&self, layer: usize, group: usize, compute_slots: usize) -> usize {
        let host_group = self.host_records[group];
        if host_group == 0 {
            return compute_slots;
        }
        let host_per_layer = host_group / self.members[group].max(1);
        compute_slots
            .saturating_add(host_per_layer)
            .min(self.layers[layer].experts())
    }

    /// Record `group`'s live host-tier record count (`0` on single-store banks)
    /// so `History` measures the optimal decay half-life at combined `V + H`
    /// capacity for `Tier::HOST` eviction.
    pub fn set_host_records(&mut self, group: usize, records: usize) {
        self.host_records[group] = records;
    }

    /// What the bank is asked to hold of group `group`: its most ranked as
    /// many as its pool's records, of those any use is expected of. Each
    /// change is noted.
    fn retop(&mut self, group: usize) {
        let order = &self.order[group];
        let cut = order.len().saturating_sub(self.pools.records[group]);
        for (at, &(rank, layer, expert)) in order.iter().enumerate() {
            let top = at >= cut && rank.expected > Expected::ZERO;
            if self.top[layer][expert] != top {
                self.top[layer][expert] = top;
                if top {
                    self.top_count[layer] += 1;
                } else {
                    self.top_count[layer] -= 1;
                }
                self.changed.insert((layer, expert));
            }
        }
    }

    /// Group `group`'s pools hold `records` records from now: its least
    /// ranked leave the pool of what is read, and what the bank is asked to
    /// hold is taken again; the shadows' as they read it.
    pub fn resize(&mut self, group: usize, records: usize) {
        self.pools.fit(group, records);
        self.step_horizon[group] = None;
        if !self.rerank_group(group) {
            self.retop(group);
        }
        if let Some(shadowed) = &mut self.shadowed {
            shadowed.push(ShadowFeed::Resize { group, records });
        }
    }

    /// The records group `group`'s pools hold.
    pub fn records(&self, group: usize) -> usize {
        self.pools.records[group]
    }

    /// Whether the ranking has logged a read of `layer`.
    pub fn has_read(&self, layer: usize) -> bool {
        self.layers[layer].latest_step().is_some()
    }

    /// Observed incremental counterfactual VRAM reuse at `layer`'s live VRAM
    /// Mattson stack (`History::compute_saved_reads`), qualified by current
    /// promotable VRAM capacity (`history_slots(layer, group) > 0`).
    pub fn compute_saved_reads(&self, layer: usize) -> f64 {
        let group = self.groups[layer];
        if self.history_slots(layer, group) == 0 {
            return 0.0;
        }
        self.history.compute_saved_reads(layer)
    }

    /// Group `group`'s ranked `(rank, layer, expert)` entries in ascending rank
    /// order (highest-ranked at the end).
    pub fn top_order(&self, group: usize) -> &[(Rank, usize, usize)] {
        &self.order[group]
    }

    /// Whether the bank is asked to hold `layer`'s `expert`: its group's
    /// most ranked, as many as its records.
    pub fn in_top(&self, layer: usize, expert: usize) -> bool {
        self.top[layer][expert]
    }

    /// Up to `limit` highest-expected-use experts across all groups matching
    /// `accept(layer, expert)` (with positive expected uses), ordered
    /// descending by expected uses (`Rank`).
    pub fn top_candidates(&self, limit: usize, mut accept: impl FnMut(usize, usize) -> bool) -> Vec<(Rank, usize, usize)> {
        if limit == 0 {
            return Vec::new();
        }
        let mut best = Vec::new();
        for group_order in &self.order {
            let mut taken = 0;
            for &(rank, layer, expert) in group_order.iter().rev() {
                if rank.expected <= Expected::ZERO {
                    break;
                }
                if rank.last().is_none() {
                    continue;
                }
                if accept(layer, expert) {
                    best.push((rank, layer, expert));
                    taken += 1;
                    if taken >= limit {
                        break;
                    }
                }
            }
        }
        if self.order.len() > 1 {
            best.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            best.truncate(limit);
        }
        best
    }

    /// Up to `limit` absent experts ranked by their live-calibrated next-step
    /// probability `p_next = lead_probs[0]` (derived from the most recent
    /// burst's router scores and sequence history), tie-broken by full-turnover
    /// `Rank` and layer index. When `layer_order` is true, the selected top
    /// `limit` candidates are returned in earliest-deadline-first order
    /// (`layer` ascending, then `p_next` descending).
    pub fn next_step_candidates(
        &self,
        limit: usize,
        layer_order: bool,
        mut accept: impl FnMut(usize, usize) -> bool,
    ) -> Vec<NextCandidate> {
        if limit == 0 || self.order.is_empty() {
            return Vec::new();
        }
        let rates = front_rates(&self.stands);
        let epochs: Vec<u64> = {
            let times = self.time.lock();
            (0..self.order.len()).map(|group| times.group_epoch(group)).collect()
        };
        let tier = if self.history.has_host_tier() { Tier::HOST } else { Tier::COMPUTE };
        let scan_limit = limit.saturating_mul(4).max(32);
        let mut best = Vec::with_capacity(scan_limit.min(256));
        for (group, group_order) in self.order.iter().enumerate() {
            let epoch = epochs[group];
            let mut taken = 0;
            for &(rank, layer, expert) in group_order.iter().rev() {
                if rank.expected <= Expected::ZERO {
                    break;
                }
                if rank.last().is_none() {
                    continue;
                }
                if !accept(layer, expert) {
                    continue;
                }
                let p_next = lead_probs_for(&self.layers[layer], expert, &rates, epoch, tier)[0];
                if p_next > 0.0 {
                    best.push(NextCandidate { layer, expert, p_next, rank });
                    taken += 1;
                    if taken >= scan_limit {
                        break;
                    }
                }
            }
        }
        best.sort_unstable_by(|a, b| {
            b.p_next
                .total_cmp(&a.p_next)
                .then_with(|| b.rank.cmp(&a.rank))
                .then_with(|| a.layer.cmp(&b.layer))
        });
        best.truncate(limit);
        if layer_order {
            best.sort_unstable_by(|a, b| a.layer.cmp(&b.layer).then_with(|| b.p_next.total_cmp(&a.p_next)));
        }
        best
    }

    /// The reads logged so far: a want withheld at one count may earn its
    /// copy once it moves (`Directory::promotions`).
    pub fn reads(&self) -> u64 {
        self.reads
    }

    /// Take the (layer, expert)s whose membership of what the bank is asked
    /// to hold ([`Self::in_top`]) changed since last taken.
    pub fn take_changes(&mut self) -> BTreeSet<(usize, usize)> {
        std::mem::take(&mut self.changed)
    }

    /// `layer`'s `expert`'s depth in slots now: the experts of its group
    /// that outrank it, over the group's layers; its layer's experts where
    /// never read (deeper than any pool).
    pub fn depth(&self, layer: usize, expert: usize) -> usize {
        let experts = self.ranks[layer].len();
        if self.layers[layer].last_read(expert).is_none() {
            return experts;
        }
        let order = &self.order[self.groups[layer]];
        let place = (self.ranks[layer][expert], layer, expert);
        let above = order.len() - order.partition_point(|&placed| placed <= place);
        (above / self.members[self.groups[layer]]).min(experts)
    }

    /// The step that last read `layer`'s `expert`, if one has.
    pub fn last(&self, layer: usize, expert: usize) -> Option<Step> {
        self.layers[layer].last_read(expert)
    }

    /// Snapshot `(horizon, a_bar, epoch, front_rates)` once for `group` at
    /// `(tier, reader)` so per-record scans rank in O(1) without locking.
    pub fn ranker(&self, group: usize, tier: Tier, reader: Reader) -> Ranker<'_> {
        let (horizon, a_bar, epoch) = self.horizon_of(group, tier, reader);
        let rates = front_rates(&self.stands);
        Ranker { reuse: self, group, tier, horizon, a_bar, epoch, rates }
    }

    /// `N` and `S` of `layer`'s `expert` at `tier`'s `τ` for `reader`
    /// ([`horizon::Times::horizon`]; `Unbounded` gives the limit order),
    /// certainly used at a read the log has yet to bring (`read`: a
    /// landing's step, or a running prompt group's), taken at lead 1 before
    /// the layer's first log.
    pub fn expected(&self, layer: usize, expert: usize, tier: Tier, reader: Reader, read: Option<Unlogged>) -> Expected {
        let group = self.groups[layer];
        let (horizon, a_bar, epoch) = self.horizon_of(group, tier, reader);
        let rates = front_rates(&self.stands);
        let override_lead = read.and_then(|read| self.lead_of(layer, read.step)).map(|lead| (lead, 1.0));
        expected_for_visits(&self.layers[layer], expert, &rates, horizon, a_bar, epoch, self.visit_counts[layer], override_lead, tier)
            .with_same_step(self.same_step(layer, expert), horizon, a_bar)
    }

    /// [`Self::expected`] at `tier`'s move `τ` (`Reader::Move`: admission is
    /// a move) with step `lead`'s term `p_{g_s}` **replaced** by `p`, the
    /// ledger's probability of use at that step given every live name: the
    /// read ahead's candidate rank (design §3.7, finding 1). Never mixes `p`
    /// with `p_{g_s}`.
    pub fn expected_with(&self, layer: usize, expert: usize, tier: Tier, lead: Step, p: f64) -> Expected {
        let group = self.groups[layer];
        let (horizon, a_bar, epoch) = self.horizon_of(group, tier, Reader::Move);
        let rates = front_rates(&self.stands);
        let override_lead = self.lead_of(layer, lead).map(|g| (g, p));
        expected_for_visits(&self.layers[layer], expert, &rates, horizon, a_bar, epoch, self.visit_counts[layer], override_lead, tier)
            .with_same_step(self.same_step(layer, expert), horizon, a_bar)
    }

    /// `layer`'s `expert`'s rank ([`Rank`]) at `tier`'s `τ` for `reader`,
    /// certainly used at a read the log has yet to bring (`read`: a
    /// landing's step, or a running prompt group's), and its last read,
    /// normalized by `layer`'s record footprint (hits-per-byte).
    pub fn rank(&self, layer: usize, expert: usize, tier: Tier, reader: Reader, read: Option<Unlogged>) -> Rank {
        let expected = self.expected(layer, expert, tier, reader, read).normalized(self.footprints[layer]);
        let last = self.layers[layer].last_read(expert).max(read.map(|read| read.step));
        Rank::new(expected, last)
    }

    /// A candidate's rank from its expectation ([`Self::expected_with`]),
    /// normalized by `layer`'s record footprint, beside its last read: what a
    /// victim test compares with the victim's [`Self::rank`].
    pub fn rank_of(&self, layer: usize, expert: usize, expected: Expected) -> Rank {
        Rank::new(expected.normalized(self.footprints[layer]), self.layers[layer].last_read(expert))
    }

    /// Exact sample-count weight of the current prompt's empirical routing rate
    /// against prior decode history: `prompt_tokens / (prompt_tokens + prior_tokens)`,
    /// where `prior_tokens` is the bank's effective decode window `tau_0` bounded
    /// by actual observed decode samples (`decode_count`) so a high-hit-rate bank
    /// with a huge turnover horizon cannot inflate a short prior request's sample
    /// weight. Tiny 1-token prompts preserve warm decode holdings while long
    /// prompts converge smoothly to `1.0`.
    #[inline]
    fn prompt_seed_weight(
        routed_total: f64,
        active: f64,
        horizon: horizon::Horizon,
        decode_count: u64,
    ) -> f64 {
        if routed_total <= 0.0 || active <= 0.0 {
            return 0.0;
        }
        let prompt_tokens = routed_total / active;
        let prior_tokens = match horizon {
            horizon::Horizon::Tokens(tau) => {
                let tau = tau.get().max(0.0);
                if decode_count > 0 {
                    tau.min(decode_count as f64)
                } else {
                    tau
                }
            }
            horizon::Horizon::Unbounded => decode_count.max(1) as f64,
        };
        prompt_tokens / (prompt_tokens + prior_tokens)
    }

    /// Whether `layer`'s `in_top` pool reflects a *previous* request's decode
    /// rather than the current request's prefill (true when decode steps have
    /// run since the last `Evidence::Prompt` was logged).
    pub(crate) fn has_stale_decode_pool(&self, layer: usize) -> bool {
        self.layers[layer].has_stale_decode_pool()
    }

    /// The ranks of a prompt group's seeds of `layer` at tier 0 for
    /// `Reader::Move` (a seed displaces), each `routed` entry `(expert, its
    /// count in the union, the step that last routed it)` in order. During a
    /// cold or already-prompt-logged prefill (`!has_stale_decode_pool`),
    /// ranked by the `prompt` table with prior = its count share
    /// (`Rows::union`); when entering a new request's prefill on a warm bank
    /// from a previous request (`has_stale_decode_pool`), blends the current
    /// prompt's empirical routing rate with prior decode history weighted by
    /// actual sample counts (`prompt_tokens / (prompt_tokens + tau_0)`).
    pub fn rank_union(&self, layer: usize, routed: &[(usize, u32, Step)]) -> Vec<Rank> {
        if routed.is_empty() {
            return Vec::new();
        }
        let group = self.groups[layer];
        let footprint = self.footprints[layer];
        let visits = self.visit_counts[layer];
        let calibration = &self.layers[layer];
        let (horizon, a_bar, epoch) = self.horizon_of(group, Tier::COMPUTE, Reader::Move);
        if calibration.has_stale_decode_pool() {
            let total: f64 = routed.iter().map(|&(_, count, _)| f64::from(count)).sum();
            let active = calibration.active() as f64;
            let w = Self::prompt_seed_weight(total, active, horizon, calibration.decode_count());
            return routed
                .iter()
                .map(|&(expert, count, last)| {
                    let prompt_rate = if total > 0.0 { (active * f64::from(count) / total).min(1.0) } else { 0.0 };
                    let prior_rate = calibration.history_prob(expert, epoch);
                    let p_inf = (w * prompt_rate + (1.0 - w) * prior_rate).clamp(0.0, 1.0);
                    let expected = expected_from([p_inf; DEPTHS], p_inf, horizon, a_bar, None).scaled(visits).normalized(footprint);
                    let last = calibration.last_read(expert).max(Some(last));
                    Rank::new(expected, last)
                })
                .collect();
        }
        let probs_all = calibration.prompt_probs(routed, epoch, &self.history, layer);
        routed
            .iter()
            .zip(probs_all)
            .map(|(&(expert, _, last), probs)| {
                let p_inf = calibration.history_prob(expert, epoch);
                let expected = expected_from(probs, p_inf, horizon, a_bar, None).scaled(visits).normalized(footprint);
                let last = calibration.last_read(expert).max(Some(last));
                Rank::new(expected, last)
            })
            .collect()
    }

    /// Prompt-aware rank for a currently held record `(owner, expert)` during
    /// `seed_layer`'s prefill seeding at `group_first`, on the exact same
    /// `Expected` scale as [`Self::rank_union`]. When `owner` does not have a
    /// stale previous-request decode pool (`!has_stale_decode_pool`), uses
    /// `ranker.expected(owner, expert, None)` unchanged so multi-chunk prefills
    /// never thrash earlier chunks of the same request. When `owner` holds a
    /// stale previous-request decode pool, scores `(owner, expert)` under the
    /// same Bayesian `w * prompt_rate + (1 - w) * prior_rate` blend.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn seed_held_rank(
        &self,
        ranker: Ranker<'_>,
        seed_layer: usize,
        routed: &[(usize, u32, Step)],
        routed_total: f64,
        group_first: Step,
        owner: usize,
        expert: usize,
        last: Option<Step>,
    ) -> Rank {
        let calibration = &self.layers[owner];
        let footprint = self.footprints[owner];
        let visits = self.visit_counts[owner];
        if !calibration.has_stale_decode_pool() {
            return Rank::new(ranker.expected(owner, expert, None).normalized(footprint), last);
        }
        let w = Self::prompt_seed_weight(
            routed_total,
            self.layers[seed_layer].active() as f64,
            ranker.horizon,
            calibration.decode_count(),
        );
        let prior_rate = calibration.history_prob_for(expert, ranker.epoch, ranker.tier);
        let p_inf = if owner == seed_layer {
            let count = routed
                .iter()
                .find_map(|&(e, c, _)| (e == expert).then_some(c))
                .unwrap_or(0);
            let prompt_rate = if routed_total > 0.0 {
                (calibration.active() as f64 * f64::from(count) / routed_total).min(1.0)
            } else {
                0.0
            };
            (w * prompt_rate + (1.0 - w) * prior_rate).clamp(0.0, 1.0)
        } else if last.is_some_and(|step| step >= group_first) {
            prior_rate
        } else {
            ((1.0 - w) * prior_rate).clamp(0.0, 1.0)
        };
        let expected = expected_from([p_inf; DEPTHS], p_inf, ranker.horizon, ranker.a_bar, None).scaled(visits).normalized(footprint);
        Rank::new(expected, last)
    }

    /// Memory charge of the ranking: its per-layer calibration tables, history
    /// selector, sample rings, pools, order arrays, and the shadows' calibration
    /// (design §4 "Memory charge", bar 2). Constant in run length and `τ`.
    pub fn bytes(&self) -> u64 {
        let calibration: u64 = self.layers.iter().map(Calibration::bytes).sum();
        let experts: Vec<usize> = self.layers.iter().map(Calibration::experts).collect();
        let shadows = Shadows::calibration_bytes(&experts, self.max_depths);
        let pools = self.pools.bytes();
        let order: usize = self.order.iter().map(|group| group.len() * std::mem::size_of::<Placed>()).sum();
        let ranks: usize = self.ranks.iter().map(|layer| layer.len() * std::mem::size_of::<Rank>()).sum();
        let top: usize = self.top.iter().map(|layer| layer.len() * std::mem::size_of::<bool>()).sum();
        let top_count = self.top_count.capacity() * std::mem::size_of::<usize>();
        calibration + self.history.bytes() + shadows + pools + (order + ranks + top + top_count) as u64
    }

    /// Begin logging reads for shadows (`Self::take_shadowed`) without
    /// allocating them yet: idempotent.
    pub(crate) fn enable_shadows(&mut self) {
        self.shadowed.get_or_insert_with(Vec::new);
    }

    /// Construct [`Shadows`] matching the pools' current shapes and resident
    /// contents so `U_shadow` starts warm beside the live bank instead of
    /// suffering a cold-start empty-pool miss cliff.
    pub(crate) fn build_shadows(&self) -> Shadows {
        let experts = self.layers.iter().map(Calibration::experts).collect::<Vec<_>>();
        Shadows::new_with_pools_and_depth(&experts, &self.groups, &self.pools, self.max_depths)
    }

    /// The shadows of its pools at every depth of foresight, as they stand
    /// ([`Shadows`]), which read what it logs from now
    /// ([`Self::take_shadowed`]).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn shadows(&mut self) -> Shadows {
        assert!(self.shadowed.is_none(), "one owner of a ranking's shadows");
        self.shadowed = Some(Vec::new());
        self.build_shadows()
    }

    /// What it logged for its shadows since this was last taken
    /// ([`Shadows::read_log`]); nothing before they are made.
    pub(crate) fn take_shadowed(&mut self) -> Vec<ShadowFeed> {
        self.shadowed.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Per-decile `(history (rate, se), far (rate, se))` aggregated across all
    /// streamed layers at each group's current epoch (§8 A1 diagnostic).
    pub(crate) fn far_deciles(&self) -> [(Option<(f64, f64)>, Option<(f64, f64)>); 10] {
        let epochs: Vec<u64> = {
            let times = self.time.lock();
            (0..self.members.len()).map(|group| times.group_epoch(group)).collect()
        };
        let mut total = [calibration::FarDecile::default(); 10];
        for (layer, cal) in self.layers.iter().enumerate() {
            if let Some(deciles) = cal.far_deciles(epochs[self.groups[layer]]) {
                for (acc, decile) in total.iter_mut().zip(deciles) {
                    acc.history_seen += decile.history_seen;
                    acc.history_used += decile.history_used;
                    acc.far_seen += decile.far_seen;
                    acc.far_used += decile.far_used;
                }
            }
        }
        total.map(|d| (d.history_rate().zip(d.history_se()), d.far_rate().zip(d.far_se())))
    }
}
