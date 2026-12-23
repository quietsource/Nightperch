//! The generic miss model: what a bank of a share `s` of a layer's experts
//! misses of what the layer routes, before the load has read any routing of
//! its own, from the layer's `E` and `k` and a single locality assumption.
//!
//! **The ranking it models.** Placement (the executor's `experts::reuse`)
//! holds the `s·E` experts of most expected uses within the group's turnover
//! `τ`. Real MoE decode exhibits strong expert locality — a hot working set
//! carries most selections while the long tail is rarely touched.
//!
//! **The single contained assumption.** Before a load has observed its own
//! routing, each layer's `E` experts are ranked hottest-first with
//! scale-invariant Zipf-Mandelbrot weights `w_j = (j + β·E)^(−α)` (`j = 1..=E`)
//! at [`LOCALITY_EXPONENT`] (`α = 1.5`) and [`LOCALITY_PLATEAU_SHARE`]
//! (`β = 0.10`). Load-balanced MoE routers avoid pure Zipf's rank-1
//! singularity: a warm core of width `β·E` shares traffic relatively smoothly
//! while the cold tail falls steeply, matching both low-residency discrete
//! GPUs (15–35% VRAM) and high-residency banks (60–85% VRAM) without
//! scale dependence in `E`. Each expert's single-row selection probability is
//! the unique water-filling cap `p_j = min(1, c · w_j)` with `Σ_j p_j = k`.
//!
//! Every quantity of the model follows directly from `{p_j}`:
//! - [`MissModel::misses`] (`m(s)`): the cold share `1 − (Σ_{j ≤ s·E} p_j)/k`
//!   for a single row, interpolated linearly across fractional slots.
//! - [`MissModel::misses_for`] (`m(s, r)`): the cold share of the distinct
//!   experts routed by `r` independent rows,
//!   `Σ_{j > s·E} (1 − (1 − p_j)^r) / D(r)`. At `r = 1` this equals `m(s)`;
//!   at large `r` (prefill) every expert is routed and `m(s, r) → 1 − s`.
//! - [`MissModel::routed`] (`D(r)`): `Σ_j (1 − (1 − p_j)^r)`, exact at
//!   `D(1) = k`.
//! - [`MissModel::requests`] (`q(s)`): the probability a single row misses at
//!   least one expert when drawing `k` distinct experts without replacement
//!   from a held set of `H = s·E` slots carrying hit share `1 − m(s)`:
//!   `1 − Π_{i < k} ((1 − m)·max(H − i, 0)) / ((1 − m)·max(H − i, 0) + m·H)`.
//!
//! At `α = 0` (`p_j = k/E`), the model reduces identically to the uniform
//! adversarial bound: `m(s) = 1 − s`, `D(r) = E·(1 − (1 − k/E)^r)`, and
//! `q(s) = 1 − Π_{i < k} (H − i)/(E − i)`. A load's own reads replace it
//! layer by layer once it has read there (`LiveDecode`).

/// The locality exponent `α` of the generic Zipf-Mandelbrot miss model
/// (`w_j = (j + β·E)^(−α)`). `0.0` recovers the uniform adversarial bound.
pub const LOCALITY_EXPONENT: f64 = 1.5;

/// Scale-invariant warm-core plateau share `β` of the generic Zipf-Mandelbrot
/// miss model (`q = β·E`): models load-balanced MoE routers whose top ~10%
/// warm experts do not concentrate onto a rank-1 Zipf singularity, keeping
/// low-VRAM (15–35% residency) hit-rate estimates honest while preserving
/// high-VRAM (60–85% residency) locality.
pub const LOCALITY_PLATEAU_SHARE: f64 = 0.10;

/// A layer's generic routing model ([`MissModel::of`]): Zipf-Mandelbrot
/// routing of `choices` distinct experts of `experts` per row.
#[derive(Clone, Debug, PartialEq)]
pub struct MissModel {
    experts: f64,
    choices: f64,
    alpha: f64,
    /// Per-expert single-row selection probability `p_j ∈ [0, 1]`, sorted
    /// hottest-first, summing to `choices`.
    probs: Vec<f64>,
    /// Cumulative sum `prefix[h] = Σ_{j < h} probs[j]`, length `experts + 1`,
    /// with `prefix[0] = 0` and `prefix[E] = choices`.
    prefix: Vec<f64>,
}

impl MissModel {
    /// The generic model of a layer of `experts` experts routing `choices` a
    /// row at the default locality exponent ([`LOCALITY_EXPONENT`]).
    pub fn of(experts: u64, choices: u64) -> Self {
        Self::with_locality(experts, choices, LOCALITY_EXPONENT)
    }

    /// The model of a layer of `experts` experts routing `choices` a row at
    /// Zipf exponent `alpha >= 0` (`0.0` is the uniform bound).
    pub fn with_locality(experts: u64, choices: u64, alpha: f64) -> Self {
        assert!(0 < choices && choices <= experts, "{choices} chosen of {experts} experts");
        assert!(alpha.is_finite() && alpha >= 0., "locality exponent must be finite and non-negative: {alpha}");
        let count = usize::try_from(experts).expect("a layer's experts fit in usize");
        let mut weights = Vec::with_capacity(count);
        let mut rem_sum = 0.;
        let plateau = LOCALITY_PLATEAU_SHARE * experts as f64;
        for rank in 1..=count {
            let w = if alpha == 0. { 1. } else { (rank as f64 + plateau).powf(-alpha) };
            weights.push(w);
            rem_sum += w;
        }
        // Water-filling cap: since `weights` is non-increasing, experts capped
        // at `p_j = 1` form a prefix `0..cap`.
        let mut cap = 0usize;
        let mut rem_k = choices as f64;
        while cap < count && rem_k > 0. && rem_k * weights[cap] >= rem_sum {
            rem_k -= 1.;
            rem_sum -= weights[cap];
            cap += 1;
        }
        let scale = if rem_sum > 0. && rem_k > 0. { rem_k / rem_sum } else { 0. };
        let mut probs = Vec::with_capacity(count);
        let mut prefix = Vec::with_capacity(count + 1);
        prefix.push(0.);
        let mut acc = 0.;
        for (j, &w) in weights.iter().enumerate() {
            let p = if j < cap { 1. } else { (scale * w).min(1.) };
            probs.push(p);
            acc += p;
            prefix.push(acc);
        }
        if let Some(last) = prefix.last_mut() {
            *last = choices as f64;
        }
        Self { experts: experts as f64, choices: choices as f64, alpha, probs, prefix }
    }

    /// Locality exponent `α` used by this model (`0.0` = uniform, `1.0` = Zipf).
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Unmeasured uncertainty band `(zipf_miss, uniform_miss)` at `share`,
    /// bracketing canonical Zipf (`α = 1.0`) and adversarial uniform (`α = 0.0`)
    /// until live routing measurements replace the prior.
    pub fn uncertainty_band(experts: u64, choices: u64, share: f64) -> (f64, f64) {
        let low = Self::with_locality(experts, choices, LOCALITY_EXPONENT).misses(share);
        let high = Self::with_locality(experts, choices, 0.0).misses(share);
        (low.min(high), low.max(high))
    }

    /// Fit the exact Zipf-Mandelbrot locality exponent `α ∈ [0.0, 8.0]`
    /// matching an observed `(share, miss_rate)` measurement from live decode
    /// via bisection.
    pub fn fit_locality(experts: u64, choices: u64, share: f64, observed_miss: f64) -> f64 {
        let target = observed_miss.clamp(0.0, 1.0);
        let mut lo = 0.0_f64;
        let mut hi = 8.0_f64;
        if Self::with_locality(experts, choices, lo).misses(share) <= target {
            return lo;
        }
        if Self::with_locality(experts, choices, hi).misses(share) >= target {
            return hi;
        }
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if Self::with_locality(experts, choices, mid).misses(share) > target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

impl MissModel {

    /// `m(s)`: the share of a single row's routed experts that a bank holding
    /// the hottest share `share` of the layer's experts lacks.
    pub fn misses(&self, share: f64) -> f64 {
        assert!((0. ..=1.).contains(&share), "a share of a layer's experts: {share}");
        if share <= 0. {
            return 1.;
        }
        if share >= 1. {
            return 0.;
        }
        let held = share * self.experts;
        let full = (held.floor() as usize).min(self.probs.len());
        let frac = held - full as f64;
        let held_mass = self.prefix[full] + if full < self.probs.len() { frac * self.probs[full] } else { 0. };
        (1. - held_mass / self.choices).clamp(0., 1.)
    }

    /// `m(s, r)`: the share of the distinct experts routed by `rows`
    /// independent rows that a bank holding the hottest share `share` lacks.
    /// Equals [`Self::misses`] at `rows = 1`, and approaches `1 − share` for
    /// large `rows` (prefill) where every expert is routed.
    pub fn misses_for(&self, share: f64, rows: f64) -> f64 {
        assert!((0. ..=1.).contains(&share), "a share of a layer's experts: {share}");
        if share <= 0. {
            return 1.;
        }
        if share >= 1. {
            return 0.;
        }
        if (rows - 1.).abs() <= f64::EPSILON {
            return self.misses(share);
        }
        if !rows.is_finite() || rows <= 0. {
            return 0.;
        }
        let held = share * self.experts;
        let full = (held.floor() as usize).min(self.probs.len());
        let frac = held - full as f64;
        let mut held_routed = 0.;
        let mut total_routed = 0.;
        for (j, &p) in self.probs.iter().enumerate() {
            let u = 1. - (1. - p).powf(rows);
            total_routed += u;
            if j < full {
                held_routed += u;
            } else if j == full {
                held_routed += frac * u;
            }
        }
        if total_routed <= 0. {
            return 0.;
        }
        (1. - held_routed / total_routed).clamp(0., 1.)
    }

    /// `q(s)`: the share of a single row's steps that miss at least one expert
    /// at a bank holding the hottest share `share`. Reduces identically to the
    /// hypergeometric `1 − Π_{i < k} (H − i)/(E − i)` at `α = 0`.
    pub fn requests(&self, share: f64) -> f64 {
        assert!((0. ..=1.).contains(&share), "a share of a layer's experts: {share}");
        if share <= 0. {
            return 1.;
        }
        if share >= 1. {
            return 0.;
        }
        let held = share * self.experts;
        let misses = self.misses(share);
        let hits = 1. - misses;
        let all_held = (0..self.choices as u64)
            .map(|i| {
                let rem = (held - i as f64).max(0.);
                let num = hits * rem;
                let den = num + misses * held;
                if den <= 0. { 0. } else { num / den }
            })
            .product::<f64>();
        (1. - all_held).clamp(0., 1.)
    }

    /// `D(r) = Σ_j (1 − (1 − p_j)^r)`: the expected distinct experts `rows`
    /// independent rows route under this distribution.
    pub fn routed(&self, rows: f64) -> f64 {
        if !rows.is_finite() || rows <= 0. {
            return 0.;
        }
        if (rows - 1.).abs() <= f64::EPSILON {
            return self.choices;
        }
        self.probs.iter().map(|&p| 1. - (1. - p).powf(rows)).sum()
    }

    /// Exact discrete expected hits gained per layer per pass of `rows` rows
    /// by increasing residency from `slot` to `slot + 1` experts:
    /// `D(rows) · [h((slot + 1) / E, rows) − h(slot / E, rows)] = 1 − (1 − p_slot)^rows`.
    /// At `rows = 1`, equals `p_slot = k · [h((slot + 1) / E) − h(slot / E)]`.
    /// Zero once `slot >= E` or `rows <= 0`.
    pub fn marginal_hits(&self, slot: u64, rows: f64) -> f64 {
        if !rows.is_finite() || rows <= 0. {
            return 0.;
        }
        let Ok(index) = usize::try_from(slot) else {
            return 0.;
        };
        let Some(&p) = self.probs.get(index) else {
            return 0.;
        };
        if (rows - 1.).abs() <= f64::EPSILON {
            p
        } else {
            1. - (1. - p).powf(rows)
        }
    }
}
