//! Measured per-layer exponential-decay half-life selection (`HALF_LIVES` ×
//! per-layer Mattson stacks): the single owner of what decode history predicts
//! (`p_∞` and the history tie-break order).
//!
//! Each half-life `h` in [`HALF_LIVES`] tracks every expert's decayed read count
//! via its equivalent step [`Score`] (`h · log2 Σ 2^(t/h)`, or last read at
//! `h = 0`), together with the layer's equivalent step across all decode steps
//! `steps_score`. The normalized decayed rate
//! `r_e(h) = 2^((score_e − steps_score) / h)` lies strictly in `[0, 1]`, sums
//! to the active choices `k` across all experts, and is strictly monotone in
//! `Score` with zero rescaling and zero tuned constants.
//!
//! Each half-life also maintains a per-layer Mattson priority stack counting
//! exponentially decayed decode misses at each layer's nominal share of its
//! group's live capacity. Each layer independently selects the half-life with
//! the fewest decayed misses (breaking ties toward longer half-lives so
//! frequency skew is preserved during cold start and warmup), letting skewed
//! layers expose high `p_∞` while flat or bursty layers select short decay.

use super::super::horizon::Tier;
use super::super::watcher::Step;
use std::mem::size_of;

/// The half-lives, in decode steps, the history selector measures reads by.
/// `f64::INFINITY` tracks exact un-decayed frequency (`count / steps`), preserving
/// stationary Zipf tails over long sessions without `exp2`.
pub(super) const HALF_LIVES: [f64; 13] = [0., 1., 2., 4., 8., 16., 32., 64., 128., 256., 512., 1024., f64::INFINITY];

/// Half-life, in decode steps, of the exponentially decayed miss counts used
/// to select the live candidate. Decaying miss counts prevents earlier
/// sessions from locking in a stale half-life across workload shifts.
const MISS_HALF_LIFE_STEPS: f64 = 128.0;

/// An expert's reuse as its equivalent step: greater is more reused. An expert
/// never read scores below every other.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Score(f64);

impl Score {
    pub(super) const NEVER: Self = Self(f64::NEG_INFINITY);

    /// The score of one read at step `step`, at any half-life.
    #[inline]
    pub(super) fn at(step: Step) -> Self {
        Self(step as f64)
    }

    /// The score of the reads of `self` and of `other` together at finite
    /// half-life `half_life`: `h · log2(2^(a/h) + 2^(b/h))`, their later at `h = 0`.
    #[inline]
    pub(super) fn sum(self, other: Self, half_life: f64) -> Self {
        debug_assert!(half_life.is_finite(), "Score::sum requires a finite half-life");
        let (low, high) = if self <= other { (self.0, other.0) } else { (other.0, self.0) };
        if half_life == 0. || low == f64::NEG_INFINITY {
            return Self(high);
        }
        let diff = (low - high) / half_life;
        if diff < -60. {
            return Self(high);
        }
        Self(high + half_life * (1. + diff.exp2()).log2())
    }
}

impl Eq for Score {}

impl PartialOrd for Score {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Score {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// One expert's logged decode reads at a single half-life.
#[derive(Clone, Copy, Debug)]
struct Logged {
    score: Score,
    last: Option<Step>,
    order: u64,
}

impl Logged {
    const NONE: Self = Self { score: Score::NEVER, last: None, order: 0 };
}

/// Total history order over read experts at one half-life, least reused first:
/// equivalent step [`Score`], then last decode step, then logging order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct HistoryRank {
    score: Score,
    last: Option<Step>,
    order: u64,
}

/// Sentinel index in `Measure::pos` when an expert is not currently in the
/// layer's live min-heap cache.
const NOT_IN_HEAP: u32 = u32::MAX;

/// Per-tier indexed min-heap Mattson stack for one half-life: tracks the live
/// `slots`-sized resident set and exponentially decayed misses per layer in
/// `O(K log slots)` per decode step with zero per-step allocations.
struct TierStack {
    heaps: Vec<Vec<usize>>,
    pos: Vec<Vec<u32>>,
    /// Insertion `token_step` of an expert currently in `heaps[layer]` that
    /// entered via a miss and has not yet earned its incremental first-reuse
    /// credit (`None` for baseline already-resident hits, so promoting
    /// unrelated one-shot misses never gets credited for baseline resident
    /// hits). Storing the insertion step attributes a delayed first-reuse hit
    /// at `now` with `0.5^((now - insert_step) / MISS_HALF_LIFE_STEPS)`,
    /// matching the exact decayed weight of its own insertion miss in `misses`.
    promoted: Vec<Vec<Option<u64>>>,
    /// Displacement `token_step` of a baseline resident expert (`promoted ==
    /// None`) evicted by an entering miss; a subsequent miss on it charges a
    /// cohort-aligned debit `0.5^((now - disp_step) / MISS_HALF_LIFE_STEPS)`
    /// against incremental promotion savings.
    displaced: Vec<Vec<Option<u64>>>,
    misses: Vec<f64>,
    promoted_hits: Vec<f64>,
    displaced_hits: Vec<f64>,
    live_slots: Vec<usize>,
}

impl TierStack {
    fn new(experts: &[usize]) -> Self {
        Self {
            heaps: experts.iter().map(|&n| Vec::with_capacity(n)).collect(),
            pos: experts.iter().map(|&n| vec![NOT_IN_HEAP; n]).collect(),
            promoted: experts.iter().map(|&n| vec![None; n]).collect(),
            displaced: experts.iter().map(|&n| vec![None; n]).collect(),
            misses: vec![0.0; experts.len()],
            promoted_hits: vec![0.0; experts.len()],
            displaced_hits: vec![0.0; experts.len()],
            live_slots: vec![0; experts.len()],
        }
    }

    #[inline]
    fn cohort_weight(now: u64, cohort_step: u64) -> f64 {
        0.5_f64.powf(now.saturating_sub(cohort_step) as f64 / MISS_HALF_LIFE_STEPS)
    }

    #[inline]
    fn rank(layers: &[Vec<Logged>], layer: usize, expert: usize) -> HistoryRank {
        let Logged { score, last, order } = layers[layer][expert];
        HistoryRank { score, last, order }
    }

    #[inline]
    fn sift_up(&mut self, layers: &[Vec<Logged>], layer: usize, mut idx: usize) {
        let expert = self.heaps[layer][idx];
        let rank = Self::rank(layers, layer, expert);
        while idx > 0 {
            let parent = (idx - 1) / 2;
            let p_expert = self.heaps[layer][parent];
            if rank < Self::rank(layers, layer, p_expert) {
                self.heaps[layer][idx] = p_expert;
                self.pos[layer][p_expert] = idx as u32;
                idx = parent;
            } else {
                break;
            }
        }
        self.heaps[layer][idx] = expert;
        self.pos[layer][expert] = idx as u32;
    }

    #[inline]
    fn sift_down(&mut self, layers: &[Vec<Logged>], layer: usize, mut idx: usize) {
        let len = self.heaps[layer].len();
        let expert = self.heaps[layer][idx];
        let rank = Self::rank(layers, layer, expert);
        loop {
            let left = 2 * idx + 1;
            if left >= len {
                break;
            }
            let mut smallest = left;
            let mut smallest_expert = self.heaps[layer][left];
            let mut smallest_rank = Self::rank(layers, layer, smallest_expert);
            let right = left + 1;
            if right < len {
                let r_expert = self.heaps[layer][right];
                let r_rank = Self::rank(layers, layer, r_expert);
                if r_rank < smallest_rank {
                    smallest = right;
                    smallest_expert = r_expert;
                    smallest_rank = r_rank;
                }
            }
            if smallest_rank < rank {
                self.heaps[layer][idx] = smallest_expert;
                self.pos[layer][smallest_expert] = idx as u32;
                idx = smallest;
            } else {
                break;
            }
        }
        self.heaps[layer][idx] = expert;
        self.pos[layer][expert] = idx as u32;
    }

    #[inline]
    fn heap_push(&mut self, layers: &[Vec<Logged>], layer: usize, expert: usize) {
        let idx = self.heaps[layer].len();
        self.heaps[layer].push(expert);
        self.pos[layer][expert] = idx as u32;
        self.sift_up(layers, layer, idx);
    }

    #[inline]
    fn heap_pop_min(&mut self, layers: &[Vec<Logged>], layer: usize) -> usize {
        let popped = self.heaps[layer].swap_remove(0);
        self.pos[layer][popped] = NOT_IN_HEAP;
        if !self.heaps[layer].is_empty() {
            let moved = self.heaps[layer][0];
            self.pos[layer][moved] = 0;
            self.sift_down(layers, layer, 0);
        }
        popped
    }

    #[inline]
    fn heap_remove(&mut self, layers: &[Vec<Logged>], layer: usize, expert: usize) {
        let idx = self.pos[layer][expert] as usize;
        let removed = self.heaps[layer].swap_remove(idx);
        debug_assert_eq!(removed, expert);
        self.pos[layer][expert] = NOT_IN_HEAP;
        if idx < self.heaps[layer].len() {
            let moved = self.heaps[layer][idx];
            self.pos[layer][moved] = idx as u32;
            if idx > 0 && Self::rank(layers, layer, moved) < Self::rank(layers, layer, self.heaps[layer][(idx - 1) / 2]) {
                self.sift_up(layers, layer, idx);
            } else {
                self.sift_down(layers, layer, idx);
            }
        }
    }

    fn prepare_step(
        &mut self,
        layers: &[Vec<Logged>],
        layer: usize,
        token_step: u64,
        experts: &[usize],
        slots: usize,
        miss_decay: f64,
        reinsert: &mut Vec<usize>,
    ) {
        self.live_slots[layer] = slots;
        while self.heaps[layer].len() > slots {
            let popped = self.heap_pop_min(layers, layer);
            self.promoted[layer][popped] = None;
            self.displaced[layer][popped] = None;
        }
        let mut misses = 0u64;
        let mut promoted_hits = 0.0f64;
        let mut displaced_hits = 0.0f64;
        for &expert in experts {
            if self.pos[layer][expert] == NOT_IN_HEAP {
                misses += 1;
                if let Some(disp_step) = self.displaced[layer][expert].take() {
                    displaced_hits += Self::cohort_weight(token_step, disp_step);
                }
            } else if let Some(ins_step) = self.promoted[layer][expert].take() {
                promoted_hits += Self::cohort_weight(token_step, ins_step);
            }
        }
        self.misses[layer] = self.misses[layer] * miss_decay + misses as f64;
        self.promoted_hits[layer] = self.promoted_hits[layer] * miss_decay + promoted_hits;
        self.displaced_hits[layer] = self.displaced_hits[layer] * miss_decay + displaced_hits;
        reinsert.clear();
        for &expert in experts {
            if self.pos[layer][expert] != NOT_IN_HEAP {
                self.heap_remove(layers, layer, expert);
                reinsert.push(expert);
            }
        }
    }

    fn finish_step(
        &mut self,
        layers: &[Vec<Logged>],
        layer: usize,
        token_step: u64,
        slots: usize,
        reinsert: &[usize],
        entering: &[usize],
    ) {
        if slots == 0 {
            return;
        }
        for &expert in reinsert {
            self.heap_push(layers, layer, expert);
        }
        // `entering` is sorted ascending by `HistoryRank`; walk descending so
        // the highest-ranked misses take available slots first and admit an
        // eviction only when the entering expert strictly outranks the heap's
        // coldest resident (keeping `heaps[layer]` equal to the exact
        // top-`slots` set under this measure's own `HistoryRank`).
        for &expert in entering.iter().rev() {
            if self.pos[layer][expert] == NOT_IN_HEAP {
                if self.heaps[layer].len() >= slots {
                    let min_expert = self.heaps[layer][0];
                    if Self::rank(layers, layer, expert) <= Self::rank(layers, layer, min_expert) {
                        break;
                    }
                    let evicted = self.heap_pop_min(layers, layer);
                    if self.promoted[layer][evicted].is_none() {
                        // Displaced a baseline resident expert that had already hit.
                        self.displaced[layer][evicted] = Some(token_step);
                    }
                    self.promoted[layer][evicted] = None;
                }
                self.heap_push(layers, layer, expert);
                self.promoted[layer][expert] = Some(token_step);
                self.displaced[layer][expert] = None;
            }
        }
    }

    fn bytes(&self) -> u64 {
        let heaps: usize = self.heaps.iter().map(|h| h.capacity() * size_of::<usize>()).sum();
        let pos: usize = self.pos.iter().map(|p| p.capacity() * size_of::<u32>()).sum();
        let cohorts: usize = self
            .promoted
            .iter()
            .chain(self.displaced.iter())
            .map(|v| v.capacity() * size_of::<Option<u64>>())
            .sum();
        let scalars = (self.misses.capacity()
            + self.promoted_hits.capacity()
            + self.displaced_hits.capacity())
            * size_of::<f64>()
            + self.live_slots.capacity() * size_of::<usize>();
        (size_of::<Self>() + heaps + pos + cohorts + scalars) as u64
    }
}

/// Decode history measured at one half-life: per-layer scores, equivalent step
/// across all decode steps, and per-tier indexed min-heaps (`compute` at `V`,
/// optional `host` at `V + H` on 3-tier discrete GPUs).
struct Measure {
    half_life: f64,
    miss_decay: f64,
    expert_counts: Vec<usize>,
    layers: Vec<Vec<Logged>>,
    steps_score: Vec<Score>,
    logged: u64,
    compute: TierStack,
    host: Option<TierStack>,
    scratch_entering: Vec<usize>,
    scratch_reinsert: Vec<usize>,
    scratch_host_reinsert: Vec<usize>,
}

impl Measure {
    fn new(half_life: f64, experts: &[usize]) -> Self {
        let max_experts = experts.iter().copied().max().unwrap_or(0);
        let miss_decay = 0.5_f64.powf(1.0 / MISS_HALF_LIFE_STEPS);
        Self {
            half_life,
            miss_decay,
            expert_counts: experts.to_vec(),
            layers: experts.iter().map(|&n| vec![Logged::NONE; n]).collect(),
            steps_score: vec![Score::NEVER; experts.len()],
            logged: 0,
            compute: TierStack::new(experts),
            host: None,
            scratch_entering: Vec::with_capacity(max_experts),
            scratch_reinsert: Vec::with_capacity(max_experts),
            scratch_host_reinsert: Vec::with_capacity(max_experts),
        }
    }

    #[inline]
    fn rank(&self, layer: usize, expert: usize) -> HistoryRank {
        TierStack::rank(&self.layers, layer, expert)
    }

    fn fill_entering(&mut self, layer: usize, experts: &[usize]) {
        self.scratch_entering.clear();
        self.scratch_entering.extend_from_slice(experts);
        let layer_logged = &self.layers[layer];
        self.scratch_entering.sort_by_key(|&expert| {
            let Logged { score, last, order } = layer_logged[expert];
            HistoryRank { score, last, order }
        });
    }

    fn read_decode_tiered(
        &mut self,
        layer: usize,
        token_step: u64,
        step: Step,
        experts: &[usize],
        compute_slots: usize,
        host_slots: usize,
    ) {
        self.compute.prepare_step(
            &self.layers,
            layer,
            token_step,
            experts,
            compute_slots,
            self.miss_decay,
            &mut self.scratch_reinsert,
        );
        let track_host = host_slots > compute_slots || self.host.is_some();
        if track_host {
            let counts = &self.expert_counts;
            let host = self.host.get_or_insert_with(|| TierStack::new(counts));
            host.prepare_step(
                &self.layers,
                layer,
                token_step,
                experts,
                host_slots,
                self.miss_decay,
                &mut self.scratch_host_reinsert,
            );
        }

        self.fill_entering(layer, experts);
        for i in 0..self.scratch_entering.len() {
            let expert = self.scratch_entering[i];
            self.logged += 1;
            self.layers[layer][expert].order = self.logged;
        }
        if self.half_life.is_infinite() {
            self.steps_score[layer] = if self.steps_score[layer] == Score::NEVER {
                Score(1.0)
            } else {
                Score(self.steps_score[layer].0 + 1.0)
            };
            for &expert in experts {
                let logged = &mut self.layers[layer][expert];
                logged.score = if logged.score == Score::NEVER {
                    Score(1.0)
                } else {
                    Score(logged.score.0 + 1.0)
                };
                logged.last = logged.last.max(Some(step));
            }
        } else {
            let now = Score::at(token_step);
            self.steps_score[layer] = self.steps_score[layer].sum(now, self.half_life);
            for &expert in experts {
                let logged = &mut self.layers[layer][expert];
                logged.score = logged.score.sum(now, self.half_life);
                logged.last = logged.last.max(Some(step));
            }
        }

        self.fill_entering(layer, experts);
        self.compute.finish_step(
            &self.layers,
            layer,
            token_step,
            compute_slots,
            &self.scratch_reinsert,
            &self.scratch_entering,
        );
        if let Some(host) = self.host.as_mut() {
            host.finish_step(
                &self.layers,
                layer,
                token_step,
                host_slots,
                &self.scratch_host_reinsert,
                &self.scratch_entering,
            );
        }
    }

    /// Normalized decayed decode rate for `(layer, expert)` in `[0, 1]`, or
    /// `None` before the first decode step at `layer`.
    #[inline]
    fn rate(&self, layer: usize, expert: usize, harmonic: f64) -> Option<f64> {
        let steps = self.steps_score[layer];
        if steps == Score::NEVER {
            return None;
        }
        let score = self.layers[layer][expert].score;
        if score == Score::NEVER {
            return Some(0.0);
        }
        let rate = if self.half_life == 0. {
            // Pure recency: harmonic-normalized inverse age `(1 / (1 + age)) / H(steps)`,
            // the step-space analog of `S_eff(h)` that never underflows against route noise.
            let age = (steps.0 - score.0).max(0.0);
            1.0 / ((1.0 + age) * harmonic)
        } else if self.half_life.is_infinite() {
            // Unbounded stationary frequency: exact `count / steps`, no `exp2`.
            score.0 / steps.0
        } else {
            ((score.0 - steps.0) / self.half_life).exp2()
        };
        Some(rate.clamp(0.0, 1.0))
    }

    /// Fixed memory charge (constant in run length).
    fn bytes(&self) -> u64 {
        let layers: usize = self.layers.iter().map(|l| l.capacity() * size_of::<Logged>()).sum();
        let steps = self.steps_score.capacity() * size_of::<Score>();
        let counts = self.expert_counts.capacity() * size_of::<usize>();
        let scratch = (self.scratch_entering.capacity()
            + self.scratch_reinsert.capacity()
            + self.scratch_host_reinsert.capacity())
            * size_of::<usize>();
        let host_bytes = self.host.as_ref().map_or(0, TierStack::bytes);
        (size_of::<Self>() + layers + steps + counts + scratch) as u64 + self.compute.bytes() + host_bytes
    }
}

/// Per-layer live half-life selector across [`HALF_LIVES`]: the single owner of
/// what decode history predicts at both `Tier::COMPUTE` (`V`) and `Tier::HOST` (`V + H`).
pub(super) struct History {
    measures: Vec<Measure>,
    decode_steps: Vec<u64>,
    harmonic: Vec<f64>,
    live: Vec<usize>,
    live_host: Vec<usize>,
    has_host_tier: bool,
}

impl History {
    pub(super) fn new(experts: &[usize]) -> Self {
        let measures = HALF_LIVES.iter().map(|&half_life| Measure::new(half_life, experts)).collect();
        Self {
            measures,
            decode_steps: vec![0; experts.len()],
            harmonic: vec![0.0; experts.len()],
            live: vec![HALF_LIVES.len() - 1; experts.len()],
            live_host: vec![HALF_LIVES.len() - 1; experts.len()],
            has_host_tier: false,
        }
    }

    #[inline]
    fn live_measure(&self, layer: usize) -> &Measure {
        &self.measures[self.live[layer]]
    }

    #[inline]
    fn live_measure_for(&self, layer: usize, tier: Tier) -> &Measure {
        match tier {
            Tier::HOST if self.has_host_tier => &self.measures[self.live_host[layer]],
            _ => &self.measures[self.live[layer]],
        }
    }

    #[inline]
    pub(super) fn has_host_tier(&self) -> bool {
        self.has_host_tier
    }

    pub(super) fn read_decode(&mut self, layer: usize, step: Step, experts: &[usize], slots: usize) {
        self.read_decode_tiered(layer, step, experts, slots, slots);
    }

    pub(super) fn read_decode_tiered(
        &mut self,
        layer: usize,
        step: Step,
        experts: &[usize],
        compute_slots: usize,
        host_slots: usize,
    ) {
        self.decode_steps[layer] += 1;
        let token_step = self.decode_steps[layer];
        self.harmonic[layer] += 1.0 / token_step as f64;
        if host_slots > compute_slots {
            self.has_host_tier = true;
        }
        for measure in &mut self.measures {
            measure.read_decode_tiered(layer, token_step, step, experts, compute_slots, host_slots);
        }
        self.live[layer] = (0..HALF_LIVES.len())
            .min_by(|&a, &b| {
                self.measures[a].compute.misses[layer]
                    .total_cmp(&self.measures[b].compute.misses[layer])
                    .then_with(|| b.cmp(&a))
            })
            .expect("HALF_LIVES is non-empty");
        if self.has_host_tier {
            self.live_host[layer] = (0..HALF_LIVES.len())
                .min_by(|&a, &b| {
                    let ma = self.measures[a].host.as_ref().map_or(self.measures[a].compute.misses[layer], |h| h.misses[layer]);
                    let mb = self.measures[b].host.as_ref().map_or(self.measures[b].compute.misses[layer], |h| h.misses[layer]);
                    ma.total_cmp(&mb).then_with(|| b.cmp(&a))
                })
                .expect("HALF_LIVES is non-empty");
        } else {
            self.live_host[layer] = self.live[layer];
        }
    }

    #[inline]
    pub(super) fn rate(&self, layer: usize, expert: usize) -> Option<f64> {
        self.live_measure(layer).rate(layer, expert, self.harmonic[layer])
    }

    #[inline]
    pub(super) fn rate_for(&self, layer: usize, expert: usize, tier: Tier) -> Option<f64> {
        self.live_measure_for(layer, tier).rate(layer, expert, self.harmonic[layer])
    }

    #[inline]
    pub(super) fn rank(&self, layer: usize, expert: usize) -> HistoryRank {
        self.live_measure(layer).rank(layer, expert)
    }

    #[inline]
    pub(super) fn rank_for(&self, layer: usize, expert: usize, tier: Tier) -> HistoryRank {
        self.live_measure_for(layer, tier).rank(layer, expert)
    }

    #[inline]
    pub(super) fn decode_steps(&self, layer: usize) -> u64 {
        self.decode_steps[layer]
    }

    /// Observed incremental counterfactual VRAM reuse
    /// `max(0, promoted_hits - displaced_hits) / misses` at `layer`'s winning
    /// half-life Mattson stack (`compute` tier at live VRAM `slots`).
    ///
    /// Credits only first-reuse hits on experts that entered via a miss
    /// (excluding baseline already-resident hits), subtracts misses on
    /// baseline resident experts displaced by promoted misses, and returns
    /// `0.0` immediately whenever `live_slots[layer] == 0`.
    #[inline]
    pub(super) fn compute_saved_reads(&self, layer: usize) -> f64 {
        let stack = &self.live_measure(layer).compute;
        if stack.live_slots[layer] == 0 {
            return 0.0;
        }
        let misses = stack.misses[layer];
        let net_hits = (stack.promoted_hits[layer] - stack.displaced_hits[layer]).max(0.0);
        if misses > 0.0 && net_hits > 0.0 {
            (net_hits / misses).min(1.0)
        } else {
            0.0
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        let measures: u64 = self.measures.iter().map(Measure::bytes).sum();
        let meta = size_of::<Self>()
            + self.live.capacity() * size_of::<usize>()
            + self.live_host.capacity() * size_of::<usize>()
            + self.decode_steps.capacity() * size_of::<u64>()
            + self.harmonic.capacity() * size_of::<f64>();
        measures + meta as u64
    }
}
