//! The streamed decode estimate: what a streamed plan's decode step takes on
//! this machine, from the plan's structure and the machine's stored figures
//! alone. No model's own measurement enters it, so a model never loaded is
//! estimated as one loaded many times.
//!
//! - **Misses** ([`MissModel`]): the one generic model of how a bank of a
//!   share `s` of a layer's experts misses its routed experts, the share
//!   `m(s, r)` of a step's distinct routed experts it lacks, from that layer's
//!   `E` and `k` under a single Zipf locality assumption. A layer reads `D(r)`
//!   distinct experts a step of `r` rows, so a bank of `slots` misses
//!   `m(slots/E, r)·D(r)` of them, spread over steps as evenly as they fall;
//!   of those misses, the ones a host tier also lacks (`m(host/E, r)·D(r)`,
//!   the tier inclusive of the bank) are read from the file and the rest from
//!   the tier. A layer's misses of a step are one request at its route, a
//!   share `q(s)` of a row's steps requesting.
//! - **Lines**: the GPU's over each layer's expert from the executor's
//!   costs ([`crate::ExpertPass::lines`]), one expert's stored bytes from the plan,
//!   a host tier's record read at the host memory's line, a CPU site's
//!   misses where the plan has one at the site's lines of a reference form
//!   scaled by the record's bytes, the file's reads at the
//!   model store's read line and, with no host tier, a request's landing
//!   past its last read at one record's device convert (its landing launch
//!   converts each record as its read lands), all measured by the
//!   measurement job
//!   (the executor's `StreamedFigures`).
//! - **The step** is the one step model's ([`crate::step`]) on `C`, the
//!   step's compute in the form its holding decodes in ([`FormSeconds`]),
//!   with no read ahead: a hint saves only what it lands before its layer,
//!   which no stored figure prices. A bank holding every streamed layer's
//!   experts decodes the resident forms and misses nothing
//!   ([`StreamedLayers::whole`]); any smaller one the streamed forms, whose
//!   route, landing launch and CPU site entries cost at any misses, none
//!   included, so the last slot that makes the bank whole saves them too.
//!
//! A load prices its experts' decisions on the same step ([`DecodePrice`]):
//! at each layer its own decode has read this session, what that decode
//! read ([`LiveDecode`]), and the generic model only at a layer it has not,
//! at its decode's rows and context.
//! Nothing it counts is stored. Whether two-row decode runs is no
//! projection of this step's: it is the measured regime's
//! ([`crate::regime`]).
//!
use crate::expert_lines::ExpertLines;
use crate::lines::ReadLine;
use crate::miss_model::MissModel;
use crate::step::{LayerLoad, LayerRun, ReadAhead, StepInputs};
use std::collections::HashMap;


/// What a bank of some size misses at a layer: the share of a step's routed
/// experts it lacks, and the share of a single row's steps that miss at all.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shares {
    misses: f64,
    requests: f64,
}

/// A layer's decode reads as a load counted them, each entry the count of
/// those at or past that depth in the ranking's stack: what a bank of that
/// many slots misses. The last entry counts first reads, which miss a bank of
/// any size.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerReads {
    misses: Vec<u64>,
    requests: Vec<u64>,
}

impl LayerReads {
    /// The reads of `misses` and steps of `requests` by depth, one bucket a
    /// depth and the last the first reads.
    pub fn of_depths(misses: &[u64], requests: &[u64]) -> Self {
        assert_eq!(misses.len(), requests.len(), "a layer's reads and steps are by one depth");
        let tails = |counts: &[u64]| {
            let mut tails = counts.to_vec();
            for depth in (0..tails.len().saturating_sub(1)).rev() {
                tails[depth] += tails[depth + 1];
            }
            tails
        };
        Self { misses: tails(misses), requests: tails(requests) }
    }

    /// The fewest slots past which a bigger bank catches no further read: the
    /// depth past the deepest read found in the stack; none of a layer that
    /// has found no read there yet.
    fn saturation(&self) -> Option<u64> {
        let first = *self.misses.last().expect("a layer's reads have a first-read bucket");
        let found = self.misses.iter().position(|&tail| tail == first).expect("the last bucket is its own tail");
        (found > 0).then_some(found as u64)
    }
}

/// What a load's counted decode read and ran this session
/// (the executor's `experts::directory::Stack::live`): its layers' reads, its
/// steps, their mean rows (exact rows: a front row reads nothing of its own
/// step) and context tokens, and what its front rows foresaw of them
/// (counted by the ranking, which no price reads).
#[derive(Clone, Debug, PartialEq)]
pub struct LiveDecode {
    pub layers: Vec<LayerReads>,
    pub steps: u64,
    pub rows: f64,
    pub depth: u32,
}

impl LiveDecode {
    /// What `layer`'s decode read at a bank of `slots`: where the layer read
    /// anything, its measured shares; where it read nothing, `model`'s, the
    /// generic model's bound. A layer that read has a measured share at
    /// every depth of its stack: a read found at depth `d` misses every bank
    /// of `d` slots or fewer, and its first read misses a bank of any size,
    /// so every tail counts at least that read. The measurement is used
    /// whole, from its first read: no weight is set between it and the
    /// model. A step of several rows missing at all with a row's share `q`
    /// misses with `1 − (1 − q)^rows`, so its requests count at `q`.
    fn shares(&self, layer: usize, slots: usize, model: impl FnOnce() -> Shares) -> Shares {
        let reads = &self.layers[layer];
        let all = reads.misses[0];
        if all == 0 || self.steps == 0 || !self.rows.is_finite() || self.rows <= 0. {
            return model();
        }
        let at = slots.min(reads.misses.len() - 1);
        let missing = (reads.requests[at] as f64 / self.steps as f64).min(1.);
        Shares { misses: reads.misses[at] as f64 / all as f64, requests: 1. - (1. - missing).powf(self.rows.recip()) }
    }

    /// The distinct experts a step of `layer` read, its mean over the
    /// counted steps (each read counted once, at its depth); none where it
    /// read nothing, where the generic model's `D(r)` stands.
    fn routed(&self, layer: usize) -> Option<f64> {
        if self.steps == 0 {
            return None;
        }
        match self.layers[layer].misses[0] {
            0 => None,
            all => Some(all as f64 / self.steps as f64),
        }
    }

    /// The fewest slots past which its reads stop falling
    /// ([`LayerReads::saturation`]): the deepest layer's; none before any
    /// layer found a read in its stack.
    fn saturation(&self) -> Option<u64> {
        self.layers.iter().filter_map(LayerReads::saturation).max()
    }
}

/// A banked plan's decode step compute in each form it decodes in
/// (`LaunchPrices::launch`): `resident` while its bank holds every
/// streamed layer's experts and decode runs the resident forms, `streamed`
/// otherwise, the streamed forms' entries and their submission boundaries
/// beside them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FormSeconds {
    pub resident: f64,
    pub streamed: f64,
}

/// One streamed layer's structural parameters: its expert count `E`, its
/// routed experts selected per row `k`, and whether it belongs to a banked
/// drafter rather than the target model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamedLayer {
    pub experts: u64,
    pub choices: u64,
    pub draft: bool,
}

/// Target-only and drafter-only projections of a bank's [`StreamedLayers`] and
/// [`HeldSlots`], returned by [`StreamedLayers::partition_draft`].
pub struct StreamedPartition {
    pub target: Option<(StreamedLayers, HeldSlots)>,
    pub draft: Option<(StreamedLayers, HeldSlots)>,
}

/// A streamed plan's layers as the estimate prices them, in decoder order,
/// as runs of consecutive layers alike: each run's `E`, `k`, role (target vs
/// draft), generic miss model, lines, and layer count.
#[derive(Clone)]
pub struct StreamedLayers {
    runs: Vec<StreamedRun>,
    /// Each layer's lines, in decoder order.
    lines: std::sync::Arc<[ExpertLines]>,
}

/// Consecutive streamed layers of one kind: `experts` each, `choices` per row,
/// priced by one line, `layers` of them.
#[derive(Clone)]
struct StreamedRun {
    experts: u64,
    choices: u64,
    draft: bool,
    model: MissModel,
    layers: usize,
}

impl StreamedLayers {
    /// Target layers of `experts` experts each, routing `choices` a row, each
    /// priced by its `lines` (a load's own), in decoder order: consecutive
    /// layers of equal experts and lines one run.
    ///
    /// # Panics
    /// Where there is no layer, or a layer has no lines of its own.
    pub fn new(experts: Vec<u64>, choices: u64, lines: std::sync::Arc<[ExpertLines]>) -> Self {
        let specs = experts
            .into_iter()
            .map(|experts| StreamedLayer { experts, choices, draft: false })
            .collect();
        Self::of_layers(specs, lines)
    }

    /// Streamed layers with per-layer `(experts, choices, draft)` descriptors,
    /// each priced by its `lines`, in decoder order: consecutive layers with
    /// identical descriptors and lines merge into one run.
    ///
    /// # Panics
    /// Where there is no layer, or `lines.len() != layers.len()`.
    pub fn of_layers(layers: Vec<StreamedLayer>, lines: std::sync::Arc<[ExpertLines]>) -> Self {
        assert!(!layers.is_empty(), "a streamed plan streams a layer");
        assert_eq!(lines.len(), layers.len(), "a streamed layer's lines are its own");
        let mut runs = Vec::<StreamedRun>::new();
        for (idx, layer) in layers.iter().enumerate() {
            match runs.last_mut() {
                Some(run)
                    if run.experts == layer.experts
                        && run.choices == layer.choices
                        && run.draft == layer.draft
                        && lines[idx - 1] == lines[idx] =>
                {
                    run.layers += 1;
                }
                _ => runs.push(StreamedRun {
                    experts: layer.experts,
                    choices: layer.choices,
                    draft: layer.draft,
                    model: MissModel::of(layer.experts, layer.choices),
                    layers: 1,
                }),
            }
        }
        Self { runs, lines }
    }

    /// Per-layer expert lines in decoder order.
    pub fn lines(&self) -> &[ExpertLines] {
        &self.lines
    }

    /// Whether any streamed layer belongs to a banked drafter.
    pub fn has_draft(&self) -> bool {
        self.runs.iter().any(|run| run.draft)
    }

    /// Project this bank's streamed layers and `held` holdings onto either its
    /// target layers (`want_draft == false`) or its banked drafter layers
    /// (`want_draft == true`). Returns `None` if no layer matches `want_draft`.
    fn filter_draft(&self, held: &HeldSlots, want_draft: bool) -> Option<(Self, HeldSlots)> {
        let mut runs = Vec::<StreamedRun>::new();
        let mut lines = Vec::<ExpertLines>::new();
        let mut per_layer_held = held.is_per_layer().then(Vec::new);
        let mut layer_idx = 0usize;
        for run in &self.runs {
            if run.draft == want_draft {
                let slice = &self.lines[layer_idx..layer_idx + run.layers];
                match runs.last_mut() {
                    Some(prev)
                        if prev.experts == run.experts
                            && prev.choices == run.choices
                            && prev.draft == run.draft
                            && lines.last() == slice.first() =>
                    {
                        prev.layers += run.layers;
                    }
                    _ => runs.push(run.clone()),
                }
                lines.extend_from_slice(slice);
                if let Some(ref mut held_layers) = per_layer_held {
                    held_layers.extend((layer_idx..layer_idx + run.layers).map(|i| held.layer(i)));
                }
            }
            layer_idx += run.layers;
        }
        if runs.is_empty() {
            return None;
        }
        let filtered_held = match per_layer_held {
            Some(layers) => HeldSlots::per_layer(layers),
            None => held.clone(),
        };
        Some((Self { runs, lines: std::sync::Arc::from(lines) }, filtered_held))
    }

    /// Partition this bank's streamed layers and `held` holdings into its
    /// target-only layers (`!draft`) and drafter-only layers (`draft`).
    pub fn partition_draft(&self, held: &HeldSlots) -> StreamedPartition {
        StreamedPartition {
            target: self.filter_draft(held, false),
            draft: self.filter_draft(held, true),
        }
    }

    /// The streamed layers.
    pub fn layers(&self) -> usize {
        self.runs.iter().map(|run| run.layers).sum()
    }

    /// Whether holding `held` makes the bank whole: its slots hold every
    /// streamed layer's experts, so decode runs the resident forms and
    /// misses nothing. The one decision of which form a holding decodes in.
    pub fn whole(&self, held: &HeldSlots) -> bool {
        let mut layer = 0usize;
        for run in &self.runs {
            for at in layer..layer + run.layers {
                if (held.layer(at).0 as u64) < run.experts {
                    return false;
                }
            }
            layer += run.layers;
        }
        true
    }

    /// Prepare the deduplicated step patterns of a period of `rows` rows
    /// holding `held` (and `live`'s reads where counted), reusable across
    /// compute times (such as context depths) via
    /// [`StreamedPeriod::step_seconds`].
    pub fn prepare(&self, live: Option<&LiveDecode>, held: &HeldSlots, rows: f64) -> StreamedPeriod<'_> {
        if self.whole(held) {
            return StreamedPeriod { layers: self, kind: PeriodKind::Whole };
        }
        if let Some((mean_service, mean_link)) = self.no_file_means(live, held, rows) {
            return StreamedPeriod {
                layers: self,
                kind: PeriodKind::NoFile { mean_service, mean_link },
            };
        }
        StreamedPeriod {
            layers: self,
            kind: PeriodKind::WithFile(self.period(live, held, rows)),
        }
    }

    /// Closed-form exact mean `(service, link)` over one period when zero
    /// layers have file misses (`filed == 0` everywhere): with zero file reads
    /// and `ReadAhead::NONE`, `Device::free` never advances so layers are
    /// additive and independent, and each layer takes at most 3 distinct tier
    /// miss counts (`0`, `q`, `q + 1`) across the period. Returns `None` if
    /// any layer has `filed > 0`.
    fn no_file_means(&self, live: Option<&LiveDecode>, held: &HeldSlots, rows: f64) -> Option<(f64, f64)> {
        let period = self.runs.iter().map(|run| run.experts).max().expect("a streamed plan streams a layer") as usize;
        let inv_period = 1.0 / period as f64;
        let mut mean_service = 0.0f64;
        let mut mean_link = 0.0f64;
        let mut layer = 0usize;
        for run in &self.runs {
            let model = |slots: usize| generic_shares(&run.model, slots as f64 / run.experts as f64, rows);
            let eval_layer = |lines: &ExpertLines,
                              shares: &dyn Fn(usize) -> Shares,
                              routed: f64,
                              (vram, host): (usize, usize),
                              count: usize|
             -> Option<(f64, f64)> {
                let misses = |slots: usize| (shares(slots).misses * routed * period as f64).round() as usize;
                let total = misses(vram);
                let filed = misses(vram.saturating_add(host)).min(total);
                if filed > 0 {
                    return None;
                }
                let missing = 1. - (1. - shares(vram).requests).powf(rows);
                let requests = ((missing * period as f64).round() as usize).clamp(total.min(1), total.min(period));
                let quiet = LayerLoad { routed, rows: run.choices as f64 * rows / routed, ..LayerLoad::default() };
                let quiet_steps = period - requests;
                let (mut svc, mut lnk) = (0.0f64, 0.0f64);
                if quiet_steps > 0 {
                    let (s, l) = StepInputs::layer_service(lines, quiet, 0.0);
                    svc += s * quiet_steps as f64;
                    lnk += l * quiet_steps as f64;
                }
                if requests > 0 {
                    let q = total / requests;
                    let r = total % requests;
                    let low_steps = requests - r;
                    if low_steps > 0 {
                        let (s, l) = StepInputs::layer_service(lines, LayerLoad { tier: q as u64, ..quiet }, 0.0);
                        svc += s * low_steps as f64;
                        lnk += l * low_steps as f64;
                    }
                    if r > 0 {
                        let (s, l) = StepInputs::layer_service(lines, LayerLoad { tier: (q + 1) as u64, ..quiet }, 0.0);
                        svc += s * r as f64;
                        lnk += l * r as f64;
                    }
                }
                let weight = count as f64 * inv_period;
                Some((svc * weight, lnk * weight))
            };
            match live {
                None if !held.is_per_layer() => {
                    let (s, l) = eval_layer(
                        &self.lines[layer],
                        &model,
                        run.model.routed(rows),
                        (held.slots, held.host),
                        run.layers,
                    )?;
                    mean_service += s;
                    mean_link += l;
                }
                None => {
                    for at in layer..layer + run.layers {
                        let (s, l) = eval_layer(
                            &self.lines[at],
                            &model,
                            run.model.routed(rows),
                            held.layer(at),
                            1,
                        )?;
                        mean_service += s;
                        mean_link += l;
                    }
                }
                Some(live) => {
                    for at in layer..layer + run.layers {
                        let routed = live.routed(at).unwrap_or_else(|| run.model.routed(rows));
                        let (s, l) = eval_layer(
                            &self.lines[at],
                            &|slots| live.shares(at, slots, || model(slots)),
                            routed,
                            held.layer(at),
                            1,
                        )?;
                        mean_service += s;
                        mean_link += l;
                    }
                }
            }
            layer += run.layers;
        }
        Some((mean_service, mean_link))
    }

    /// `T` of a decode step of `rows` rows holding `held` of each layer's
    /// experts, on `compute` (`C` of each form): a whole bank's
    /// ([`Self::whole`]) the resident form's alone; any other's the streamed
    /// form's, its file reads along `read`, its misses those its own decode
    /// read (`live`) at the layers it read, the generic model's
    /// ([`MissModel`]) elsewhere: each
    /// layer's misses and requests as whole counts over a period of the
    /// widest layer's `E` steps, each spread as evenly as integers allow,
    /// priced by the one step model over the period ([`Self::period`]), with
    /// no read ahead.
    pub fn step_seconds(&self, live: Option<&LiveDecode>, read: ReadLine, held: &HeldSlots, rows: f64, compute: FormSeconds) -> StreamedStep {
        if self.whole(held) {
            return StreamedStep { compute_seconds: compute.resident, exposed_seconds: 0., total_seconds: compute.resident };
        }
        // Closed-form exact O(L) fast path when zero layers have file misses:
        // avoids allocating or simulating the full `period × layers` table.
        if let Some((mean_service, mean_link)) = self.no_file_means(live, held, rows) {
            let compute_seconds = compute.streamed;
            let total_seconds = (compute_seconds + mean_service).max(mean_link);
            return StreamedStep {
                compute_seconds,
                exposed_seconds: total_seconds - compute_seconds,
                total_seconds,
            };
        }
        // With `live` per-layer measurements (`width == self.layers()`), nearly
        // every step across the period has a distinct `(tier, file)` vector;
        // evaluate directly over the flat period buffer without building a
        // one-shot deduplication map or cloning per-step pattern `Vec`s.
        if live.is_some() {
            let (flat, width) = self.fill_period(live, held, rows);
            let compute_seconds = compute.streamed;
            let step = step_inputs(compute_seconds, read, ReadAhead::NONE, &self.lines)
                .run_unique_no_ahead(flat.chunks_exact(width).map(|row| (row, 1)));
            return StreamedStep {
                compute_seconds,
                exposed_seconds: step.total - compute_seconds,
                total_seconds: step.total,
            };
        }
        self.prepare(None, held, rows).step_seconds(read, compute)
    }

    fn fill_period(&self, live: Option<&LiveDecode>, held: &HeldSlots, rows: f64) -> (Vec<LayerRun>, usize) {
        let period = self.runs.iter().map(|run| run.experts).max().expect("a streamed plan streams a layer") as usize;
        // Pre-coalesce consecutive layers with equal `(run, held.layer)` when
        // `live` is `None` so per-layer holdings across uniform groups still
        // run in one column per group.
        let sub_runs: Vec<(usize, usize, (usize, usize))> = if live.is_none() {
            let mut out = Vec::new();
            let mut layer = 0usize;
            for (run_idx, run) in self.runs.iter().enumerate() {
                if !held.is_per_layer() {
                    out.push((run_idx, run.layers, (held.slots, held.host)));
                } else {
                    for at in layer..layer + run.layers {
                        let pair = held.layer(at);
                        match out.last_mut() {
                            Some((last_run, count, last_pair)) if *last_run == run_idx && *last_pair == pair => {
                                *count += 1;
                            }
                            _ => out.push((run_idx, 1, pair)),
                        }
                    }
                }
                layer += run.layers;
            }
            out
        } else {
            Vec::new()
        };
        let width = match live {
            None => sub_runs.len(),
            Some(_) => self.layers(),
        };
        let mut flat = vec![LayerRun { load: LayerLoad::default(), layers: 0 }; period * width];
        match live {
            None => {
                for (col, &(run_idx, layers, pair)) in sub_runs.iter().enumerate() {
                    let run = &self.runs[run_idx];
                    let model = |slots: usize| generic_shares(&run.model, slots as f64 / run.experts as f64, rows);
                    fill_layer_period(&model, run.model.routed(rows), run.choices, pair, rows, period, layers, &mut flat, width, col);
                }
            }
            Some(live) => {
                let mut col = 0;
                let mut layer = 0;
                for run in &self.runs {
                    let model = |slots: usize| generic_shares(&run.model, slots as f64 / run.experts as f64, rows);
                    for at in layer..layer + run.layers {
                        let routed = live.routed(at).unwrap_or_else(|| run.model.routed(rows));
                        fill_layer_period(&|slots| live.shares(at, slots, || model(slots)), routed, run.choices, held.layer(at), rows, period, 1, &mut flat, width, col);
                        col += 1;
                    }
                    layer += run.layers;
                }
            }
        }
        (flat, width)
    }

    /// The period of the widest layer's `E` steps of `rows` rows holding
    /// `held`, aggregated into distinct step patterns in order first seen with
    /// their step counts: its layers' loads ([`fill_layer_period`]) as runs of
    /// consecutive layers whose inputs are one by construction, their misses
    /// and distinct experts `live`'s where it read and the generic model's
    /// elsewhere ([`LiveDecode::shares`], [`LiveDecode::routed`]).
    /// The generic model loads a kind's consecutive layers alike, so without
    /// `live` a run is its kind's (split only where per-layer holdings differ);
    /// a load's own reads differ layer by layer,
    /// so with it each layer is a run of its own. Within a period every group's
    /// `routed`, `rows`, `recall` and `layers` are fixed, so `(tier, file)`
    /// across groups identifies each distinct step exactly.
    fn period(&self, live: Option<&LiveDecode>, held: &HeldSlots, rows: f64) -> Vec<(Vec<LayerRun>, usize)> {
        #[derive(Clone, Copy)]
        struct RowKey<'a>(&'a [LayerRun]);
        impl PartialEq for RowKey<'_> {
            fn eq(&self, other: &Self) -> bool {
                self.0.len() == other.0.len()
                    && self
                        .0
                        .iter()
                        .zip(other.0)
                        .all(|(a, b)| a.load.tier == b.load.tier && a.load.file == b.load.file)
            }
        }
        impl Eq for RowKey<'_> {}
        impl std::hash::Hash for RowKey<'_> {
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
                for run in self.0 {
                    run.load.tier.hash(state);
                    run.load.file.hash(state);
                }
            }
        }

        let (flat, width) = self.fill_period(live, held, rows);
        const LINEAR_LIMIT: usize = 8;
        let mut patterns = Vec::<(RowKey<'_>, usize)>::new();
        let mut seen = HashMap::<RowKey<'_>, usize>::new();
        for row in flat.chunks_exact(width) {
            let key = RowKey(row);
            if seen.is_empty() {
                if let Some((_, count)) = patterns.iter_mut().find(|(runs, _)| *runs == key) {
                    *count += 1;
                    continue;
                }
                patterns.push((key, 1));
                if patterns.len() > LINEAR_LIMIT {
                    seen.reserve(patterns.len());
                    for (at, &(runs, _)) in patterns.iter().enumerate() {
                        seen.insert(runs, at);
                    }
                }
            } else if let Some(&at) = seen.get(&key) {
                patterns[at].1 += 1;
            } else {
                seen.insert(key, patterns.len());
                patterns.push((key, 1));
            }
        }
        patterns.into_iter().map(|(key, count)| (key.0.to_vec(), count)).collect()
    }

    /// The seconds a prompt pass of `rows` rows waits on its misses' staging
    /// holding `held`: each layer's cold experts staged via `Pass::Group`
    /// ([`ExpertLines::group_stage`], matching runtime `Stages`), averaged over
    /// the generic model's period; none where `held` makes the bank whole.
    pub(crate) fn pass_reads(
        &self,
        read: ReadLine,
        tier_dma: Option<ReadLine>,
        held: &HeldSlots,
        rows: f64,
    ) -> f64 {
        if self.whole(held) {
            return 0.;
        }
        let patterns = self.period(None, held, rows);
        let total_steps: usize = patterns.iter().map(|(_, count)| *count).sum();
        let weighted: f64 = patterns
            .iter()
            .map(|(runs, count)| {
                let mut layer = 0;
                let mut step_seconds = 0.;
                for run in runs {
                    let lines = &self.lines[layer];
                    step_seconds += run.layers as f64
                        * lines.group_stage_with_dma(&read, tier_dma, run.load.tier, run.load.file);
                    layer += run.layers;
                }
                *count as f64 * step_seconds
            })
            .sum();
        weighted / total_steps as f64
    }

    /// The free path records needed for moves of `bytes` stored bytes along
    /// `read`, the bank holding `held` across `num_layers` routed layers,
    /// decode compute time `compute` (at one row), and decode/verify passes of
    /// up to `decode_rows` rows. Single owner shared by
    /// [`crate::BankPrices::paths`] and assessment's path pricer.
    ///
    /// `ahead` staging records are sized for a single layer's demand queue at
    /// `decode_rows` rows (floored by the volume's storage saturation knee) so
    /// multi-row verify bursts do not starve read-ahead staging, while
    /// `reserve` covers both `ahead` and the single-row decode step's victim
    /// release wait without wasting bank slots.
    #[allow(clippy::too_many_arguments)]
    pub fn path_records(
        &self,
        read: ReadLine,
        compute: FormSeconds,
        bytes: u64,
        held: &HeldSlots,
        num_layers: u64,
        decode_rows: u64,
        saturation_bytes: u64,
    ) -> Option<crate::PathRecords> {
        assert!(decode_rows > 0, "invariant violated: path_records decode_rows must be positive");
        let single = self.prepare(None, held, 1.0);
        let single_reads = single.step_seconds(read, FormSeconds { resident: 0., streamed: 0. }).total_seconds;
        // Overlapped decode step duration (`max(C, reads)`): a drive-bound step
        // (`single_reads >= compute.streamed`) is filled by its reads and
        // releases each victim as its move is issued (`release_load == 0`).
        // Using un-overlapped `ReadAhead::NONE` (`C + reads`) falsely made
        // `step - single_reads == C` even when 100% drive-bound!
        let overlapped_step = compute.streamed.max(single_reads);
        let burst_reads = if decode_rows == 1 {
            single_reads
        } else {
            self.prepare(None, held, decode_rows as f64)
                .step_seconds(read, FormSeconds { resident: 0., streamed: 0. })
                .total_seconds
        };
        let queue = if num_layers == 0 {
            0.0
        } else {
            burst_reads / num_layers as f64
        };
        let mut records = crate::PathRecords::of(read, bytes, queue, crate::PathRecords::release_load(overlapped_step, single_reads))?;
        // Derive staging concurrency directly from the volume's measured
        // storage saturation window (`saturation_bytes`, e.g.
        // `FULL_DEPTH * FULL_READ`) divided by `bytes`, bounded by the step's
        // expected miss count so small/high-residency models never
        // over-allocate staging past a single step's reads, while plain decode
        // and multi-row verify alike keep the SSD saturated during compute /
        // draft overlap windows without hitting `Short::Staging`.
        if burst_reads > 0.0 && bytes > 0 && saturation_bytes > 0 {
            let transfer = read.transfer_seconds(bytes as f64);
            if transfer > 0.0 {
                let burst_misses = (burst_reads / transfer).ceil() as u64;
                let knee_records = saturation_bytes.div_ceil(bytes).min(burst_misses);
                records.ahead = records.ahead.max(knee_records);
                records.reserve = records.reserve.max(records.ahead);
            }
        }
        Some(records)
    }
}

enum PeriodKind {
    Whole,
    NoFile { mean_service: f64, mean_link: f64 },
    WithFile(Vec<(Vec<LayerRun>, usize)>),
}

/// The deduplicated step patterns of a [`StreamedLayers`] over one period at a
/// fixed holding and row count ([`StreamedLayers::prepare`]), reusable across
/// compute times (such as context depths).
pub struct StreamedPeriod<'a> {
    layers: &'a StreamedLayers,
    kind: PeriodKind,
}

impl StreamedPeriod<'_> {
    /// `T` of a decode step on `compute` (`C` of each form), its file reads
    /// along `read`: identical to [`StreamedLayers::step_seconds`] at the
    /// holding and row count this period was prepared for.
    pub fn step_seconds(&self, read: ReadLine, compute: FormSeconds) -> StreamedStep {
        match &self.kind {
            PeriodKind::Whole => {
                StreamedStep { compute_seconds: compute.resident, exposed_seconds: 0., total_seconds: compute.resident }
            }
            PeriodKind::NoFile { mean_service, mean_link } => {
                let compute_seconds = compute.streamed;
                let total_seconds = (compute_seconds + *mean_service).max(*mean_link);
                StreamedStep {
                    compute_seconds,
                    exposed_seconds: total_seconds - compute_seconds,
                    total_seconds,
                }
            }
            PeriodKind::WithFile(patterns) => {
                let compute_seconds = compute.streamed;
                let step = step_inputs(compute_seconds, read, ReadAhead::NONE, &self.layers.lines)
                    .run_unique_no_ahead(patterns.iter().map(|(runs, count)| (runs.as_slice(), *count)));
                StreamedStep { compute_seconds, exposed_seconds: step.total - compute_seconds, total_seconds: step.total }
            }
        }
    }
}

/// What the step model prices a streamed step on: `compute` with no readout
/// apart, its reads along `read` and read ahead as `ahead`, its layers'
/// `lines`.
pub fn step_inputs(compute: f64, read: ReadLine, ahead: ReadAhead, lines: &[ExpertLines]) -> StepInputs<'_> {
    StepInputs { compute, head: 0., overlap: 1., read, sustained: read.seconds_per_byte(), ahead, lines }
}

/// A load's decode step as its experts' decisions price it at any holding:
/// its layers', on what its counted decode read ([`LiveDecode`]) where it
/// read and the generic model elsewhere, at that decode's rows, on `C`, the
/// step of those rows at its context in each form, its file read along the
/// model store's read line: the one step assessment prices
/// ([`StreamedLayers::step_seconds`]).
pub struct DecodePrice {
    layers: StreamedLayers,
    /// The decode the load counted; none before it counted a step, when the
    /// generic model alone prices it ([`Self::prior`]).
    live: Option<LiveDecode>,
    rows: f64,
    depth: u32,
    read: ReadLine,
    compute: FormSeconds,
}

impl DecodePrice {
    /// `live`'s decode on `layers`, its step's compute `compute` (`C` of
    /// each form at `live`'s rows and context).
    pub fn new(layers: StreamedLayers, live: LiveDecode, read: ReadLine, compute: FormSeconds) -> Self {
        assert_eq!(layers.layers(), live.layers.len(), "a decode's reads are of its streamed layers");
        assert!(live.rows.is_finite() && live.rows > 0., "a decode's mean rows must be finite and positive, got {}", live.rows);
        Self { layers, rows: live.rows, depth: live.depth, live: Some(live), read, compute }
    }

    /// The decode before the load counted a step: the generic model's misses
    /// alone ([`MissModel`]), at `rows` rows at the start of its context on
    /// `compute` of them, the price assessment gives the same layers from
    /// headers and the machine's figures, which the load's own reads
    /// replace at each layer it reads once it counts them ([`Self::new`]).
    pub fn prior(layers: StreamedLayers, rows: f64, read: ReadLine, compute: FormSeconds) -> Self {
        assert!(rows.is_finite() && rows > 0., "a decode's prior rows must be finite and positive, got {rows}");
        Self { layers, live: None, rows, depth: 0, read, compute }
    }

    /// The context tokens a row of the counted decode reads.
    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Whether the bank holds every streamed layer's experts at `held`.
    pub fn whole(&self, held: &HeldSlots) -> bool {
        self.layers.whole(held)
    }

    /// The step holding `held`.
    pub fn step(&self, held: &HeldSlots) -> StreamedStep {
        self.layers.step_seconds(self.live.as_ref(), self.read, held, self.rows, self.compute)
    }

    /// The fewest slots at which the decode's own reads stop falling; none
    /// before it found a read in its stack.
    pub fn saturation(&self) -> Option<u64> {
        self.live.as_ref().and_then(LiveDecode::saturation)
    }
}

/// What `model` gives a bank of a share `share` of its layer's experts at
/// `rows` rows, a bank past them holding them all.
fn generic_shares(model: &MissModel, share: f64, rows: f64) -> Shares {
    let share = share.min(1.);
    Shares { misses: model.misses_for(share, rows), requests: model.requests(share) }
}

/// Fill column `col` of row-major `flat` (`period × width`) with a layer's
/// loads over `period` steps of `rows` rows holding `(vram, host)` (disjoint
/// tiers: link misses depend on `vram`, file misses depend on `vram + host`):
/// its misses and requests as `shares` give them at a bank of some slots, as
/// whole counts over the period, the requests spread as evenly over it as
/// integers allow and the misses as evenly over the requests, the file's
/// among them as evenly again.
#[allow(clippy::too_many_arguments)]
fn fill_layer_period(
    shares: &dyn Fn(usize) -> Shares,
    routed: f64,
    choices: u64,
    (vram, host): (usize, usize),
    rows: f64,
    period: usize,
    layers: usize,
    flat: &mut [LayerRun],
    width: usize,
    col: usize,
) {
    let misses = |slots: usize| (shares(slots).misses * routed * period as f64).round() as usize;
    let total = misses(vram);
    let filed = misses(vram.saturating_add(host)).min(total);
    let missing = 1. - (1. - shares(vram).requests).powf(rows);
    let requests = ((missing * period as f64).round() as usize).clamp(total.min(1), total.min(period));
    let quiet = LayerLoad { routed, rows: choices as f64 * rows / routed, ..LayerLoad::default() };
    let quiet_run = LayerRun { load: quiet, layers };
    for step in 0..period {
        flat[step * width + col] = quiet_run;
    }
    for request in 0..requests {
        let (first, last) = (request * total / requests, (request + 1) * total / requests);
        let file = last * filed / total - first * filed / total;
        flat[(request * period / requests) * width + col] = LayerRun {
            load: LayerLoad { tier: (last - first - file) as u64, file: file as u64, ..quiet },
            layers,
        };
    }
}

/// A streamed decode step as the one cost function prices it
/// ([`StreamedLayers::step_seconds`]): `C`, what its
/// layers' misses add, and `T`, their sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamedStep {
    pub compute_seconds: f64,
    pub exposed_seconds: f64,
    pub total_seconds: f64,
}

/// What a load holds of each streamed layer's experts: `slots` in the bank,
/// and `host` in a disjoint host tier (none on unified memory): link misses
/// depend on `v_l` and file misses depend on `v_l + h_l`. When `layers` is
/// `Some`, each streamed layer `i` carries its own `(v_i, h_i)` pair in
/// decoder order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldSlots {
    pub slots: usize,
    pub host: usize,
    layers: Option<Vec<(usize, usize)>>,
}

impl HeldSlots {
    /// `slots` in the bank and nothing in a host tier, uniformly across layers.
    pub fn bank(slots: usize) -> Self {
        Self { slots, host: 0, layers: None }
    }

    /// `slots` in the bank and `host` disjoint slots in a host tier, uniformly
    /// across layers.
    pub fn tiered(slots: usize, host: usize) -> Self {
        Self { slots, host, layers: None }
    }

    /// Explicit per-layer `(vram, host)` disjoint holdings in decoder order.
    pub fn per_layer(layers: Vec<(usize, usize)>) -> Self {
        assert!(!layers.is_empty(), "invariant violated: per-layer HeldSlots must be non-empty");
        let (slots, host) = layers[0];
        Self { slots, host, layers: Some(layers) }
    }

    /// `(vram, host)` holding for streamed layer `index`.
    pub fn layer(&self, index: usize) -> (usize, usize) {
        self.layers.as_ref().map_or((self.slots, self.host), |layers| layers[index])
    }

    /// Whether holdings vary per layer.
    pub fn is_per_layer(&self) -> bool {
        self.layers.is_some()
    }
}
