//! What a streamed decode step reads and what prices it: each streamed
//! layer's step as the watcher counted it ([`LayerStep`]), its file misses
//! anticipated by hints, a held bank's slots ([`HeldSlots`]), the step the
//! one cost function prices ([`StreamedStep`], [`super::streamed`]) and a
//! stored table's step ([`TableCurve`]).

use perchcore_cost_model::{ExpertLines, LayerLoad, Lead, ReadAhead, ReadLine};
use serde::{Deserialize, Serialize};

/// What one streamed layer of one decode step routed and missed: the
/// experts its route chose and their choices, the misses its host tier
/// held (`hosted`), and those read from the file and landed into the tier
/// (`misses`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LayerStep {
    pub routed: u64,
    pub choices: u64,
    pub hosted: u64,
    pub misses: u64,
    /// Of `misses`, those a hint had staged or begun reading by their
    /// request.
    pub hinted: u64,
    /// The reads this step's hints made for the layer; of them those of an
    /// expert its route chose, which saved a read whether they landed before
    /// the route (a hit) or after (of `hinted`); and their leads, in layers
    /// from the route that hinted to this layer's, summed over the reads.
    pub hint_reads: u64,
    pub used: u64,
    pub lead: u64,
}

impl LayerStep {
    /// What the layer's reads asked of the file and its hints answered: its
    /// misses on demand and every read a hint saved, hit or not, which is
    /// what a bank without read-ahead would have missed.
    pub fn anticipated(&self) -> Anticipated {
        Anticipated { file: self.misses - self.hinted + self.used, hinted: self.used }
    }

    /// What the layer's misses added to its step along `lines`, its file
    /// misses read along `read` as their one request, none hinted
    /// ([`perchcore_cost_model::StepTime`]): its routed experts each of the step's mean rows
    /// an expert.
    pub fn exposed(&self, lines: &ExpertLines, read: &ReadLine) -> f64 {
        if self.routed == 0 {
            assert!(
                self.choices == 0 && self.hosted == 0 && self.misses == 0,
                "unrouted layer step cannot have choices or misses"
            );
            return 0.;
        }
        let all = [*lines];
        perchcore_cost_model::step_inputs(0., *read, ReadAhead::NONE, &all)
            .one(
                &[LayerLoad {
                    routed: self.routed as f64,
                    rows: self.choices as f64 / self.routed as f64,
                    tier: self.hosted,
                    file: self.misses,
                    recall: 0.,
                }],
                &mut [0.],
            )
            .0
    }
}

/// A streamed layer's file reads a bank without read-ahead would miss (`file`)
/// and those a hint read (`hinted`): its recall `R`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Anticipated {
    pub file: u64,
    pub hinted: u64,
}

impl Anticipated {
    pub fn plus(self, other: Self) -> Self {
        Self { file: self.file + other.file, hinted: self.hinted + other.hinted }
    }

    pub fn recall(self) -> f64 {
        match self.file {
            0 => 0.,
            file => self.hinted as f64 / file as f64,
        }
    }
}

/// A load's hint telemetry: the reads hints made, those of an expert the
/// layer's route chose (their precision `P`), and their leads in layers,
/// summed over the reads (`ℓ`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HintCounts {
    pub reads: u64,
    pub used: u64,
    pub lead: u64,
}

impl HintCounts {
    /// The reads of `step`'s layers ([`LayerStep`]).
    pub fn of(step: &[LayerStep]) -> Self {
        step.iter().fold(Self::default(), |sum, layer| sum.plus(Self { reads: layer.hint_reads, used: layer.used, lead: layer.lead }))
    }

    pub fn plus(self, other: Self) -> Self {
        Self { reads: self.reads + other.reads, used: self.used + other.used, lead: self.lead + other.lead }
    }


    /// `P` and `ℓ`: no hint read wastes nothing and leads nothing.
    pub fn ahead(self) -> ReadAhead {
        match self.reads {
            0 => ReadAhead::NONE,
            reads => ReadAhead { precision: (self.used as f64 / reads as f64).max(f64::MIN_POSITIVE), lead: Lead::Layers(self.lead as f64 / reads as f64) },
        }
    }
}

/// What a stored table's decode steps read (`stored_table::RowStack`): its
/// sampled rows by their depth in its LRU stack, in records of
/// `record_rows` rows (the last bucket deeper than every record), over
/// `steps` steps naming `rows` distinct rows in all, each read as stored
/// from `ranges`, one range of each of its tensors. A table of `r` records
/// misses exactly the rows `r` or more deep.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableCurve {
    pub steps: u64,
    pub rows: u64,
    pub sampled: Vec<u64>,
    pub record_rows: u64,
    pub ranges: Vec<TableRange>,
}

/// One stored tensor's range of every row of a stored table: row `r`'s
/// `bytes` from `first + r·bytes` of its file (`stored_table::RowRange`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableRange {
    pub first: u64,
    pub bytes: u64,
}

impl TableRange {
    /// The bytes a missed row's read of the range reads, over the table's
    /// rows: the whole pages the read engine reads it in
    /// (`seismic_io::ALIGNMENT`, `P`), each range a read of its own (a row's
    /// tensors lie whole tensors apart). Row `r` starts `s = (first + r·b)
    /// mod P` into its page; over the rows `s` takes each of the `n = P/g`
    /// values `c + j·g` (`g = gcd(b, P)`, `c = first mod g`) equally often,
    /// and with `b − 1 = q·P + m` the read spans `1 + q` pages, one more where
    /// `s ≥ P − m`.
    pub fn read_bytes(&self) -> f64 {
        let page = seismic_io::ALIGNMENT;
        let bytes = self.bytes.max(1);
        let g = gcd(bytes, page);
        let (n, c) = (page / g, self.first % g);
        let (q, m) = ((bytes - 1) / page, (bytes - 1) % page);
        // The starts below `P − m`, of the `n`: `ceil((P − m − c) / g)`.
        let short = (page - m).saturating_sub(c).div_ceil(g).min(n);
        page as f64 * ((1 + q) as f64 + (n - short) as f64 / n as f64)
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl TableCurve {
    /// The fewest records at which the table's misses stop falling: one past
    /// the deepest sampled row a record holds. A table of `r` records misses
    /// the sampled rows `r` or more deep ([`Self::step_seconds`]), and the
    /// last bucket, deeper than every record, misses at any size.
    pub fn saturation(&self) -> u64 {
        let held = &self.sampled[..self.sampled.len().saturating_sub(1)];
        held.iter().rposition(|&rows| rows > 0).map_or(0, |deepest| deepest as u64 + 1)
    }

    /// What a decode step's table read costs at `records` records, in
    /// seconds: its misses' one request along `line` (`ReadLine::seconds`),
    /// its latency taken when any of its rows misses and its transfer that of
    /// each read of each row expected to ([`TableRange::read_bytes`]), a
    /// row's miss share the sampled rows' at that depth, independent of the
    /// step's other rows (they are hashed rows of the table). None before a
    /// step counted a sampled row.
    pub fn step_seconds(&self, records: u64, line: &ReadLine) -> Option<f64> {
        let total = self.sampled.iter().sum::<u64>();
        if total == 0 || self.steps == 0 {
            return None;
        }
        let depth = (records as usize).min(self.sampled.len() - 1);
        let share = self.sampled[depth..].iter().sum::<u64>() as f64 / total as f64;
        let rows = self.rows as f64 / self.steps as f64;
        let misses = share * rows;
        let missing = 1. - (1. - share).powf(rows);
        let row = self.ranges.iter().map(TableRange::read_bytes).sum::<f64>();
        Some(missing * line.latency_seconds() + line.transfer_seconds(misses * row))
    }
}
