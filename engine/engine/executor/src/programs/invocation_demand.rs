//! Load-owned invocation forecasts, independent of weight ownership: the
//! launches each graph of the load makes for every term of the tuning
//! objective ([`crate::native::tuning::workload`]), each launch with its rows,
//! the sequences they belong to and the history they see. Numerical support
//! is supplied independently by each tuning case.

use crate::PlannedMethod;
use crate::native::tuning_workload::{Phase, Term};
use std::collections::BTreeMap;

/// One kind of launch of one objective term: the term's index, the launch's
/// rows, how many sequences those rows belong to, and the history each of
/// them sees. Eight rows of one sequence (a drafter's verification) and eight
/// sequences of one row (a decode step of eight requests) are one row count
/// and two different launches: each row of the second reads a history of its
/// own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Launch {
    pub term: usize,
    pub rows: u64,
    pub sequences: u64,
    pub history: u64,
    /// The rows its readout projects: every row of a decode step (a
    /// verification's drafts and anchor among them), a drafter's proposals,
    /// the target's one row of the chunk that ends a prompt, and none of
    /// another chunk.
    pub projected: u64,
}

/// Launches by kind: how many of each one term's measurement makes.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct InvocationCounts(BTreeMap<Launch, f64>);

impl InvocationCounts {
    /// `count` launches of `launch`.
    pub fn launch(&mut self, launch: Launch, count: f64) {
        assert!(launch.rows > 0 && count.is_finite() && count >= 0.);
        assert!((1..=launch.rows).contains(&launch.sequences));
        assert!(launch.projected <= launch.rows);
        *self.0.entry(launch).or_default() += count;
    }
    /// Every kind of launch and how many of it.
    pub fn launches(&self) -> impl Iterator<Item = (Launch, f64)> + '_ {
        self.0.iter().map(|(launch, count)| (*launch, *count))
    }
    pub fn add(&mut self, other: &Self) {
        for (launch, count) in &other.0 {
            *self.0.entry(*launch).or_default() += count;
        }
    }
    pub fn scaled(&self, repetitions: usize) -> Self {
        Self(
            self.0
                .iter()
                .map(|(launch, count)| (*launch, count * repetitions as f64))
                .collect(),
        )
    }
    /// The launches as a unit makes them: each at the rows of the
    /// representative that serves it, in at most that many sequences, and
    /// none that `representative` does not serve.
    pub fn represented(&self, mut representative: impl FnMut(&Launch) -> Option<u64>) -> Self {
        let mut result = Self::default();
        for (launch, count) in &self.0 {
            if let Some(rows) = representative(launch) {
                result.launch(
                    Launch {
                        rows,
                        sequences: launch.sequences.min(rows),
                        projected: launch.projected.min(rows),
                        ..*launch
                    },
                    *count,
                );
            }
        }
        result
    }
}

/// The launches each of the load's graphs makes for every objective term.
#[derive(Clone, Debug)]
pub(crate) struct GraphInvocationDemand {
    /// The objective's terms, by index.
    pub terms: Vec<Term>,
    pub target: InvocationCounts,
    /// The target's merged-expert prompt passes (`routed_experts`,
    /// `routed_experts_up`): prefill grouped up to `max_pass_rows` rows per
    /// pass (identical to `target` when `max_pass_rows == max_rows`).
    pub target_pass: InvocationCounts,
    /// A draft head's decoder steps: one per proposal it drafts.
    pub head: InvocationCounts,
    /// A draft head priming its history with every prompt row the target
    /// prefills.
    pub head_prefix: InvocationCounts,
    /// A separate draft model's launches: its prefill and its blocks.
    pub draft: InvocationCounts,
    /// Each image term: its index and the image's merged cells.
    pub images: Vec<(usize, u64)>,
}

impl GraphInvocationDemand {
    /// The launches of a vision entry each image term makes: one image's,
    /// whose calls of the entry take `rows` of its merged cells' rows each.
    pub fn image_launches(&self, rows: impl Fn(u64) -> Vec<u64>) -> InvocationCounts {
        let mut launches = InvocationCounts::default();
        for &(term, cells) in &self.images {
            for rows in rows(cells) {
                launches.launch(
                    Launch {
                        term,
                        rows,
                        sequences: 1,
                        history: 0,
                        projected: 0,
                    },
                    1.,
                );
            }
        }
        launches
    }

    /// The launches of every term of `terms` for a load that decodes by
    /// `method` and launches at most `max_rows` rows. A prompt is
    /// prefilled in launches of the largest row class, the remainder in
    /// one launch of its own; a decode step is one target row per sequence
    /// without drafting or at a width of none, and otherwise the drafter's
    /// launches for the term's width and the target's verification of the
    /// drafts and their anchor.
    pub fn new(
        method: PlannedMethod,
        terms: Vec<Term>,
        draft_definition: Option<&perchcore_family_contracts::DraftDefinition>,
        max_rows: u64,
        max_pass_rows: u64,
    ) -> Self {
        let mut demand = Self {
            terms: Vec::new(),
            target: InvocationCounts::default(),
            target_pass: InvocationCounts::default(),
            head: InvocationCounts::default(),
            head_prefix: InvocationCounts::default(),
            draft: InvocationCounts::default(),
            images: Vec::new(),
        };
        let chunk = crate::TUNING_ROWS
            .into_iter()
            .filter(|rows| *rows <= max_rows)
            .max()
            .unwrap_or(1);
        let pass_chunk = crate::TUNING_ROWS
            .into_iter()
            .filter(|rows| *rows <= max_pass_rows)
            .max()
            .unwrap_or(chunk);
        for (term, spec) in terms.iter().enumerate() {
            let metric = spec.metric;
            let at = |rows: u64, sequences: u64, history: u64, projected: u64| Launch {
                term,
                rows,
                sequences,
                history,
                projected,
            };
            match metric.phase {
                Phase::Prefill => {
                    // Each sequence's prompt is prefilled on its own.
                    let mut history = 0;
                    while history < metric.context {
                        let rows = chunk.min(metric.context - history);
                        // The target reads out the prompt's last row; a
                        // drafter conditions on the prompt and reads out
                        // nothing of it.
                        let ends = history + rows == metric.context;
                        let launch = at(rows, 1, history, u64::from(ends));
                        let count = metric.sequences as f64;
                        demand.target.launch(launch, count);
                        demand.head_prefix.launch(launch, count);
                        demand.draft.launch(Launch { projected: 0, ..launch }, count);
                        history += rows;
                    }
                    let mut pass_history = 0;
                    while pass_history < metric.context {
                        let rows = pass_chunk.min(metric.context - pass_history);
                        let ends = pass_history + rows == metric.context;
                        let launch = at(rows, 1, pass_history, u64::from(ends));
                        demand.target_pass.launch(launch, metric.sequences as f64);
                        pass_history += rows;
                    }
                }
                Phase::Vision => demand.images.push((term, metric.context)),
                Phase::Decode => {
                    let (sequences, history) = (metric.sequences, metric.context);
                    match (method, spec.width) {
                        (PlannedMethod::Plain, _) | (_, None | Some(0)) => {
                            let launch = at(sequences, sequences, history, sequences);
                            demand.target.launch(launch, 1.);
                            demand.target_pass.launch(launch, 1.);
                        }
                        (PlannedMethod::Mtp { .. }, Some(width)) => {
                            let verified = (width + 1) * sequences;
                            let launch = at(verified, sequences, history, verified);
                            demand.target.launch(launch, 1.);
                            demand.target_pass.launch(launch, 1.);
                            demand
                                .head
                                .launch(at(sequences, sequences, history, sequences), width as f64);
                        }
                        (PlannedMethod::DFlash { proposals, .. }, Some(width)) => {
                            let block = draft_definition
                                .expect("a planned block drafter has its admitted definition")
                                .block_rows(width);
                            let verified = width.min(u64::from(proposals));
                            let checked = (verified + 1) * sequences;
                            let launch = at(checked, sequences, history, checked);
                            demand.target.launch(launch, 1.);
                            demand.target_pass.launch(launch, 1.);
                            demand.draft.launch(
                                at(block * sequences, sequences, history, verified * sequences),
                                1.,
                            );
                        }
                    }
                }
            }
        }
        demand.terms = terms;
        demand
    }
}
