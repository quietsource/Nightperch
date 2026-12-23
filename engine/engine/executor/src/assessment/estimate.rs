//! Analytical decode-speed estimation (spec §2.14): what a model's decode
//! achieves on this machine, from its census and what the engine's kernels
//! measurably achieve on its executor ([`ExecutorCosts`]'s figures), priced
//! by the cost model (`perchcore_cost_model::step_seconds`, over
//! Seismic's per-call formula, `seismic::measure::pricing`).
//!
//! A step decodes one token per conversation: plain decode; speculation is
//! not priced. At N sequences it runs N rows and costs its calls, scaled by
//! the measured composition ratio, plus the step cost of the model's
//! resolved lookahead policy. A call costs the slower of its bytes and its
//! arithmetic, plus its attention's fixed cost and its launches:
//!
//! - bytes: weights (a routed call's union of the rows' chosen experts,
//!   E · (1 − (1 − k/E)^N) slabs, as every row chooses its own), each
//!   format's at its own weight rate, the slowest of its storage's
//!   placement paths (the engine's projection over that format streaming
//!   from there, which prices the kernel and the path at once); other
//!   depth-independent bytes (N rows, N sequences' state, uploaded rows) at
//!   the activation dtype's (bf16) rate; history (N sequences' reads at
//!   depth d, in device storage) at its layout's attention rate, measured
//!   along device storage's first route and scaled down where another of
//!   the placement's routes is slower (an indexer's block keys, which no
//!   attention entry reads, at the activation dtype's rate);
//! - arithmetic: N rows' matmul FLOPs over their weight format's
//!   throughput, and attention's over the bf16 matrix throughput (its score
//!   and value products are bf16 matrix products);
//! - an attention call's layout's fixed cost per call;
//! - launches: the backend's declared launches at N rows times the launch
//!   cost.
//!
//! A step also pays each submission boundary its calls end beyond its own
//! (a streamed layer's parks and publications where the backend's parks
//! are boundaries, `DecodeDemand::boundaries`) at the executor's round trip
//! beyond device time (`ExecutorCosts::step_round_trip_seconds`): one
//! submit and wait. What a streamed layer's waits add beside it has no
//! figure yet: a spinning wait's device time (a landing launch's or sited
//! combine's kernel past its launch), the parks' keeper's latency in
//! answering a park, and the submitting thread's work beginning each
//! submission.
//!
//! Where it can be off, and in which direction: about ±15% typically, the
//! spread of the composition ratio across models once format, layout,
//! launch and composition are measured (spec §2.14, Expected error). The
//! remaining sources: a matrix's shape at one row (the launch-plus-bytes
//! rule's median 7–18%, worst for weights under 2 MB), MoE expert
//! projections at few rows, recurrent and state-space kernels (priced by
//! their bytes only, their arithmetic is not derived), attention's
//! arithmetic at many rows (priced at the bf16 matrix throughput, not
//! measured on the attention entry), contention between devices, compute
//! overlapping transfers, and sustained throttling. A figure the
//! executor's costs have not read yet is priced from those they have, by
//! the costs' own accessors (`ExecutorCosts::route_rate`,
//! `ExecutorCosts::matrix_flops`, `ExecutorCosts::rates`), until a
//! job reads it.

use super::demand::format_of;
use super::executor_costs::ExecutorCosts;
use super::AssessmentError;
use perchcore_cost_model::{Census, DraftCensus, ExpertPass, RoutedKind, SpeculativePrice};
use seismic::measure::pricing::{Bytes, Flops, Pricing};

/// The decode speed at one depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerformanceEstimate {
    /// The depth: tokens of history each conversation's step reads.
    pub context_tokens: u32,
    /// Tokens per second per conversation.
    pub tokens_per_second: f64,
}

/// The depths to estimate: requested depths above the context limit are
/// dropped, duplicates removed, the limit itself always included; ascending.
pub fn performance_depths(context_limit: u32, requested: &[u32]) -> Vec<u32> {
    let mut depths = requested
        .iter()
        .copied()
        .filter(|depth| *depth > 0 && *depth < context_limit)
        .collect::<Vec<_>>();
    depths.push(context_limit);
    depths.sort_unstable();
    depths.dedup();
    depths
}

/// The passes of `bank`'s streamed layers on the executor `costs` price
/// ([`ExpertPass`]): each streamed layer's routed kind
/// (`ExpertBankPlan::routed_kinds`) and expert, one record of its bank
/// group's tensors as resident, its bytes and its FLOPs a choice.
pub fn expert_pass(bank: &crate::planning::ExpertBankPlan, costs: &ExecutorCosts) -> Result<ExpertPass, AssessmentError> {
    let layers = bank
        .layers()
        .iter()
        .zip(bank.routed_kinds())
        .map(|(layer, kind)| {
            let records = &bank.groups()[layer.group].record;
            let bytes = records
                .iter()
                .map(|(_, record)| {
                    let bytes = record.record_bytes().map_err(AssessmentError::Plan)?;
                    Ok(Bytes { format: format_of(record.resident), bytes })
                })
                .collect::<Result<Vec<_>, AssessmentError>>()?;
            let flops = records
                .iter()
                .map(|(_, record)| Flops { format: format_of(record.resident), flops: 2 * record.matrix[0] * record.matrix[1] })
                .collect();
            Ok((kind, bytes, flops))
        })
        .collect::<Result<Vec<(RoutedKind, Vec<Bytes>, Vec<Flops>)>, AssessmentError>>()?;
    let formats = layers.iter().flat_map(|(_, bytes, _)| bytes.iter().map(|bytes| bytes.format)).collect::<Vec<_>>();
    Ok(ExpertPass::new(costs.rates(&formats, &[]), layers, costs.host_reads()))
}

/// One estimate per depth: tokens per second per conversation, of
/// `census`'s plain decode at `sequences` sequences.
pub fn estimate_decode(census: &Census, pricing: &Pricing<'_>, sequences: u64, depths: &[u32]) -> Result<Vec<PerformanceEstimate>, AssessmentError> {
    estimate_decode_speculative(census, None, pricing, sequences, depths)
}

/// One estimate per depth: tokens per second per conversation, of
/// `census`'s decode at `sequences` sequences, priced through
/// [`SpeculativePrice::resident`] when `draft` is present.
pub fn estimate_decode_speculative(
    census: &Census,
    draft: Option<&DraftCensus>,
    pricing: &Pricing<'_>,
    sequences: u64,
    depths: &[u32],
) -> Result<Vec<PerformanceEstimate>, AssessmentError> {
    depths
        .iter()
        .map(|&depth| {
            let tokens_per_second = match draft {
                Some(draft) => SpeculativePrice::resident(census, draft, pricing, sequences, depth)?.tokens_per_second,
                None => 1.0 / perchcore_cost_model::step_seconds(census, pricing, sequences, depth)?.total(),
            };
            Ok(PerformanceEstimate {
                context_tokens: depth,
                tokens_per_second,
            })
        })
        .collect()
}
