//! The executor's side of the cost function of where a missed expert is
//! computed ([`perchcore_cost_model::ExpertLines`]): a bank's lines from its
//! plan ([`BankLines::of_bank`], [`host_lines`]), the lines a load's
//! measured host lines and its kernels' costs price ([`expert_lines`]), the
//! CPU sites a load read from the records ([`StoredCpuSite`]), and what a
//! host tier's copy costs against the reads it saves ([`copy_hits`]).

use super::priced::Priced;
use crate::planning::ExpertBankPlan;
use perchcore_cost_model::{CpuLines, ExpertLines, ExpertPass, HostLines, LineError, Nanoseconds, PolicyLayout};
use perchcore_kernels::constants;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::Arc;

/// Where the route's policy words lie, as the kernels' sources declare them
/// (`streaming_words.seismic`): what the cost function writes the lines at
/// ([`ExpertLines::policy`]).
pub const POLICY_LAYOUT: PolicyLayout = PolicyLayout {
    words: constants::POLICY_WORDS as usize,
    cpu: constants::POLICY_CPU_NS as usize,
    cpu_row: constants::POLICY_CPU_ROW_NS as usize,
    handshake: constants::POLICY_HANDSHAKE_NS as usize,
    link: constants::POLICY_LINK_NS as usize,
    link_contended: constants::POLICY_LINK_CONTENDED_NS as usize,
    link_row: constants::POLICY_LINK_ROW_NS as usize,
    link_busy: constants::POLICY_LINK_BUSY_NS as usize,
    hit: constants::POLICY_HIT_NS as usize,
    hit_row: constants::POLICY_HIT_ROW_NS as usize,
    priced: constants::POLICY_PRICED as usize,
};

/// What a load read of its CPU sites from the records (`CpuCosts`): the
/// workers the job sized its pool to, and the lines of each streamed layer
/// that has them stored.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StoredCpuSite {
    pub workers: Option<usize>,
    pub lines: std::collections::BTreeMap<usize, CpuLines>,
}

/// What the bank holds of a streamed layer's lines on the host's side: its
/// CPU pool's lines, none without a CPU site (unified memory, where the GPU
/// reads host memory at full speed); and one expert's stored bytes, what a
/// file miss reads.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BankLines {
    pub cpu: Option<CpuLines>,
    pub record_bytes: u64,
}

impl BankLines {
    /// Each streamed layer's lines as the bank opens, by its group
    /// (`plan`'s): one expert's stored bytes. The CPU's lines are measured
    /// where their pool is built.
    pub fn of_bank(plan: &ExpertBankPlan) -> Result<Arc<[Self]>, HostLinesError> {
        let groups = plan
            .groups()
            .iter()
            .enumerate()
            .map(|(group, members)| {
                let record_bytes = members
                    .record
                    .iter()
                    .map(|(_, tensor)| tensor.stored_bytes())
                    .sum::<Result<u64, _>>()
                    .map_err(|reason| HostLinesError::Record { group, reason })?;
                Ok(Self { cpu: None, record_bytes })
            })
            .collect::<Result<Vec<_>, HostLinesError>>()?;
        Ok(plan.layers().iter().map(|layer| groups[layer.group]).collect())
    }
}

/// Why a bank group's host lines could not be had.
#[derive(Clone, Debug, PartialEq)]
pub enum HostLinesError {
    /// A routed tensor's stored or resident record bytes of group `group`.
    Record { group: usize, reason: String },
    /// Group `group`'s record read from host memory past a policy word.
    Line { group: usize, cause: LineError },
}

impl fmt::Display for HostLinesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Record { group, reason } => write!(formatter, "bank group {group}'s record: {reason}"),
            Self::Line { group, cause } => write!(formatter, "bank group {group}'s record read from host memory: {cause}"),
        }
    }
}

impl std::error::Error for HostLinesError {}

/// Each streamed layer's host lines: the bank's (`bank`, in decoder order)
/// beside, where `plan`'s bank has a host tier, one tier record's read from
/// host memory at `byte_seconds` (`MemoryCosts`), which only a bank with a
/// tier has.
pub fn host_lines(plan: &ExpertBankPlan, bank: &[BankLines], byte_seconds: Option<f64>) -> Result<Arc<[HostLines]>, HostLinesError> {
    assert_eq!(
        byte_seconds.is_some(),
        plan.tiered(),
        "a host memory line prices exactly a bank with a host tier"
    );
    let memory = plan
        .groups()
        .iter()
        .enumerate()
        .map(|(group, members)| {
            byte_seconds
                .map(|byte_seconds| {
                    let bytes = members
                        .record
                        .iter()
                        .map(|(_, tensor)| tensor.record_bytes())
                        .sum::<Result<u64, _>>()
                        .map_err(|reason| HostLinesError::Record { group, reason })?;
                    Nanoseconds::of(bytes as f64 * byte_seconds).map_err(|cause| HostLinesError::Line { group, cause })
                })
                .transpose()
        })
        .collect::<Result<Vec<_>, HostLinesError>>()?;
    Ok(plan
        .layers()
        .iter()
        .zip(bank)
        .map(|(layer, bank)| HostLines { cpu: bank.cpu, memory: memory[layer.group], joint_memory: None, landing: None, record_bytes: bank.record_bytes })
        .collect())
}

/// Each streamed layer's lines: the host's the load measured (`host`, in
/// decoder order) and the GPU's its kernels' costs price (`pass`). A host
/// tier's link line is host storage's routes of the costs, which nothing
/// else stands in for: pending until the job reads them (a standing
/// request, `CostWalk::Whole`), and unavailable where a GPU line is past a
/// policy word.
pub fn expert_lines(host: &[HostLines], pass: &ExpertPass) -> Priced<Arc<[ExpertLines]>> {
    let lines = host
        .iter()
        .enumerate()
        .map(|(layer, &host)| pass.lines(layer).map(|gpu| gpu.map(|gpu| ExpertLines { host, gpu })))
        .collect::<Option<Result<Arc<[ExpertLines]>, LineError>>>();
    match lines {
        None => match pass.host_unobtainable() {
            Some(unread) => Priced::Unavailable(format!("the executor's costs cannot read host storage, the link line's: {unread}")),
            None => Priced::Pending(super::PendingPrices::standing(super::PointRequest::Costs(super::CostWalk::Whole))),
        },
        Some(Ok(lines)) => Priced::Measured(lines),
        Some(Err(error)) => Priced::Unavailable(format!("a GPU line: {error}")),
    }
}

/// The shares of the decode's time a promotion's copy runs beside, each the
/// busy seconds of a resource the copy shares over the decode passes'
/// seconds (`watcher::passes::Passes::beside`): the CPU site's (`cpu`),
/// which reads host memory as the copy does, and the link's reads in place
/// (`link`), which cross the link as the copy does.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Beside {
    pub cpu: f64,
    pub link: f64,
}

/// The reads a promotion of a layer of `lines` must save to earn its copy:
/// what its copy costs ([`copy_nanoseconds`]) over what a read of it then
/// saves, a miss's one expert at the site it ends soonest on, less a hit.
/// None where a hit saves nothing (the lines the load fits can price a miss
/// at or below a hit): no read earns the copy.
pub fn copy_hits(lines: &ExpertLines, copy: &super::TierCopyCosts, beside: Beside) -> Option<f64> {
    let cpu = lines.host.cpu.map_or(f64::INFINITY, |cpu| cpu.expert.nanoseconds(1.));
    let saved = cpu.min(lines.gpu.link.nanoseconds(1.)) - lines.gpu.resident.nanoseconds(1.);
    (saved > 0.).then(|| copy_nanoseconds(lines, copy, beside) / saved)
}

/// What one record's copy of a layer of `lines` on the transfer queue costs
/// the steps beside it, on every resource it shares: its bytes at the
/// transfer queue's rate (`copy.transfer`, its latency hidden by the
/// batches kept in flight); the device's time it takes from the work beside
/// it meanwhile (`copy`'s stall share); the link's time it takes from the
/// reads in place, its own transfer for the share of the time they cross
/// the link (`beside.link`), as a read in place runs no faster than the link
/// the copy holds too; and, where a CPU site serves, the host memory's time
/// its read takes from the site (one record's read at the memory's rate,
/// [`HostLines::memory`]) for the share of the time the site reads
/// (`beside.cpu`), as a memory-bound site runs no faster than the memory
/// the copy reads too.
pub fn copy_nanoseconds(lines: &ExpertLines, copy: &super::TierCopyCosts, beside: Beside) -> f64 {
    let link = copy.transfer.transfer_seconds(lines.host.record_bytes as f64) * 1e9;
    for share in [beside.cpu, beside.link] {
        assert!((0. ..=1.).contains(&share), "a share of the time: {share}");
    }
    let memory = match (lines.host.cpu, lines.host.memory) {
        (Some(_), Some(memory)) => memory.get() * beside.cpu,
        (None, _) => 0.,
        (Some(_), None) => unreachable!("a CPU site reads a host tier, whose record read a memory line prices"),
    };
    link + copy.stall(link) + link * beside.link + memory
}

/// How a discrete-tier layer moves missed host-RAM experts during decode,
/// governing both runtime router pricing (`experts::watcher::residency`) and
/// pre-load streamed assessment (`assessment::streamed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeDmaMode {
    /// Neither this layer nor any other layer in the bank runs decode DMA
    /// (for example on Windows WDDM or `direct_tier` zero-copy layers).
    /// In-place zero-copy reads and CPU-site are priced honestly against
    /// actual in-place link costs (`routed_zerocopy`).
    Disabled,
    /// The bank runs decode DMA on target layers, while this layer (such as a
    /// draft layer) reads in place. Shared `HostRam` bus contention is still
    /// governed by hardware PCIe DMA, so DMA-priced suppression applies here.
    BankOnly,
    /// This layer runs decode DMA (`DecodeFront -> DMA -> DecodeBack`).
    Layer,
}

/// Scale an uncontended in-place link cost `link_ns` by the measured PCIe
/// contention slowdown ratio `contended_dma_ns / dma_ns`, preserving at least
/// the additive DMA contention delta `contended_dma_ns - dma_ns`.
fn contended_in_place_ns(link_ns: f64, dma_ns: f64, contended_dma_ns: f64) -> f64 {
    let delta_ns = (contended_dma_ns - dma_ns).max(0.0);
    let additive = link_ns + delta_ns;
    let proportional = if dma_ns.is_finite() && dma_ns > 0.0 {
        link_ns * (contended_dma_ns / dma_ns).max(1.0)
    } else {
        additive
    };
    proportional.max(additive).max(link_ns)
}

/// Layer `lines` as both runtime assignment and pre-load streamed assessment
/// price them beside measured `TierCopyCosts`:
/// - Populates `host.joint_memory` from `copy.concurrent_host_byte_seconds`.
/// - Raises in-place `gpu.link.weights` to measured `routed_zerocopy_byte_seconds`.
/// - For `DecodeDmaMode::Layer`, prices `gpu.link.weights` at CE DMA + resident
///   when faster than zero-copy.
/// - Populates `gpu.contended_link` and `gpu.baseline_contended_dma` from
///   `copy.concurrent_dma_byte_seconds` (exact DMA + resident when DMA-priced,
///   proportionally scaled by `contended_dma_ns / dma_ns` for in-place links).
/// - For `DecodeDmaMode::BankOnly`, clears `host.cpu` when DMA-priced contention
///   suppresses CPU-site.
pub fn decode_dma_lines(
    mut lines: ExpertLines,
    copy: Option<&super::TierCopyCosts>,
    mode: DecodeDmaMode,
) -> ExpertLines {
    let Some(copy) = copy else {
        return lines;
    };
    if let (Some(mem), Some(joint_bs)) = (lines.host.memory, copy.concurrent_host_byte_seconds) {
        let joint_seconds = lines.host.record_bytes as f64 * joint_bs;
        if joint_seconds.is_finite() && joint_seconds > 0.0 {
            let joint_ns = Nanoseconds::saturating(joint_seconds);
            lines.host.joint_memory = Some(joint_ns.max(mem));
        }
    }
    let dma_ns = copy.transfer.transfer_seconds(lines.host.record_bytes as f64) * 1e9;
    let contended_dma_ns = copy
        .concurrent_dma_byte_seconds
        .map(|bs| lines.host.record_bytes as f64 * bs * 1e9)
        .filter(|ns| ns.is_finite() && *ns > 0.0)
        .map(|ns| ns.max(dma_ns));
    let mut dma_priced = lines;
    let zc_ns = copy
        .routed_zerocopy_byte_seconds
        .filter(|bs| bs.is_finite() && *bs > 0.0)
        .map_or(lines.gpu.link.weights.get(), |bs| {
            (lines.host.record_bytes as f64 * bs * 1e9).max(lines.gpu.link.weights.get())
        });
    if zc_ns > lines.gpu.link.weights.get() {
        if let Ok(ns) = Nanoseconds::try_from(zc_ns.round() as u32) {
            lines.gpu.link.weights = ns;
            dma_priced.gpu.link.weights = ns;
        }
    }
    let landed_ns = dma_ns + lines.gpu.resident.weights.get();
    let uses_dma_link = landed_ns.is_finite() && landed_ns > 0.0 && landed_ns < zc_ns;
    if uses_dma_link {
        if let Ok(ns) = Nanoseconds::try_from(landed_ns.round() as u32) {
            dma_priced.gpu.link.weights = ns;
        }
    }
    if (uses_dma_link || copy.concurrent_host_byte_seconds.is_some() || contended_dma_ns.is_some())
        && dma_ns.is_finite()
        && dma_ns > 0.0
    {
        if let Ok(dma) = Nanoseconds::try_from(dma_ns.round() as u32) {
            dma_priced.gpu.baseline_dma = Some(match dma_priced.gpu.baseline_dma {
                Some(prev) => prev.min(dma),
                None => dma,
            });
        }
    }
    if let Some(contended_dma_ns) = contended_dma_ns {
        let contended_ns = if uses_dma_link {
            contended_dma_ns + dma_priced.gpu.resident.weights.get()
        } else {
            contended_in_place_ns(dma_priced.gpu.link.weights.get(), dma_ns, contended_dma_ns)
        };
        let contended_ns = contended_ns.max(dma_priced.gpu.link.weights.get());
        dma_priced.gpu.contended_link = Some(Nanoseconds::saturating(contended_ns * 1e-9));
        // Pin pure contended DMA directly from the hardware probe so
        // `effective_cpu_for`'s aggregate-throughput gate stays immune to
        // runtime `passed()` OLS noise on `resident.weights` / `link.weights`.
        dma_priced.gpu.baseline_contended_dma = Some(Nanoseconds::saturating(contended_dma_ns * 1e-9));

        let in_place_contended = contended_in_place_ns(lines.gpu.link.weights.get(), dma_ns, contended_dma_ns);
        lines.gpu.contended_link = Some(Nanoseconds::saturating(in_place_contended * 1e-9));
        let base_res_ns = lines.gpu.baseline_resident_ns();
        let base_dma_ns = lines.gpu.dma_ns();
        let base_contended_link_ns = contended_in_place_ns(base_dma_ns + base_res_ns, dma_ns, contended_dma_ns);
        let base_contended_dma_ns = (base_contended_link_ns - base_res_ns).max(base_dma_ns);
        lines.gpu.baseline_contended_dma = Some(Nanoseconds::saturating(base_contended_dma_ns * 1e-9));
    }
    match mode {
        DecodeDmaMode::Layer => dma_priced,
        DecodeDmaMode::BankOnly => {
            if dma_priced.effective_cpu().is_none() {
                lines.host.cpu = None;
            }
            lines
        }
        DecodeDmaMode::Disabled => lines,
    }
}
