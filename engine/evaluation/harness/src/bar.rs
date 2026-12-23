//! `bar`: the ceiling of a streamed run's steps on the machine it ran on: the
//! best any implementation could reach, from the machine's measured rates, the
//! model and the run's own routing, never from our design's numbers.
//!
//! **Decode** ([`Ceiling`]). Each input's status is stated, because a term
//! that is only our design's would hide its flaw:
//!
//! - **Misses:** Bélády's over the run's routing at the most records the
//!   cap can hold ([`records_at_cap`]): the cap less the weights every step
//!   touches, in records of their stored bytes, with no staging or layout.
//!   No online limit on eviction is proven, so none is taken.
//! - **Reads:** every miss read ahead of its layer, so reads only ever bound
//!   the step by their bytes: at the device's sustained rate on unified
//!   memory, over the link's ceiling beside a host tier. No online limit on
//!   prediction is proven either. A route is known with certainty only once
//!   its gate has run, but a read needs only a prediction.
//! - **Compute:** `C`, the resident step. It is our kernels' number, not a
//!   hardware rate: a ceiling on `C` itself is not derived. `η`, measured
//!   under reads on unified memory, can only slow it.
//! - **Convert:** none: a ceiling takes the record's kernels reading its
//!   stored form, or a convert that overlaps compute.
//!
//! The online frontier and `reachable` are diagnostics, priced by the step
//! model ([`perchcore_executor::assessment::step`]) at the bank's own
//! ranking's misses: they split a gap between ranking, prediction and
//! implementation, and neither is a bar. They read at the device's own line
//! ([`crate::machine::StorageMachine`]), nothing of our read path, one
//! request a layer.
//!
//! **Prefill, every backend** ([`PrefillBar`]). A streamed prompt's prompt
//! groups, each cold expert moved once, against the slowest of the three
//! resources they share, each priced from the run's own measurements:
//!
//! - **storage:** the groups' cold stored bytes at what the storage device
//!   holds over a read that long ([`ReadRate`]);
//! - **device:** the resident prefill at the same context and concurrency,
//!   plus the cold records' convert at the convert's ceiling (`ConvertCosts`:
//!   the device's own memory to its own memory), both on the one device;
//! - **link** (a discrete GPU's host tier): every byte that crosses it, the
//!   tier's records pulled and the file's records converted from the host,
//!   at the link's ceiling (the placement matrix's copy peak from pinned
//!   host memory into device memory).
//!
//! It assumes the three overlap whole, across layers and groups. No term is
//! priced from the run's own convert or copy, whose flaws a bar would then
//! hide: the harness reports those beside it.

use perchcore_cost_model::{CpuLines, ExpertLines, LayerLoad, LayerRun, LineError, Nanoseconds, RowCost, RowLine, StepInputs, StepTime};

/// One streamed layer of one decode step as the bar prices it: the experts
/// its route chose and their choices, the replay's misses, and the share of
/// them predicted (hinted ahead of their read on unified memory).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OracleLayer {
    pub routed: u64,
    pub choices: u64,
    pub misses: u64,
    pub predictable: f64,
}

/// `lines` with the CPU at machine peak: an expert's read `t_ram`
/// (`HostLines::memory`) bounded by `arithmetic`, its FLOPs at `Φ`; a row
/// more, its arithmetic; the load's handshake; and its record read in place
/// over the link in `link`, the link's ceiling. Lines without a host tier
/// are unchanged.
pub fn peak_lines(lines: &ExpertLines, arithmetic: f64, handshake: Nanoseconds, link: Nanoseconds) -> Result<ExpertLines, LineError> {
    let Some(memory) = lines.host.memory else {
        return Ok(*lines);
    };
    let row = Nanoseconds::of(arithmetic)?;
    let expert = RowLine { one: Nanoseconds::of((memory.get() * 1e-9).max(arithmetic))?, row: RowCost::Measured(row) };
    let mut peak = *lines;
    peak.host.cpu = Some(CpuLines { expert, handshake });
    peak.gpu.link.weights = link;
    Ok(peak)
}

/// The run of `steps` under `inputs` ([`StepInputs::run`]), each layer's
/// misses where its lines say: from the host tier beside a tier; from the
/// file without one, hinted as predicted.
pub fn step(inputs: &StepInputs<'_>, steps: &[Vec<OracleLayer>]) -> StepTime {
    let runs = steps
        .iter()
        .map(|step| {
            step.iter()
                .enumerate()
                .map(|(layer, oracle)| {
                    let (routed, rows) = (oracle.routed as f64, oracle.choices as f64 / oracle.routed as f64);
                    let load = match inputs.lines[layer].host.memory {
                        Some(_) => LayerLoad { routed, rows, tier: oracle.misses, ..LayerLoad::default() },
                        None => LayerLoad { routed, rows, file: oracle.misses, recall: oracle.predictable, ..LayerLoad::default() },
                    };
                    LayerRun { load, layers: 1 }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    inputs.run(runs.iter().map(|runs| (runs.as_slice(), 1)))
}

/// The most records a cap can hold: `records` of each group, each of
/// `record_bytes` stored, scaled alike to fill the `free` bytes left beside
/// the weights every step touches. Never fewer than the bank holds.
pub fn records_at_cap(records: &[usize], record_bytes: &[u64], free: u64) -> Vec<usize> {
    let held = records.iter().zip(record_bytes).map(|(&records, &bytes)| records as u64 * bytes).sum::<u64>();
    let scale = (free as f64 / held as f64).max(1.);
    records.iter().map(|&records| (records as f64 * scale) as usize).collect()
}

/// The decode ceiling's two terms, a step's seconds (module doc).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ceiling {
    /// `C`, slowed by `η` for as long as the reads run.
    pub compute: f64,
    /// The step's missed bytes through what they cross.
    pub moved: f64,
}

impl Ceiling {
    /// A run at the resident step `compute`, each step's misses of each
    /// layer in `misses` (`record_bytes` the layers', a step their count),
    /// a byte taking `byte` seconds, compute retained at `overlap` while
    /// they move.
    pub fn of(compute: f64, overlap: f64, byte: f64, record_bytes: &[u64], misses: &[u64]) -> Self {
        let steps = misses.len() / record_bytes.len();
        let bytes = misses.chunks(record_bytes.len()).flat_map(|step| step.iter().zip(record_bytes)).map(|(&misses, &bytes)| misses as f64 * bytes as f64).sum::<f64>();
        let moved = bytes / steps as f64 * byte;
        // Compute finishes inside the reads, or what is left runs after them.
        let compute = if compute <= overlap * moved { compute / overlap } else { moved + compute - overlap * moved };
        Self { compute, moved }
    }

    /// The step: its compute or its bytes, the slower.
    pub fn seconds(&self) -> f64 {
        self.compute.max(self.moved)
    }
}

/// A prompt group layer's cold experts, summed over the groups: those
/// conveyed (read from the file and converted) and their stored bytes, and
/// those pulled from the host tier and their resident bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PrefillLayer {
    pub conveyed: u64,
    pub cold_bytes: u64,
    pub pulled: u64,
    pub tier_bytes: u64,
}

/// What a storage device reads over a long read, a token bucket: `peak`
/// until its `burst` bytes beyond `sustained` have drained, then `sustained`,
/// each in bytes a second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReadRate {
    pub peak: f64,
    pub sustained: f64,
    pub burst: f64,
}

impl ReadRate {
    /// `bytes`' seconds, whichever of the peak and the bucket binds.
    pub fn seconds(&self, bytes: f64) -> f64 {
        (bytes / self.peak).max((bytes - self.burst) / self.sustained.min(self.peak))
    }
}

/// What a streamed prompt's prefill bar is priced from, or why an input is
/// unmeasured: its streamed layers' cold experts, the storage device's
/// read rate, the resident prefill's seconds, each
/// layer's convert ceiling (a record's seconds) and, where the bank has a
/// host tier, the link's ceiling (a byte's seconds; none on unified
/// memory).
#[derive(Clone, Debug, PartialEq)]
pub struct PrefillInputs {
    pub layers: Vec<PrefillLayer>,
    pub read_rate: Result<ReadRate, String>,
    pub resident_seconds: Result<f64, String>,
    pub convert: Result<Vec<f64>, String>,
    pub link: Option<Result<f64, String>>,
}

/// A streamed prompt's prefill bar (module doc): its storage, device and
/// link terms, in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefillBar {
    pub read: f64,
    pub resident: f64,
    pub convert: f64,
    pub link: f64,
}

impl PrefillBar {
    /// The bar's terms from `inputs`: unavailable, with why, without an
    /// input a term needs (the read rate only where the file is read, the
    /// convert's ceiling only where a record is conveyed).
    pub fn of(inputs: &PrefillInputs) -> Result<Self, String> {
        let total = |field: fn(&PrefillLayer) -> u64| inputs.layers.iter().map(field).sum::<u64>();
        let read = match total(|layer| layer.cold_bytes) {
            0 => 0.,
            bytes => inputs.read_rate.clone()?.seconds(bytes as f64),
        };
        let convert = match total(|layer| layer.conveyed) {
            0 => 0.,
            _ => {
                let ceilings = inputs.convert.clone().map_err(|reason| format!("the convert's ceiling: {reason}"))?;
                inputs.layers.iter().zip(&ceilings).map(|(layer, record)| layer.conveyed as f64 * record).sum()
            }
        };
        let link = match &inputs.link {
            None => 0.,
            Some(link) => {
                let byte = link.clone().map_err(|reason| format!("the link's ceiling: {reason}"))?;
                (total(|layer| layer.tier_bytes) + total(|layer| layer.cold_bytes)) as f64 * byte
            }
        };
        Ok(Self { read, resident: inputs.resident_seconds.clone()?, convert, link })
    }

    /// `max(storage, device, link)`.
    pub fn seconds(&self) -> f64 {
        self.read.max(self.resident + self.convert).max(self.link)
    }
}
