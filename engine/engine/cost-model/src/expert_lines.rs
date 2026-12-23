//! The one cost function of where a missed expert is computed: what a
//! streamed layer's misses add to its step, given the
//! GPU's hits, from lines this machine measured. The route's assignment
//! (through the policy words the host writes between flights,
//! [`ExpertLines::policy`], which the route computes this function from:
//! streaming_words.seismic's assignment), the bank's sizing
//! and assessment's streamed estimate (both
//! [`crate::StreamedLayers::step_seconds`]), a prompt group's stages, which its
//! size, merge sets and places are formed by (the executor's `streaming`), and the
//! harness's bar all price a layer by [`ExpertLines::serve`]; nothing else
//! prices one.
//!
//! An expert of `r` rows a layer's route chose costs, by where it is
//! computed:
//! - **the CPU**, from host memory: `t_cpu(r)` ([`CpuLines`], measured by
//!   the CPU pool's own kernel), the CPU's first of a step adding the
//!   handshake;
//! - **the GPU in place**, its record read where the host tier holds it
//!   (over the link on a discrete GPU): `t_link(r)`;
//! - **the GPU after a move**, its record's bytes moved over the link by
//!   device work behind the pass's wait (a prompt group's fill from the
//!   tier, or its converts' reads of the conveyor's records), then computed
//!   from the GPU's memory: `t_copy + t_gpu(r)`, `t_copy` the link line's
//!   record (`GpuLines::link`'s weights: the same link bytes), none on
//!   unified memory, whose bank has no host tier to move from.
//!
//! Which sites a miss may take is the pass's graph's ([`Pass`]): a decode
//! step's route assigns each miss to the CPU or in place; a prompt group's
//! pass moves every cold expert and computes it resident.
//!
//! The GPU's lines are its kernels' measured costs (`ExecutorCosts`) at the
//! expert's bytes and arithmetic, each storage's own route ([`GpuLines`]).
//!
//! A layer's misses can be served only after its router, and the only GPU
//! work of the layer that does not wait on them is its hits. Each distinct
//! missed expert, the most rows first (ties in their order), goes to the
//! site it ends soonest on, the CPU's queue from the router and the GPU's
//! from its hits, its reads in place no sooner than the link is free of the
//! step's moves beside them ([`Moves`]); the CPU wins a tie, then the link
//! (principle 2). So each miss goes where the makespan of the GPU, the link
//! and the CPU ends least, host memory's reads being the same whichever
//! serves it. The layer then adds
//!
//! ```text
//! exposed = end − hits
//! ```
//!
//! to its step: nothing done after the router hides more than the hits. Its
//! parts ([`Exposed`]) are what held the end: the GPU's queue past its hits
//! (`gpu_end − hits`), and the CPU's past the GPU's (`max(0, cpu_end −
//! gpu_end)`), split into its experts' part and the handshake its queue
//! carries, the rest.
//!
//! Every line is in whole nanoseconds ([`Nanoseconds`]), each within a
//! policy word, so at whole rows the function's sums are exact integers, the
//! same the route's u64 arithmetic computes from the policy words: the host
//! states the rule, the route computes it, and a host test runs the route's
//! reference body against [`ExpertLines::serve`].

use crate::lines::{FileLine, ReadLine, RecordLine};
use serde::{Deserialize, Serialize};
use std::fmt;

/// A line's whole nanoseconds, the nearest to what was measured, at most a
/// policy word's (`i32::MAX`, 2.1 s): every line of the cost function, so
/// the route reads each as it is ([`ExpertLines::policy`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct Nanoseconds(u32);

/// Why seconds make no line: not finite and non-negative, or past a policy
/// word.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineError(pub f64);

impl fmt::Display for LineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} s makes no line of whole nanoseconds within a policy word", self.0)
    }
}

impl std::error::Error for LineError {}

impl Nanoseconds {
    /// The whole nanoseconds nearest `seconds`.
    pub fn of(seconds: f64) -> Result<Self, LineError> {
        let nanoseconds = (seconds * 1e9).round();
        match nanoseconds >= 0. && nanoseconds <= i32::MAX as f64 {
            true => Ok(Self(nanoseconds as u32)),
            false => Err(LineError(seconds)),
        }
    }

    /// The whole nanoseconds nearest `seconds`, a line's term (finite and
    /// not negative, which a fit's terms are by construction), at most a
    /// policy word's: a term past a word is priced at the most a word says,
    /// the dearest the route weighs.
    pub fn saturating(seconds: f64) -> Self {
        assert!(seconds.is_finite() && seconds >= 0., "a line's term of {seconds} s");
        Self((seconds * 1e9).round().min(i32::MAX as f64) as u32)
    }

    /// As a float, in nanoseconds: exact.
    pub fn get(self) -> f64 {
        f64::from(self.0)
    }

    /// As its policy word.
    pub fn word(self) -> i32 {
        self.0 as i32
    }
}

impl TryFrom<u32> for Nanoseconds {
    type Error = LineError;

    fn try_from(nanoseconds: u32) -> Result<Self, LineError> {
        match nanoseconds <= i32::MAX as u32 {
            true => Ok(Self(nanoseconds)),
            false => Err(LineError(f64::from(nanoseconds) * 1e-9)),
        }
    }
}

impl From<Nanoseconds> for u32 {
    fn from(nanoseconds: Nanoseconds) -> Self {
        nanoseconds.0
    }
}

/// A CPU line in rows: an expert of `r` rows takes `one + (r − 1) · row`,
/// `row` its cost's bound ([`RowCost::bound`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RowLine {
    pub one: Nanoseconds,
    pub row: RowCost,
}

impl RowLine {
    /// An expert's nanoseconds at `rows` rows (a mean, where it is one).
    pub fn nanoseconds(&self, rows: f64) -> f64 {
        self.one.get() + (rows - 1.) * self.row.bound().get()
    }
}

/// What a row costs the CPU, as measured: a slope above its points'
/// resolution, or one within it, which the measurement bounds by the
/// resolution and no finer. Either is priced at its bound: the slope, or
/// the most the measurement admits.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RowCost {
    Measured(Nanoseconds),
    AtMost(Nanoseconds),
}

impl RowCost {
    /// What the cost function prices a row at.
    pub fn bound(self) -> Nanoseconds {
        match self {
            Self::Measured(row) | Self::AtMost(row) => row,
        }
    }
}

/// A measured request: the fastest of its samples, each on records no
/// sample before it read, and the resolution of that fastest, the second
/// fastest less it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub seconds: f64,
    pub resolution: f64,
}

impl Sample {
    /// The sample of `seconds`, a request's times; none of fewer than two,
    /// whose fastest has no resolution.
    pub fn of(seconds: &[f64]) -> Option<Self> {
        let mut sorted = seconds.to_vec();
        sorted.sort_by(f64::total_cmp);
        match sorted[..] {
            [fastest, next, ..] => Some(Self { seconds: fastest, resolution: next - fastest }),
            _ => None,
        }
    }
}

/// A GPU line: an expert of `r` rows takes the slower of reading its record
/// and its arithmetic, `max(weights, r · row)`, as the GPU's kernels stream
/// the one and compute the other at once.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PassLine {
    pub weights: Nanoseconds,
    pub row: Nanoseconds,
}

impl PassLine {
    /// An expert's nanoseconds at `rows` rows.
    pub fn nanoseconds(&self, rows: f64) -> f64 {
        self.weights.get().max(rows * self.row.get())
    }

    /// The line of an expert whose record reads in `weights` seconds and
    /// whose arithmetic takes `row` seconds a row.
    pub fn of(weights: f64, row: f64) -> Result<Self, LineError> {
        Ok(Self { weights: Nanoseconds::of(weights)?, row: Nanoseconds::of(row)? })
    }
}

/// The CPU pool's lines over a layer's records: an expert (its rows read
/// from host memory), and the handshake a request adds whatever it
/// computes: the device's request noticed and its answer published, as a
/// request of no entries takes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CpuLines {
    pub expert: RowLine,
    pub handshake: Nanoseconds,
}

/// Why the CPU's requests make no lines.
#[derive(Clone, Debug, PartialEq)]
pub enum CpuLinesError {
    /// The pool could not answer its requests.
    Unmeasured(String),
    /// A layer's lines take an expert and two rows; it has `experts`
    /// choices and `rows` rows.
    Narrow { experts: usize, rows: usize },
    /// Its points `(experts, rows, seconds)`, beyond the handshake's
    /// seconds, give an expert no cost.
    Falling { handshake: f64, points: [(usize, usize, f64); 3] },
    /// A line past a policy word.
    Line(LineError),
}

impl fmt::Display for CpuLinesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unmeasured(reason) => write!(formatter, "the CPU pool answered no request: {reason}"),
            Self::Narrow { experts, rows } => {
                write!(formatter, "a layer of {experts} choices and {rows} rows makes no CPU line")
            }
            Self::Falling { handshake, points } => {
                write!(formatter, "the CPU's points {points:?} beyond a handshake of {handshake} s give an expert no cost")
            }
            Self::Line(error) => write!(formatter, "a CPU line: {error}"),
        }
    }
}

impl std::error::Error for CpuLinesError {}

/// A measurement of CPU pool requests ([`CpuLines::measured`]): each
/// request's `(experts, rows)` to its [`Sample`], in order.
pub type Measure<'a> = dyn Fn(&[(usize, usize)]) -> Result<Vec<Sample>, String> + 'a;

impl CpuLines {
    /// The lines through requests the pool answered (`measure`: each
    /// request's `(experts, rows)`, each expert chosen by that many rows,
    /// its fastest seconds from its publication to its answer and their
    /// resolution, [`Sample`]). The handshake is a request of no entries,
    /// measured as itself. The lines are taken at the
    /// decode's operating point, the handshake removed: an expert's seconds
    /// are what `experts` experts of one row take beyond it, each; a row's
    /// what one expert of `rows` rows (the widest decode's, so the slope's
    /// signal is the largest the shape has) takes beyond one of one row,
    /// each, measured where it exceeds the two points' resolutions over the
    /// rows between, else at most that ([`RowCost`]). Only an expert of no
    /// cost refuses the lines.
    pub fn measured(
        experts: usize,
        rows: usize,
        measure: &Measure<'_>,
    ) -> Result<Self, CpuLinesError> {
        if experts == 0 || rows < 2 {
            return Err(CpuLinesError::Narrow { experts, rows });
        }
        let requests = [(1, 1), (experts, 1), (1, rows)];
        let samples = measure(&[(0, 0), requests[0], requests[1], requests[2]]).map_err(CpuLinesError::Unmeasured)?;
        let handshake = samples[0].seconds;
        let ns = |seconds| Nanoseconds::of(seconds).map_err(CpuLinesError::Line);
        let line = |samples: &[Sample]| {
            let expert = (samples[1].seconds - handshake) / experts as f64;
            if expert.is_nan() || expert <= 0. {
                let points = std::array::from_fn(|at| (requests[at].0, requests[at].1, samples[at].seconds));
                return Err(CpuLinesError::Falling { handshake, points });
            }
            let between = (rows - 1) as f64;
            let row = (samples[2].seconds - samples[0].seconds) / between;
            let resolution = (samples[2].resolution + samples[0].resolution) / between;
            let row = match row > resolution {
                true => RowCost::Measured(ns(row)?),
                false => RowCost::AtMost(ns(resolution)?),
            };
            Ok(RowLine { one: ns(expert)?, row })
        };
        Ok(Self { expert: line(&samples[1..])?, handshake: ns(handshake)? })
    }
}

/// Load-time hardware bus/resident baseline, immune to runtime
/// [`ExpertLines::passed`] OLS mutations of `link.weights` and
/// `resident.weights`. Single owner of the bus-contention inputs read by
/// [`ExpertLines::effective_cpu_for`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BusBaseline {
    /// Load-time pure uncontended link transfer time (`b / B_dma`).
    pub dma_ns: f64,
    /// Load-time GPU resident weight-read time.
    pub resident_ns: f64,
    /// Load-time pure contended link transfer time (`b / B_dma_contended`),
    /// when contended DMA is measured (always `>= dma_ns`).
    pub contended_dma_ns: Option<f64>,
}

/// The GPU's lines over a layer's expert: its record read in place where
/// the host tier holds it (over the link; on unified memory, the GPU's own
/// memory), and from the GPU's memory; and the moves the link carries
/// beside a step's reads of the layer ([`Moves`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuLines {
    pub link: PassLine,
    pub resident: PassLine,
    pub moves: Moves,
    /// Load-time pure PCIe DMA transfer time (`link.weights - resident.weights`),
    /// frozen before runtime [`ExpertLines::passed`] observations mutate
    /// `link.weights`. `None` before `passed()` has been applied (or in legacy
    /// serialized records), in which case `link.weights - resident.weights` is
    /// the load-time baseline.
    #[serde(default)]
    pub baseline_dma: Option<Nanoseconds>,
    /// Load-time GPU resident weight-read time (`resident.weights`), frozen
    /// before runtime [`ExpertLines::passed`] observations mutate
    /// `resident.weights`. `None` before `passed()` has been applied (or in
    /// legacy serialized records), in which case `resident.weights` is the
    /// load-time baseline.
    #[serde(default)]
    pub baseline_resident: Option<Nanoseconds>,
    /// Load-time pure contended PCIe DMA transfer time (`b / B_dma_contended`)
    /// under concurrent `DMA ∥ CPU` traffic, frozen independently of runtime
    /// [`ExpertLines::passed`] mutations of `link.weights` and
    /// `resident.weights`. `None` when unmeasured or before `passed()` /
    /// `decode_dma_lines()` separates it from `contended_link`, in which case
    /// `(contended_link - baseline_resident).max(dma_ns)` is used.
    #[serde(default)]
    pub baseline_contended_dma: Option<Nanoseconds>,
    /// Contended link weight-read time per expert when CPU-site runs
    /// concurrently with PCIe H2D DMA on the shared `HostRam` bus (measured
    /// from `TierCopyCosts::concurrent_dma_byte_seconds`). `None` when
    /// unmeasured or uncontended (unified memory), in which case contended
    /// link time equals uncontended `link.weights`.
    #[serde(default)]
    pub contended_link: Option<Nanoseconds>,
}

impl GpuLines {
    /// Load-time GPU resident weight-read time (`resident.weights`), immune to
    /// runtime [`ExpertLines::passed`] mutations of `resident.weights`.
    pub fn baseline_resident_ns(&self) -> f64 {
        self.baseline_resident.unwrap_or(self.resident.weights).get()
    }

    /// Load-time pure PCIe DMA transfer time (`link.weights - resident.weights`),
    /// immune to runtime [`ExpertLines::passed`] inflation of `link.weights`.
    pub fn dma_ns(&self) -> f64 {
        self.baseline_dma.map_or_else(
            || (self.link.weights.get() - self.baseline_resident_ns()).max(0.),
            Nanoseconds::get,
        )
    }

    /// Load-time hardware bus/resident baseline (`dma_ns`, `resident_ns`, and
    /// optional `contended_dma_ns`), immune to runtime [`ExpertLines::passed`]
    /// OLS noise. Single owner for [`ExpertLines::effective_cpu_for`].
    pub fn bus_baseline(&self) -> BusBaseline {
        let resident_ns = self.baseline_resident_ns();
        let dma_ns = self.dma_ns();
        let contended_dma_ns = self.contended_link.map(|contended| {
            self.baseline_contended_dma
                .map_or_else(|| (contended.get() - resident_ns).max(dma_ns), |c| c.get().max(dma_ns))
        });
        BusBaseline { dma_ns, resident_ns, contended_dma_ns }
    }

    /// Contended link line when CPU-site runs concurrently with PCIe DMA:
    /// `weights` is at least `self.link.weights`, keeping `self.link.row`.
    pub fn contended_link_line(&self) -> PassLine {
        let weights = self.contended_link.map_or(self.link.weights, |contended| contended.max(self.link.weights));
        PassLine { weights, row: self.link.row }
    }
}

/// The moves (promotions: host tier records copied into the GPU's memory)
/// beside a layer's reads, a decode step's share of a layer, as the load
/// measures them: the time they hold the link (`link`), which the layer's
/// reads in place wait behind, and the records they read from host memory
/// (`records`), which its CPU and link reads share. The copy engine moves
/// them whatever layer the step is at, so each layer bears an even share.
/// None where nothing moves: unified memory, which has no link, and a load
/// before it measured a move.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Moves {
    pub link: Nanoseconds,
    pub records: f64,
}

impl Moves {
    /// No move.
    pub const NONE: Self = Self { link: Nanoseconds(0), records: 0. };
}

/// A streamed layer's lines on the host's side: the bank's (the executor's `BankLines`),
/// and where the bank has a host tier, one tier record's read from host
/// memory at the memory's whole read rate (every CPU reading,
/// the executor's `MemoryCosts`), none without one (unified memory's bank has no
/// tier).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostLines {
    pub cpu: Option<CpuLines>,
    pub memory: Option<Nanoseconds>,
    /// One tier record's read time (`b / B_joint`) from the shared `HostRam`
    /// bus under concurrent `DMA ∥ CPU` traffic, when measured by the
    /// topology-grounded contention probe (`TierCopyCosts::concurrent_host_byte_seconds`).
    ///
    /// `None` on unified memory (where `memory` is also `None`) or before the
    /// concurrent probe has been recorded, in which case shared-bus contention
    /// falls back conservatively to `memory` (`B_joint <= B_mem`).
    #[serde(default)]
    pub joint_memory: Option<Nanoseconds>,
    /// What a request's file misses add past their reads' end as they land,
    /// at the one site its bank lands them ([`LandingLine`]); none before
    /// any line of that site is had.
    pub landing: Option<LandingLine>,
    pub record_bytes: u64,
}

impl HostLines {
    /// One tier record's read time (`b / B_joint`) on the shared `HostRam` bus
    /// under concurrent `DMA ∥ CPU` traffic: the measured `joint_memory` (at
    /// least `memory`, since concurrent traffic cannot exceed uncontended
    /// `HostRam` bandwidth), or `memory` as the conservative analytical
    /// fallback when `joint_memory` is unprobed. `None` on unified memory
    /// (`memory == None`).
    pub fn contended_memory(&self) -> Option<Nanoseconds> {
        let mem = self.memory?;
        Some(self.joint_memory.map_or(mem, |joint| joint.max(mem)))
    }
}

/// Where a layer's file misses land, by who places its bank's records, and
/// the line of what that adds past their reads' end:
/// - `Host`: into a host tier beside a discrete device, the host's landing
///   line ([`FileLine`]): `n` landings `fixed + n · record` past the last
///   read.
/// - `Device`: into the bank on unified memory, by the step's landing
///   launch (`routed_land`), which converts each record as its read lands:
///   past the last read byte the last record's conversion remains, one
///   record of the device's convert line ([`RecordLine::seconds`] of 1),
///   unless conversion is the slower of the two, when it also holds what
///   `count` records' conversions run past the reads' (the first record
///   lands, and conversion begins, one record's read in).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum LandingLine {
    Host(FileLine),
    Device(RecordLine),
}

impl LandingLine {
    /// What `count` file misses requested together (one or more) add past
    /// their reads' end, each read taking `record_read_seconds` after the
    /// one before. `count` is at least one: nothing missed lands nothing.
    pub fn seconds(&self, count: u64, record_read_seconds: f64) -> f64 {
        assert!(count > 0, "a landing prices at least one miss");
        match self {
            Self::Host(file) => file.seconds(count),
            Self::Device(convert) => {
                let behind = convert.seconds(count) - (count - 1) as f64 * record_read_seconds;
                behind.max(convert.seconds(1))
            }
        }
    }
}

/// Where the route's policy words lie (`streaming_words.seismic`'s policy
/// after its home): how many there are, and the offset of each word the
/// cost function writes. The kernels' sources own the layout; the executor
/// states it from their constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyLayout {
    pub words: usize,
    pub cpu: usize,
    pub cpu_row: usize,
    pub handshake: usize,
    pub link: usize,
    pub link_contended: usize,
    pub link_row: usize,
    pub link_busy: usize,
    pub hit: usize,
    pub hit_row: usize,
    pub priced: usize,
}

/// A layer's CPU site as the route's policy reads it: none, its lines
/// pending, or its lines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SiteLines<'a> {
    Unsited,
    Pending,
    Measured(&'a CpuLines),
}

/// A streamed layer's lines: the host's and the GPU's.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExpertLines {
    pub host: HostLines,
    pub gpu: GpuLines,
}

/// Some of the GPU's hits of a layer: `experts` distinct experts of `rows`
/// rows each (a mean, where it is one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hits {
    pub experts: f64,
    pub rows: f64,
}

/// One distinct missed expert of a layer: its rows, and when its record is
/// whole in host memory, from the router: at once for a tier record, after
/// its read and landing for a file miss ([`ExpertLines::filed`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Miss {
    pub rows: f64,
    pub ready_seconds: f64,
}

/// Where a miss is computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    Cpu,
    Link,
    Copy,
}

/// The pass a layer's misses are served in, which names the sites its graph
/// has: a decode step's route assigns each miss to the CPU or the GPU in
/// place (`assign`); a prompt group's pass moves each cold expert into the
/// GPU's memory behind its wait and computes it there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Decode,
    Group,
}

/// Where each of a layer's misses was computed (in their order), when the
/// layer ended from its router, what that added to its step, and of the
/// GPU's queue the resident compute of the misses it moved first (their
/// `t_gpu(r)`, which a measured pass's compute already holds).
#[derive(Clone, Debug, PartialEq)]
pub struct ServedMisses {
    pub sites: Vec<Site>,
    pub end_seconds: f64,
    pub exposed: Exposed,
    pub moved_compute_seconds: f64,
}

/// What a layer's misses added to its step, by what held its end past its
/// hits ([`ExpertLines::serve`]): the GPU's queue (misses read over the
/// link in place), the CPU's experts past the GPU's queue, and the
/// handshake the CPU's queue carries past it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Exposed {
    pub gpu_seconds: f64,
    pub cpu_seconds: f64,
    pub handshake_seconds: f64,
}

impl Exposed {
    pub fn total(&self) -> f64 {
        self.gpu_seconds + self.cpu_seconds + self.handshake_seconds
    }
}

impl std::ops::Add for Exposed {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            gpu_seconds: self.gpu_seconds + other.gpu_seconds,
            cpu_seconds: self.cpu_seconds + other.cpu_seconds,
            handshake_seconds: self.handshake_seconds + other.handshake_seconds,
        }
    }
}

/// Result of scheduling decode misses onto the CPU or the GPU link
/// ([`ExpertLines::serve_decode`]).
pub(crate) struct DecodeSchedule {
    pub gpu_ns: f64,
    pub cpu_ns: f64,
    pub served_cpu: bool,
    pub link_count: u64,
}

impl ExpertLines {
    /// The lines with `observed`, the landing line the load observes of
    /// its landings' site beside the lines it was priced on, where it has
    /// one.
    pub fn landed_by(self, observed: Option<LandingLine>) -> Self {
        let landing = observed.or(self.host.landing);
        Self { host: HostLines { landing, ..self.host }, ..self }
    }

    /// The lines with the CPU site's line as the load observes its
    /// requests take (`[fixed, per expert]` seconds, an expert of one row,
    /// its rows past the first at the job's row cost, which it keeps), in
    /// place of the line the job measured on an idle machine, where a site
    /// serves: what its requests take beside the machine's other work,
    /// which the route then weighs against the link. A term past a policy
    /// word is priced at a word's most ([`Nanoseconds::saturating`]).
    pub fn sited(self, observed: Option<[f64; 2]>) -> Self {
        let (Some(cpu), Some([fixed, expert])) = (self.host.cpu, observed) else {
            return self;
        };
        let (handshake, one) = (Nanoseconds::saturating(fixed), Nanoseconds::saturating(expert));
        let cpu = CpuLines { handshake, expert: RowLine { one, ..cpu.expert } };
        Self { host: HostLines { cpu: Some(cpu), ..self.host }, ..self }
    }

    /// The lines with the GPU's per-expert costs as the load observes its
    /// sampled steps' blocks take (`[fixed, per hit, per link miss, per
    /// sited miss]` seconds, an expert of one row, its rows past the first
    /// at the job's lines, which it keeps): a hit's in place of the
    /// resident line's weights, a link miss's in place of the link line's,
    /// what each costs the device beside the machine's other work. A term
    /// past a policy word is priced at a word's most
    /// ([`Nanoseconds::saturating`]).
    pub fn passed(self, observed: Option<[f64; 4]>) -> Self {
        let Some([_, hit, link, _]) = observed else {
            return self;
        };
        // Freeze the load-time pure DMA, resident compute, and pure contended
        // DMA baselines before overwriting `link.weights` / `resident.weights`
        // so runtime block-OLS inflation of either term cannot alter
        // `effective_cpu_for` and trigger a positive-feedback spiral.
        let baseline_resident = self.gpu.baseline_resident.or(Some(self.gpu.resident.weights));
        let resident_base_ns = self.gpu.baseline_resident_ns();
        let baseline_dma = self.gpu.baseline_dma.or_else(|| {
            let t_link_ns = self.gpu.link.weights.get();
            (t_link_ns > 0.).then(|| {
                let dma_ns = (t_link_ns - resident_base_ns).max(0.);
                Nanoseconds::saturating(dma_ns * 1e-9)
            })
        });
        let baseline_contended_dma = self.gpu.baseline_contended_dma.or_else(|| {
            self.gpu.contended_link.map(|contended| {
                let dma_ns = baseline_dma.map_or(0., Nanoseconds::get);
                let contended_dma_ns = (contended.get() - resident_base_ns).max(dma_ns);
                Nanoseconds::saturating(contended_dma_ns * 1e-9)
            })
        });
        let refined = |line: PassLine, seconds: f64| PassLine { weights: Nanoseconds::saturating(seconds), ..line };
        Self {
            gpu: GpuLines {
                link: refined(self.gpu.link, link),
                resident: refined(self.gpu.resident, hit),
                baseline_dma,
                baseline_resident,
                baseline_contended_dma,
                ..self.gpu
            },
            ..self
        }
    }

    /// The lines with the link's moves as the load measures them
    /// ([`Moves`]), where it measured any: the layer's reads in place then
    /// wait behind them. A term past a policy word is priced at a word's
    /// most ([`Nanoseconds::saturating`]).
    pub fn moving(self, observed: Option<(f64, f64)>) -> Self {
        let Some((link, records)) = observed else {
            return self;
        };
        assert!(records.is_finite() && records >= 0., "a step's moved records: {records}");
        Self { gpu: GpuLines { moves: Moves { link: Nanoseconds::saturating(link), records }, ..self.gpu }, ..self }
    }

    /// What `rows` rows of one expert take past its first along `line`,
    /// in seconds: what a block's time holds beyond the expert of one row
    /// its line's term is.
    pub fn rows_past_first(line: &PassLine, rows: f64) -> f64 {
        (line.nanoseconds(rows) - line.nanoseconds(1.)) * 1e-9
    }

    /// What `count` file misses of the layer requested together add past
    /// their reads' end, at the one site its bank lands them
    /// ([`LandingLine`]; none had yet: nothing to price).
    pub fn landed(&self, count: u64, record_read_seconds: f64) -> f64 {
        match (count, self.host.landing) {
            (0, _) | (_, None) => 0.,
            (count, Some(landing)) => landing.seconds(count, record_read_seconds),
        }
    }

    /// When `count` file misses of the layer requested together are whole
    /// in the tier: their one read along `line` and their landing (along
    /// the landing line where it was measured; their read alone before).
    pub fn filed(&self, line: &ReadLine, count: u64) -> f64 {
        let record_read = line.transfer_seconds(self.host.record_bytes as f64);
        line.seconds(count * self.host.record_bytes) + self.landed(count, record_read)
    }

    /// Effective CPU lines for decode assignment, accounting for shared
    /// `HostRam` bus contention between PCIe DMA (`Link`) and CPU-site (`Cpu`).
    ///
    /// When `host.contended_memory()` is `Some(t_joint)` (discrete GPU sharing
    /// `HostRam` with the CPU):
    /// - `B_joint = b / t_joint` is the aggregate `HostRam` read throughput
    ///   under concurrent `DMA ∥ CPU` traffic (measured, or conservatively
    ///   bounded by `B_mem = b / host.memory` when unprobed).
    /// - `B_dma = b / t_dma` uses the load-time baseline pure PCIe DMA time
    ///   ([`GpuLines::dma_ns`], frozen before runtime [`Self::passed`] updates
    ///   mutate `gpu.link.weights`), preventing runtime contention from
    ///   shrinking the shared-bus cost in a positive-feedback loop.
    /// - When `t_joint >= t_dma` (`B_joint <= B_dma`), PCIe DMA alone saturates
    ///   the shared `HostRam` bus leaving zero net throughput gain from
    ///   concurrent CPU-site, so `Site::Cpu` is suppressed (`None`).
    /// - When `gpu.contended_link` is measured, the DMA slowdown under
    ///   contention is priced directly on the GPU link side via
    ///   [`GpuLines::contended_link_line`], so the CPU's contended bus time
    ///   follows exact bandwidth conservation
    ///   `1 / t_cpu_bus = 1 / t_joint - 1 / t_dma_contended` (`b / B_cpu_contended`),
    ///   avoiding double-counting DMA slowdown on both sides.
    /// - When `gpu.contended_link` is unmeasured (`None`), falls back to the
    ///   spare-headroom bound `t_spare = (t_joint * t_dma) / (t_dma - t_joint)`
    ///   (suppressed when `t_spare` exceeds `t_dma + cpu.one + handshake`).
    ///
    /// On unified memory (`host.memory == None`), there is no separate `Link`
    /// sharing `HostRam` with the CPU, so `cpu` is returned unchanged.
    pub fn effective_cpu_for(&self, cpu: CpuLines) -> Option<CpuLines> {
        let Some(t_joint) = self.host.contended_memory() else {
            return Some(cpu);
        };
        let t_joint_ns = t_joint.get();
        if t_joint_ns <= 0. || (self.gpu.baseline_dma.is_none() && self.gpu.link.weights.get() <= 0.) {
            return Some(cpu);
        }
        let baseline = self.gpu.bus_baseline();
        let t_dma_ns = baseline.dma_ns;
        // Zero net HostRam throughput gain alongside saturated PCIe DMA (`B_joint <= B_dma`).
        if t_joint_ns >= t_dma_ns {
            return None;
        }
        let t_dma_eff_ns = baseline.contended_dma_ns.unwrap_or(t_dma_ns);
        if t_joint_ns >= t_dma_eff_ns {
            return None;
        }
        // Residual HostRam bandwidth left for the CPU beside DMA (`1/t_joint - 1/t_dma_eff`):
        // pricing `t_cpu_bus_ns` into `effective_one` keeps CPU eligibility and
        // `serve_decode` burst makespan strictly monotone in `cpu.one`,
        // `handshake`, `t_dma`, and `t_joint` with zero heuristic thresholds.
        let t_cpu_bus_ns = (t_joint_ns * t_dma_eff_ns) / (t_dma_eff_ns - t_joint_ns);
        let effective_one_ns = cpu.expert.one.get().max(t_cpu_bus_ns);
        // Exact aggregate-throughput gate when contended DMA is measured:
        // offloading any C in 1..=N can beat uncontended GPU-only only if
        // `1 / t_link_contended + 1 / t_cpu_eff > 1 / t_link_uncontended`.
        // Evaluated strictly on the frozen load-time `(dma_ns, resident_ns,
        // contended_dma_ns)` baseline so runtime `passed()` OLS noise on
        // `resident.weights` or `link.weights` can never flip suppression.
        if let Some(t_dma_cont_ns) = baseline.contended_dma_ns {
            let t_link_u_ns = t_dma_ns + baseline.resident_ns;
            let t_link_c_ns = (t_dma_cont_ns + baseline.resident_ns).max(t_link_u_ns);
            if t_link_u_ns > 0.
                && t_link_c_ns > 0.
                && effective_one_ns > 0.
                && (1. / t_link_c_ns) + (1. / effective_one_ns) <= (1. / t_link_u_ns)
            {
                return None;
            }
        }
        let effective_one = Nanoseconds::saturating(effective_one_ns * 1e-9);
        Some(CpuLines {
            expert: RowLine { one: effective_one, ..cpu.expert },
            handshake: cpu.handshake,
        })
    }

    /// [`Self::effective_cpu_for`] applied to `self.host.cpu`.
    pub fn effective_cpu(&self) -> Option<CpuLines> {
        self.host.cpu.and_then(|cpu| self.effective_cpu_for(cpu))
    }

    /// Assign each decode miss in `misses` (already ordered fewest-rows-first) to
    /// the CPU or the GPU in place, starting the GPU queue at `hit_ns` and
    /// notifying `on_site(tag, site)` for each assigned miss.
    ///
    /// Evaluates GPU-only uncontended (`C = 0`, `gpu.link`) against offloading
    /// the first `C` of `N` misses to CPU (`cpu_lines` + handshake) while the
    /// remaining `N - C` run on GPU at the contended link rate
    /// (`gpu.contended_link_line()`). Offloads to CPU only when the joint
    /// makespan `max(T_gpu(N - C), T_cpu(C))` is strictly less than uncontended
    /// GPU-only completion time `T_gpu_only(N)`, selecting the `C` minimizing
    /// makespan (ties to smaller `C`).
    ///
    /// Single owner of the decode-miss tie-breaking, handshake, shared-bus
    /// contention and link-busy rules shared by [`Self::serve`],
    /// [`Self::policy`] and [`crate::step::StepInputs`].
    pub(crate) fn serve_decode<T>(
        &self,
        hit_ns: f64,
        misses: impl IntoIterator<Item = (T, Miss)>,
        mut on_site: impl FnMut(T, Site),
    ) -> DecodeSchedule {
        let link_busy = self.gpu.moves.link.get();
        let Some(lines) = self.effective_cpu() else {
            let mut gpu_uncontended = hit_ns;
            let mut total = 0u64;
            for (tag, miss) in misses {
                let ready_ns = miss.ready_seconds * 1e9;
                gpu_uncontended = gpu_uncontended.max(ready_ns).max(link_busy) + self.gpu.link.nanoseconds(miss.rows);
                on_site(tag, Site::Link);
                total += 1;
            }
            return DecodeSchedule {
                gpu_ns: gpu_uncontended,
                cpu_ns: 0f64,
                served_cpu: false,
                link_count: total,
            };
        };
        let items: Vec<(T, Miss)> = misses.into_iter().collect();
        let mut gpu_uncontended = hit_ns;
        for (_, miss) in &items {
            let ready_ns = miss.ready_seconds * 1e9;
            gpu_uncontended = gpu_uncontended.max(ready_ns).max(link_busy) + self.gpu.link.nanoseconds(miss.rows);
        }
        let (mut best_c, mut best_t, mut best_gpu, mut best_cpu) = (0usize, gpu_uncontended, gpu_uncontended, 0f64);
        if !items.is_empty() {
            let contended_link = self.gpu.contended_link_line();
            let mut cpu_ns = 0f64;
            for c in 1..=items.len() {
                let miss = items[c - 1].1;
                let ready_ns = miss.ready_seconds * 1e9;
                let handshake = if c == 1 { lines.handshake.get() } else { 0. };
                cpu_ns = cpu_ns.max(ready_ns) + lines.expert.nanoseconds(miss.rows) + handshake;
                let mut gpu_c = hit_ns;
                for (_, rem) in &items[c..] {
                    let rem_ready = rem.ready_seconds * 1e9;
                    gpu_c = gpu_c.max(rem_ready).max(link_busy) + contended_link.nanoseconds(rem.rows);
                }
                let makespan = gpu_c.max(cpu_ns);
                if makespan < best_t {
                    best_t = makespan;
                    best_c = c;
                    best_gpu = gpu_c;
                    best_cpu = cpu_ns;
                }
            }
        }
        let total = items.len();
        for (index, (tag, _)) in items.into_iter().enumerate() {
            let site = if index < best_c { Site::Cpu } else { Site::Link };
            on_site(tag, site);
        }
        DecodeSchedule {
            gpu_ns: best_gpu,
            cpu_ns: best_cpu,
            served_cpu: best_c > 0,
            link_count: (total - best_c) as u64,
        }
    }

    /// Allocation-free specialization of [`Self::serve_decode`] for `tier`
    /// host-tier misses (ready at `0.0`) followed by `file` file misses (ready
    /// at `file_ready_seconds`), all with `rows` rows: O(1) when the CPU site
    /// is absent or suppressed, and O(`tier + file`) otherwise.
    pub(crate) fn serve_decode_uniform(
        &self,
        hit_ns: f64,
        tier: u64,
        file: u64,
        rows: f64,
        file_ready_seconds: f64,
    ) -> DecodeSchedule {
        let total = tier + file;
        if total == 0 {
            return DecodeSchedule { gpu_ns: hit_ns, cpu_ns: 0f64, served_cpu: false, link_count: 0 };
        }
        let link_busy = self.gpu.moves.link.get();
        let file_ready_ns = file_ready_seconds * 1e9;
        let gpu_finish = |t_rem: u64, f_rem: u64, link_ns: f64| {
            let mut gpu = hit_ns;
            if t_rem > 0 {
                gpu = gpu.max(link_busy) + t_rem as f64 * link_ns;
            }
            if f_rem > 0 {
                gpu = gpu.max(file_ready_ns).max(link_busy) + f_rem as f64 * link_ns;
            }
            gpu
        };
        let gpu_uncontended = gpu_finish(tier, file, self.gpu.link.nanoseconds(rows));
        let Some(lines) = self.effective_cpu() else {
            return DecodeSchedule {
                gpu_ns: gpu_uncontended,
                cpu_ns: 0f64,
                served_cpu: false,
                link_count: total,
            };
        };
        let contended_link_ns = self.gpu.contended_link_line().nanoseconds(rows);
        let expert_ns = lines.expert.nanoseconds(rows);
        let handshake_ns = lines.handshake.get();
        let (mut best_c, mut best_t, mut best_gpu, mut best_cpu) = (0u64, gpu_uncontended, gpu_uncontended, 0f64);
        let mut cpu_ns = 0f64;
        for c in 1..=total {
            let ready_ns = if c <= tier { 0.0 } else { file_ready_ns };
            let handshake = if c == 1 { handshake_ns } else { 0. };
            cpu_ns = cpu_ns.max(ready_ns) + expert_ns + handshake;
            let t_rem = tier.saturating_sub(c);
            let f_rem = (total - c) - t_rem;
            let gpu_c = gpu_finish(t_rem, f_rem, contended_link_ns);
            let makespan = gpu_c.max(cpu_ns);
            if makespan < best_t {
                best_t = makespan;
                best_c = c;
                best_gpu = gpu_c;
                best_cpu = cpu_ns;
            }
        }
        DecodeSchedule {
            gpu_ns: best_gpu,
            cpu_ns: best_cpu,
            served_cpu: best_c > 0,
            link_count: total - best_c,
        }
    }

    /// The layer's distinct missed experts served in `pass` beside its GPU
    /// `hits` (each expert at its resident line): each, the fewest rows first
    /// (ties in their order), at the site of the pass it ends soonest on,
    /// the CPU's queue from the router (its first paying the handshake) and
    /// the GPU's from its hits, a read in place no sooner than the link is
    /// free of the step's moves, the CPU winning a tie, then in place; and
    /// what that adds to the step (module doc). Without a CPU site a decode
    /// reads every miss in place; a group moves every miss, its fill the
    /// link's own (a decode step's moves are no group pass's).
    pub fn serve(&self, pass: Pass, hits: &[Hits], misses: &[Miss]) -> ServedMisses {
        let hit = hits.iter().map(|hits| hits.experts * self.gpu.resident.nanoseconds(hits.rows)).sum::<f64>();
        if pass == Pass::Group {
            // The fill moves each expert once it is whole in host memory,
            // earliest-ready first, over the link from a host tier (none
            // without one: unified memory's pass reads the bank's records in
            // place), then the pass computes the hits and the moved experts.
            let move_ns = match self.host.memory {
                Some(_) => self.gpu.link.weights.get(),
                None => 0.,
            };
            let mut ready: Vec<f64> = misses.iter().map(|miss| miss.ready_seconds * 1e9).collect();
            ready.sort_by(f64::total_cmp);
            let moves = ready.into_iter().fold(0f64, |moves, ready_ns| moves.max(ready_ns) + move_ns);
            let moved = misses.iter().map(|miss| self.gpu.resident.nanoseconds(miss.rows)).sum::<f64>();
            let exposed = Exposed { gpu_seconds: (moves + moved) * 1e-9, ..Exposed::default() };
            let end_seconds = (moves + hit + moved) * 1e-9;
            return ServedMisses { sites: vec![Site::Copy; misses.len()], end_seconds, exposed, moved_compute_seconds: moved * 1e-9 };
        }
        let mut order = (0..misses.len()).collect::<Vec<_>>();
        order.sort_by(|&a, &b| misses[a].rows.total_cmp(&misses[b].rows));
        let mut sites = vec![Site::Link; misses.len()];
        let DecodeSchedule { gpu_ns: gpu, cpu_ns: cpu, served_cpu: served, .. } =
            self.serve_decode(hit, order.into_iter().map(|index| (index, misses[index])), |index, site| sites[index] = site);
        // The CPU's queue carries the handshake once it served any: of what
        // it ran past the GPU's, its experts' part shown first, the
        // handshake's the rest.
        let handshake = match (served, self.host.cpu) {
            (true, Some(lines)) => lines.handshake.get(),
            _ => 0.,
        };
        let past = (cpu - gpu).max(0.);
        let experts = (cpu - handshake - gpu).max(0.);
        let exposed = Exposed { gpu_seconds: (gpu - hit) * 1e-9, cpu_seconds: experts * 1e-9, handshake_seconds: (past - experts) * 1e-9 };
        ServedMisses { sites, end_seconds: gpu.max(cpu) * 1e-9, exposed, moved_compute_seconds: 0. }
    }

    /// When a prompt group's pass has `misses`, its layer's cold experts,
    /// in the GPU's memory, from their requests: their group pass served
    /// with no hits ([`Self::serve`]), less the resident compute it carries,
    /// which the pass's measured compute holds. No miss's rows enter it.
    pub fn staged(&self, misses: &[Miss]) -> f64 {
        let served = self.serve(Pass::Group, &[], misses);
        served.end_seconds - served.moved_compute_seconds
    }

    /// When a prompt group's pass has `tiered` host-tier misses (ready at 0)
    /// and `filed` file misses (ready after [`Self::filed`]) in the GPU's
    /// memory, from their requests: [`Self::staged`] (`Pass::Group`) without
    /// resident compute. Single owner shared by runtime `Stages` and plan-time
    /// [`crate::BankPrices::prompt_seconds`].
    pub fn group_stage(&self, line: &ReadLine, tiered: u64, filed: u64) -> f64 {
        self.group_stage_with_dma(line, None, tiered, filed)
    }

    /// [`Self::group_stage`], pricing host-tier fills along the measured CE
    /// H2D DMA line (`tier_dma`, capped at `self.gpu.link.weights`) when
    /// `tier_copy_dma` moves cold experts asynchronously over DMA rather than
    /// via SM zero-copy.
    pub fn group_stage_with_dma(
        &self,
        line: &ReadLine,
        tier_dma: Option<ReadLine>,
        tiered: u64,
        filed: u64,
    ) -> f64 {
        if tiered == 0 && filed == 0 {
            return 0.;
        }
        let filed_seconds = match filed {
            0 => 0.,
            count => self.filed(line, count),
        };
        let mut lines = *self;
        if let (Some(_), Some(dma)) = (lines.host.memory, tier_dma) {
            let dma_ns = dma.transfer_seconds(lines.host.record_bytes as f64) * 1e9;
            if dma_ns.is_finite() && dma_ns > 0.0 && dma_ns < lines.gpu.link.weights.get() {
                if let Ok(weights) = Nanoseconds::try_from(dma_ns.round() as u32) {
                    lines.gpu.link.weights = weights;
                }
            }
        }
        let misses: Vec<Miss> = std::iter::repeat_n(0., tiered as usize)
            .chain(std::iter::repeat_n(filed_seconds, filed as usize))
            .map(|ready_seconds| Miss { rows: 1., ready_seconds })
            .collect();
        lines.staged(&misses)
    }

    /// The policy words of the layer's lines (`streaming_words.seismic`'s
    /// policy after its home), each `(word, value)` at `layout`'s offsets:
    /// POLICY_PRICED set, and the GPU's words and a site's effective CPU words
    /// ([`Self::effective_cpu_for`]) written, once every line the assignment
    /// reads is measured (`lines`, and a site's own, `site`) and shared-bus
    /// contention leaves spare headroom for CPU-site; else POLICY_PRICED clear
    /// and no line written, so every miss is served on the GPU's path, the CPU
    /// site off.
    pub fn policy(layout: &PolicyLayout, site: SiteLines<'_>, lines: Option<&Self>) -> Vec<(usize, i32)> {
        let mut words = Vec::with_capacity(layout.words);
        let (cpu, lines, priced) = match (site, lines) {
            (SiteLines::Unsited, Some(lines)) => (None, Some(lines), true),
            (SiteLines::Measured(cpu), Some(lines)) => match lines.effective_cpu_for(*cpu) {
                Some(effective) => (Some(effective), Some(lines), true),
                None => (None, None, false),
            },
            (SiteLines::Pending, _) | (_, None) => (None, None, false),
        };
        if let Some(cpu) = cpu {
            words.extend([(layout.cpu, cpu.expert.one), (layout.cpu_row, cpu.expert.row.bound()), (layout.handshake, cpu.handshake)]);
        }
        if let Some(lines) = lines {
            words.extend([
                (layout.link, lines.gpu.link.weights),
                (layout.link_contended, lines.gpu.contended_link_line().weights),
                (layout.link_row, lines.gpu.link.row),
                (layout.link_busy, lines.gpu.moves.link),
                (layout.hit, lines.gpu.resident.weights),
                (layout.hit_row, lines.gpu.resident.row),
            ]);
        }
        let mut words = words.into_iter().map(|(word, line)| (word, line.word())).collect::<Vec<_>>();
        words.push((layout.priced, i32::from(priced)));
        words
    }
}

impl ExpertLines {
    /// The record bytes [`Self::reference`] states its bandwidth terms at.
    pub const REFERENCE_RECORD: u64 = 1_930_000;

    /// The reference RTX 3090 host's lines over records of `record_bytes` bytes,
    /// stored and resident alike, which fixtures price by. Its bandwidth
    /// terms are the machine's rates over the record, as a load derives or
    /// measures them over each group's own (the executor's `host_lines`,
    /// `ExpertPass::lines`), here stated at its 1.93 MB records: the CPU 40
    /// µs an expert of one row from RAM; the link 86 µs in place; host
    /// memory 38 µs a record (51.2 GB/s); the GPU 5 µs a resident expert.
    /// Its other terms hold at any record: the CPU 1 µs a row more and a
    /// 4 µs handshake, the GPU 0.1 µs a row over the link or resident; no
    /// landing line.
    pub fn reference(record_bytes: u64) -> Self {
        let ns = |nanoseconds: u32| Nanoseconds::try_from(nanoseconds).expect("a fixture line");
        // A bandwidth term: `nanoseconds` at the reference record, at its
        // rate over `record_bytes`.
        let rate = |nanoseconds: u64| {
            let record = Self::REFERENCE_RECORD;
            let scaled = (nanoseconds * record_bytes + record / 2) / record;
            ns(u32::try_from(scaled).expect("a fixture line within u32 nanoseconds"))
        };
        Self {
            host: HostLines {
                cpu: Some(CpuLines {
                    expert: RowLine { one: rate(40_000), row: RowCost::Measured(ns(1_000)) },
                    handshake: ns(4_000),
                }),
                memory: Some(rate(38_000)),
                joint_memory: None,
                landing: None,
                record_bytes,
            },
            gpu: GpuLines {
                link: PassLine { weights: rate(86_000), row: ns(100) },
                resident: PassLine { weights: rate(5_000), row: ns(100) },
                moves: Moves::NONE,
                baseline_dma: None,
                baseline_resident: None,
                baseline_contended_dma: None,
                contended_link: None,
            },
        }
    }
}
