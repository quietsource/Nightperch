//! Stored tables: a streamed gathered table whose slots the host fills
//! (`TableFill::Stored`, an n-gram table), converting each row it reads from
//! the artifact into the table's resident representation as it writes it
//! (`row_conversion`), while the steps that read them wait at a gate.
//!
//! The slots and the table's directory live in host-shared storage, which
//! the host writes in place while device work is queued: the directory a
//! `seismic::Tensor::shared` tensor, and the slots a slab store of one slab
//! per record (`StoredSlots`), whose records an expert bank's table holds as
//! a set in the bank's granule pool (`StoredTable::resize`). Every step that reads the table carries two timeline
//! nodes (`stored_table_rows`): a gate before its read, and a signal after
//! it. Steps are numbered in queue order, and step `n` binds both at `n`:
//!
//! - the filler (a thread of the table's own) takes each step's rows in
//!   queue order, as the host knows them or once it learns them (a step
//!   whose tokens the device selected), converts every row the step names
//!   that no slot holds into a free slot, publishes the directory entries,
//!   and raises the gate to `n`;
//! - the device raises the read timeline to `n` once step `n` has read its
//!   rows.
//!
//! A slot is free when the latest step that named its row has read it
//! (the read timeline reached that step), never when a step still queued
//! may read it; the clock takes the free slot whose row was used least
//! lately. A directory change never moves another row's entry (a row that
//! leaves its bucket leaves a tombstone, `SlotDirectory`), so a step reading
//! the directory while the filler writes it finds every row it names; the
//! directory is rebuilt without tombstones only while no step reads it.
//!
//! A row that cannot be read fails the batch slots (sequences) that named
//! it, and a failure that is no row's (the step's selection never reached
//! the host, no slot came free) fails every slot: the failure is kept for
//! the step's owner (`failure`), who discards the failed slots' outputs and
//! fails their sequences, and the gate opens all the same so the work
//! behind it drains. The other slots' rows are published and read as
//! usual. Rows are read without filling the file cache (`Reader`,
//! `CachePolicy::Uncached`).
//!
//! A row as stored is read from one range of each of its tensors
//! (`RowRange`, `import_transforms::row_tensors`: the table's codes, and its
//! scale grid's row where it has one), each in any file, and assembled by
//! the importer's own transforms (`import_transforms::assemble_row`: under a
//! grid planar, the row's codes then its scales) before it is converted.
//!
//! A request's prompt rows are prefetched (`StoredTable::prefetch`) when its
//! state opens: the filler reads them into free slots while no step waits,
//! one step's rows at a time, and holds each until a step that names it has
//! read it, or the request ends (`StoredTable::release`). The table counts
//! the rows its filler read for each step after the step was queued
//! (`TableWaits`).

use crate::device_table::KeptRows;
use crate::planning::DirectoryForm;
use crate::slot_directory::{BitSet, SlotDirectory};
use perchcore_family_contracts::WeightDescriptor;
use seismic_io::{Reader, Ended, Range, Want};
use seismic::cpu::repack::RowConversion;
use seismic::timeline::{Gate, Reached};
use seismic::Element;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::mpsc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Duration;

/// One stored tensor's range of every row of a stored table: row `r`'s
/// `bytes` from `first + r·bytes` in the file `source` reads.
pub struct RowRange {
    pub source: Reader,
    pub first: u64,
    pub bytes: usize,
}

/// What a stored table's steps read after they were queued: the rows its
/// filler read for a step, which the step's gate waited on. A step of rows
/// the host knew is waited on only for rows no prefetch held; a step of rows
/// the device selected reads its rows once its notice reaches the host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TableWaits {
    /// Steps of host-known rows, those of them that read rows after they were
    /// queued, and those rows.
    pub known_steps: u64,
    pub known_waited: u64,
    pub known_rows: u64,
    /// Steps of selected rows, and the rows read for them.
    pub selected_steps: u64,
    pub selected_rows: u64,
}

/// What a prefetch's waiter waits on: the filler drops its end once it has
/// taken the prefetch, or stopped it.
pub struct Prefetched(mpsc::Receiver<std::convert::Infallible>);

impl Prefetched {
    /// Wait until the filler has taken the prefetch.
    pub fn wait(self) {
        // Nothing is ever sent: the sender's drop ends the wait.
        let _ = self.0.recv();
    }
}

/// What keeps a slot's row: nothing; the latest step that named it, free
/// once the read timeline reaches that step; or a prefetch's hold for steps
/// not yet queued, which no read frees: only a step that names the row, or
/// the holders' release, ends it. Only a step is a timeline value: neither
/// the absence of one nor a hold is ever compared against the timeline,
/// whose comparison (CUDA's wraps a 32-bit word) reads only values near its
/// own.
/// Packed per-slot retention tag (8 bytes instead of a 16-byte enum):
/// - `0` = `FREE` (no step or prefetch keeps the slot)
/// - `u64::MAX` = `HELD` (a prefetch holds the slot)
/// - `1..u64::MAX` = step number whose read still uses the slot
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
struct Named(u64);

impl Named {
    const FREE: Self = Self(0);
    const HELD: Self = Self(u64::MAX);

    /// What a step names: nothing before the first step (0), which no read
    /// awaits (`FREE`).
    fn by(step: u64) -> Self {
        assert_ne!(step, u64::MAX, "stored table step counter exhausted u64::MAX");
        Self(step)
    }

    #[inline]
    fn is_held(self) -> bool {
        self.0 == Self::HELD.0
    }

    /// Whether this slot is named by `step` (`0` and `u64::MAX` are sentinel
    /// tags, never live steps).
    #[inline]
    fn is_step(self, step: u64) -> bool {
        step != Self::FREE.0 && step != Self::HELD.0 && self.0 == step
    }

    #[inline]
    fn step(self) -> Option<u64> {
        (self.0 != Self::FREE.0 && self.0 != Self::HELD.0).then_some(self.0)
    }

    /// Whether the slot is free given a snapshot `read_now` of `read`
    /// (`Timeline::current`): no step named its row, or that step's read is done.
    #[inline]
    fn free_at(self, read: &seismic::Timeline<Reached>, read_now: u64) -> bool {
        match self.0 {
            0 => true,
            u64::MAX => false,
            step => read.covers(read_now, step),
        }
    }
}

/// How the host converts a stored table's rows from `stored`, their
/// encoding in the artifact, into `resident`, the representation its slots
/// hold: the CPU backend's registered row conversion, whose rows equal every
/// device repack's. Only `rows16` slots, one row to a tile, take rows one at
/// a time; `None` for any other pair.
pub fn row_conversion(stored: Element, resident: Element) -> Option<&'static RowConversion> {
    match resident.layout() {
        seismic::Layout::Rows16 => seismic::cpu::repack::resolve(stored.name(), resident.name()),
        _ => None,
    }
}

/// How long the filler waits for steps to read the rows of slots it needs
/// before it fails the step: far beyond any step's device time.
const SLOT_WAIT: Duration = Duration::from_secs(60);

/// The steps after which the rows steps named are kept.
const KEPT_AFTER_STEPS: u64 = 256;

/// The rows one step names per batch slot, each in any order and with
/// repeats.
pub enum StepRows {
    /// Known to the host when the step is queued.
    Known(Vec<Vec<u64>>),
    /// Learned once the device selected the step's tokens: the function
    /// waits for them and returns the rows, or why it could not.
    Selected(Box<dyn FnOnce() -> Result<Vec<Vec<u64>>, String> + Send>),
}

/// Why a step's rows were not all read, and whose they were.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepFailure {
    pub slots: FailedSlots,
    pub error: String,
}

/// The batch slots of a step whose rows were not all read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FailedSlots {
    /// The failure was no row's: every slot.
    Every,
    /// The slots that named a row that could not be read.
    Only(BTreeSet<usize>),
}

impl StepFailure {
    fn every(error: String) -> Self {
        Self {
            slots: FailedSlots::Every,
            error,
        }
    }

    /// Whether batch slot `slot` failed.
    pub fn fails(&self, slot: usize) -> bool {
        match &self.slots {
            FailedSlots::Every => true,
            FailedSlots::Only(slots) => slots.contains(&slot),
        }
    }
}

/// A queued step's timeline bindings: its gate and read nodes bind the
/// table's timelines at `value`.
pub struct StoredStep {
    pub gate: seismic::Timeline<Gate>,
    pub read: seismic::Timeline<Reached>,
    pub value: u64,
}

/// Where the steps that read selected tokens copy them for the host
/// (`EntryNotice`): two host-shared `[rows, 2]` copies, which the steps take
/// in turn, and a timeline each step raises to its value once its copy is
/// written. Step `v` writes copy `v % 2`, which step `v + 2` writes next:
/// it does so only once the gate step `v` waits at has opened, after the
/// filler read the copy.
pub struct SelectionNotice {
    copies: seismic::Tensor,
    timeline: seismic::Timeline<Reached>,
    /// The last step's value.
    next: Mutex<u64>,
}

/// One step's selection notice: the copy it writes and its value.
pub struct NoticeStep {
    pub tokens: seismic::Tensor,
    pub timeline: seismic::Timeline<Reached>,
    pub value: u64,
}

impl SelectionNotice {
    /// The I32 extents of a notice's copies for steps of at most `rows` rows.
    pub fn extents(rows: u64) -> [u64; 3] {
        [2, rows, 2]
    }

    /// The notice's copies: what it holds.
    pub fn copies(&self) -> &seismic::Tensor {
        &self.copies
    }

    /// A notice for steps of at most `rows` rows on `device`.
    pub fn new(charges: &seismic::Charges, rows: u64) -> Result<Self, String> {
        let failed = |error: &dyn std::fmt::Display| format!("selection notice: {error}");
        Ok(Self {
            copies: seismic::Tensor::words(charges, seismic::Element::i32(), &Self::extents(rows))
                .map_err(|error| failed(&error))?,
            timeline: seismic::Timeline::new(&charges.device()).map_err(|error| failed(&error))?,
            next: Mutex::new(0),
        })
    }

    /// The notice of the next step that reads `rows` selected tokens.
    pub fn next(&self, rows: u64) -> Result<NoticeStep, String> {
        let mut next = self.next.lock().expect("selection notice lock");
        let value = *next + 1;
        let copy = value % 2;
        let tokens = self
            .copies
            .slice_leading(copy, copy + 1)
            .and_then(|copy| copy.reshape(&self.copies.extents()[1..]))
            .and_then(|copy| copy.slice_leading(0, rows))
            .map_err(|error| format!("selection notice: {error}"))?;
        *next = value;
        Ok(NoticeStep {
            tokens,
            timeline: self.timeline.clone(),
            value,
        })
    }
}

impl NoticeStep {
    /// The step's selected (token, status) rows, once the device has copied
    /// them.
    pub fn read(&self) -> Result<Vec<[i32; 2]>, String> {
        if !self.timeline.wait(self.value, SLOT_WAIT).map_err(|error| format!("the step's selected tokens: {error}"))? {
            return Err("the step's selected tokens never reached the host".into());
        }
        let mut bytes = vec![0u8; self.tokens.byte_len() as usize];
        // SAFETY: the device wrote the copy before the signal waited for;
        // the next step to write it waits for a gate this step's filler
        // opens after this read.
        unsafe { self.tokens.read_shared(0, &mut bytes) }.map_err(|error| error.to_string())?;
        Ok(bytes
            .chunks_exact(8)
            .map(|pair| {
                [
                    i32::from_le_bytes(pair[..4].try_into().expect("four bytes")),
                    i32::from_le_bytes(pair[4..].try_into().expect("four bytes")),
                ]
            })
            .collect())
    }
}

/// A table whose slots the host fills, converting its rows as stored.
pub struct StoredTable {
    shared: Arc<Shared>,
    filler: Option<JoinHandle<()>>,
    /// The last step queued.
    queued: Mutex<u64>,
    /// Whether the kept rows were written as the load settled.
    settled: crate::settle::Once,
}

struct Job {
    step: u64,
    rows: StepRows,
}

/// What the filler is given: steps, taken in queue order before anything
/// else; and prefetches and releases, in order, taken while no step waits.
#[derive(Default)]
struct Jobs {
    steps: VecDeque<Job>,
    background: VecDeque<Background>,
    /// The table dropped: the filler takes the steps queued, and stops.
    closed: bool,
}

enum Background {
    /// Hold `rows` for `holder`, at most `reserve` of them at a time, and
    /// leave `reserve` slots unheld: one step's rows.
    Prefetch {
        holder: u64,
        rows: Vec<u64>,
        reserve: usize,
        done: mpsc::Sender<std::convert::Infallible>,
    },
    /// `holder` ended: its holds go.
    Release { holder: u64 },
    /// Fill empty slots sequentially with `next..limit` while no step or
    /// prompt prefetch waits, so tables whose slots cover them warm in the
    /// background instead of stalling decode steps on cold disk misses.
    Warmup {
        next: u64,
        limit: u64,
        slot_cursor: usize,
    },
}

/// The filler's next work.
enum Work {
    Step(Job),
    Background(Background),
}

/// Where a stored table's slots lie: `records` records of `record_rows`
/// rows of `width` resident values, one slab per record, the slabs of a
/// store of `pool`. Allocated whole: every record backed for the table's
/// life, lent from one shared allocation. Or banked: each record a granule
/// of the expert bank's pool `pool` (`BankTable::of` sizes a record to a
/// granule), every one claimed from the first and then held as a set
/// (`StoredTable::resize`).
#[derive(Clone)]
pub enum StoredSlots {
    Whole { pool: seismic::Pool, records: u64, record_rows: u64 },
    Banked { pool: seismic::Pool, records: u64, record_rows: u64 },
}

impl StoredSlots {
    fn shape(&self) -> (u64, u64) {
        match *self {
            Self::Whole { records, record_rows, .. } | Self::Banked { records, record_rows, .. } => (records, record_rows),
        }
    }
}

/// A stored table's slots: a slab store of one slab per record, slot `s`
/// row `s % record_rows` of the slab of record `s / record_rows`. A record
/// whose slab the store does not hold holds no row: its slots are never
/// taken, and are `Named::Free` with no directory entry.
struct Slots {
    store: seismic::SlabTensor,
    record_rows: usize,
    backing: Backing,
}

enum Backing {
    /// The one shared allocation every record's slab is a view of.
    Whole(seismic::Tensor),
    /// The bank's pool, which the records claim their granules from.
    Banked(seismic::Pool),
}

impl Slots {
    /// `records` records of `record_rows` rows of `width` `resident` values
    /// as `layout` places them, every record held.
    fn new(charges: &seismic::Charges, layout: &StoredSlots, resident: seismic::Element, width: u64) -> Result<Self, seismic::TensorError> {
        let (records, record_rows) = layout.shape();
        let count = usize::try_from(records)
            .map_err(|_| seismic::TensorError::SlabLayout("records exceed host domain".into()))?;
        let rows = usize::try_from(record_rows)
            .map_err(|_| seismic::TensorError::SlabLayout("record rows exceed host domain".into()))?;
        let regions = vec![seismic::SlabRegion { element: resident, row_shape: vec![record_rows, width] }];
        match layout {
            StoredSlots::Whole { pool, .. } => {
                // The store's one region lent whole: every record's rows,
                // record after record, each record a lent slab.
                let allocation = seismic::Tensor::shared(charges, resident, &[records, record_rows, width])?;
                let store = seismic::SlabTensor::in_pool_over(charges, pool, 1, records, &regions, vec![allocation.clone()])?;
                Ok(Self { store, record_rows: rows, backing: Backing::Whole(allocation) })
            }
            StoredSlots::Banked { pool, .. } => {
                let store = seismic::SlabTensor::in_pool(charges, pool, 1, records, &regions)?;
                store.add_slabs(count, seismic::SlabFill::Zeroed)?;
                Ok(Self { store, record_rows: rows, backing: Backing::Banked(pool.clone()) })
            }
        }
    }

    fn record_rows(&self) -> usize {
        self.record_rows
    }

    fn backed_records(&self) -> usize {
        self.store.backed_count()
    }

    /// The records held.
    fn records(&self) -> impl Iterator<Item = usize> {
        self.store.backed().into_iter()
    }

    /// The slots of the records held.
    fn held(&self) -> usize {
        self.store.backed_count() * self.record_rows()
    }

    /// When `slot` lies in an unbacked record, returns the number of slots
    /// moving backward to leave that record; otherwise `0`.
    #[inline]
    fn unbacked_skip(&self, slot: usize) -> usize {
        if self.store.is_backed(slot / self.record_rows) {
            0
        } else {
            (slot % self.record_rows) + 1
        }
    }

    /// The resident row of `slot`, of a record held: one slab's view.
    fn row(&self, slot: usize, slot_bytes: usize) -> (seismic::Tensor, u64) {
        let record_rows = self.record_rows();
        let rows = self
            .store
            .slab_region(slot / record_rows, 0)
            .expect("a slot's record lies in the store")
            .expect("a taken slot's record is held");
        (rows, ((slot % record_rows) * slot_bytes) as u64)
    }
}

/// How many of a record's rows the table's LRU stack samples
/// ([`RowStack`]): each record's share of a curve is then counted from
/// about this many rows (a relative resolution of about 1/16).
const SAMPLED_PER_RECORD: u64 = 256;

/// The LRU stack of a stored table's rows (Mattson's, on the bank's one
/// reuse-distance stack, `experts::Ranks`), sampled spatially by each row's
/// hash (SHARDS): a row is sampled with probability `p / record_rows`, `p`
/// the least of `SAMPLED_PER_RECORD` and `record_rows`, so a sampled row `k`
/// deep in the stack is about `k / p` records deep. Every step's rows are
/// ranked; those of the steps whose rows the device selected (decode) are
/// counted into the curve by their depth before it. A row deeper than every
/// record is dropped, and reads again as one never read.
struct RowStack {
    records: usize,
    record_rows: u64,
    /// Sampled rows by the step that last read them, at most every
    /// record's, and the steps read.
    ranks: crate::experts::Ranks<u64, u64>,
    last: std::collections::HashMap<u64, u64>,
    steps: u64,
    curve: crate::assessment::TableCurve,
}

impl RowStack {
    fn new(records: u64, record_rows: u64, ranges: Vec<crate::assessment::TableRange>) -> Self {
        Self {
            records: records as usize,
            record_rows,
            ranks: crate::experts::Ranks::default(),
            last: std::collections::HashMap::new(),
            steps: 0,
            curve: crate::assessment::TableCurve {
                steps: 0,
                rows: 0,
                sampled: vec![0; records as usize + 1],
                record_rows,
                ranges,
            },
        }
    }

    /// Step rows `rows`, each once, read together; `counted`: a decode
    /// step's, counted into the curve.
    fn read(&mut self, rows: &[u64], counted: bool) {
        let record_rows = self.record_rows;
        // A record of fewer rows has every one sampled.
        let per = SAMPLED_PER_RECORD.min(record_rows);
        let sampled = rows
            .iter()
            .copied()
            .filter(|&row| (u64::from(crate::slot_directory::hash(row as i32)) * record_rows) >> 32 < per)
            .collect::<Vec<_>>();
        let depths = sampled
            .iter()
            .map(|&row| match self.last.get(&row) {
                Some(&last) => ((self.ranks.above(last, row) as u64 / per) as usize).min(self.records),
                None => self.records,
            })
            .collect::<Vec<_>>();
        let stamp = self.steps;
        self.steps += 1;
        for &row in &sampled {
            if let Some(last) = self.last.insert(row, stamp) {
                self.ranks.remove(last, row);
            }
            self.ranks.insert(stamp, row, self.last.len());
        }
        while self.last.len() > self.records * per as usize {
            let (oldest, deepest) = self
                .ranks
                .oldest()
                .map(|(stamp, rows)| (stamp, rows[0]))
                .expect("a held row is ranked");
            self.ranks.remove(oldest, deepest);
            self.last.remove(&deepest);
        }
        if counted {
            self.curve.steps += 1;
            self.curve.rows += rows.len() as u64;
            for depth in depths {
                self.curve.sampled[depth] += 1;
            }
        }
    }
}

struct Shared {
    /// The rows steps read, ranked by recency.
    stack: Mutex<RowStack>,
    /// The slots as kernels bind them: the slab store's logical region,
    /// whose address table stays valid as records are added and freed.
    slots: seismic::Tensor,
    /// The slot slab store and backing metadata (mutations serialize under
    /// `state`, while `backed_count` / `is_backed` are lock-free).
    store: Slots,
    /// `[entries, fields]` I32 (`DirectoryForm`).
    directory: seismic::Tensor,
    fields: u64,
    /// The table's weight, whose transforms assemble a row as stored from
    /// its ranges (`import_transforms::assemble_row`).
    descriptor: WeightDescriptor,
    /// How a row as stored becomes a slot's row.
    conversion: &'static RowConversion,
    width: u64,
    /// The bytes of a slot's row.
    slot_bytes: usize,
    /// The table's `rows` rows in the artifact's files: a range of each of
    /// its row tensors.
    ranges: Vec<RowRange>,
    rows: u64,
    gate: seismic::Timeline<Gate>,
    read: seismic::Timeline<Reached>,
    jobs: Mutex<Jobs>,
    /// Wakes the filler when jobs arrive.
    arrived: Condvar,
    state: Mutex<State>,
    failures: Mutex<BTreeMap<u64, StepFailure>>,
    waits: Mutex<TableWaits>,
    /// The last step the filler took, and the last whose gate it opened.
    taken: AtomicU64,
    opened: AtomicU64,
    /// Set once the device is lost or failed to drain: every pending or future
    /// `queue`, `abandon`, and filler wait fails immediately instead of
    /// waiting `SLOT_WAIT` for a dead device to advance `read`.
    aborted: OnceLock<String>,
    kept: Option<KeptRows>,
}

struct State {
    directory: SlotDirectory,
    /// Per slot, what keeps its row.
    named: Vec<Named>,
    /// Per slot, whether a step named its row, here or when the table was
    /// last served.
    served: BitSet,
    /// The rows prefetches hold (their slots `Named::HELD`), each with the
    /// holders holding it.
    holds: HashMap<u64, Vec<u64>>,
}

impl StoredTable {
    /// A table of `rows` rows of `width` values of `descriptor`'s weight,
    /// stored as `stored` once assembled from `ranges` (one of each of its
    /// row tensors, `import_transforms::row_tensors`, in order), in
    /// `layout`'s slots of the `resident` representation, every record
    /// held, and a directory of `form`, on `device`. Its slots are
    /// empty (`seed`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        charges: &seismic::Charges,
        descriptor: &WeightDescriptor,
        stored: seismic::Element,
        resident: seismic::Element,
        rows: u64,
        width: u64,
        layout: StoredSlots,
        form: DirectoryForm,
        ranges: Vec<RowRange>,
        kept: Option<KeptRows>,
    ) -> Result<Self, String> {
        let failed = |error: &dyn std::fmt::Display| format!("stored table: {error}");
        let conversion = row_conversion(stored, resident).ok_or_else(|| {
            failed(&format!(
                "no host row conversion of {} into {}",
                stored.name(),
                resident.name()
            ))
        })?;
        let row_bytes = |element: seismic::Element| {
            element
                .canonical_byte_len(&[1, width])
                .map_err(|error| failed(&error))
        };
        let (slot_bytes, row_bytes) = (row_bytes(resident)?, row_bytes(stored)?);
        // A stored row and a slot's row are one piece of the conversion.
        let values = usize::try_from(width).map_err(|error| failed(&error))?;
        let piece = (conversion.source_bytes(1, values), conversion.stored_row_bytes(values));
        if piece != (row_bytes as usize, Some(slot_bytes as usize)) {
            return Err(failed(&"a stored row does not convert into one slot's row"));
        }
        // Each range lies in its file, and the ranges of a row assemble into
        // one row as stored.
        if ranges.iter().any(|range| range.source.size() < range.first + rows * range.bytes as u64) {
            return Err(failed(&"the artifact does not hold the table's rows"));
        }
        let zeros = ranges.iter().map(|range| vec![0u8; range.bytes]).collect::<Vec<_>>();
        let assembled = crate::import_transforms::assemble_row(
            descriptor,
            width,
            &zeros.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        )
        .map_err(|error| failed(&error))?;
        if assembled.len() as u64 != row_bytes {
            return Err(failed(&format!(
                "ranges of {:?} bytes assemble into {} bytes, not a row of {row_bytes}",
                ranges.iter().map(|range| range.bytes).collect::<Vec<_>>(),
                assembled.len()
            )));
        }
        let (records, record_rows) = layout.shape();
        let slots = records * record_rows;
        if slots == 0 || slots > rows || slots > i32::MAX as u64 || rows > i32::MAX as u64 {
            return Err(failed(&format!("{slots} slots for {rows} rows")));
        }
        // One slot to a tile: a record's slots leave the directory one by
        // one as the record goes (`StoredTable::resize`).
        let directory = SlotDirectory::new(rows, slots, 1, form);
        let (entries, fields) = (form.entries(rows, slots), form.fields());
        let slots_store = Slots::new(charges, &layout, resident, width).map_err(|error| failed(&error))?;
        let slots_view = slots_store.store.logical_region(0).map_err(|error| failed(&error))?;
        let directory_tensor =
            seismic::Tensor::words(charges, seismic::Element::i32(), &[entries, fields])
                .map_err(|error| failed(&error))?;
        let curve_ranges = ranges
            .iter()
            .map(|range| crate::assessment::TableRange { first: range.first, bytes: range.bytes as u64 })
            .collect();
        let shared = Arc::new(Shared {
            stack: Mutex::new(RowStack::new(records, record_rows, curve_ranges)),
            slots: slots_view,
            store: slots_store,
            directory: directory_tensor,
            fields,
            descriptor: descriptor.clone(),
            conversion,
            width,
            slot_bytes: slot_bytes as usize,
            ranges,
            rows,
            gate: seismic::Timeline::new(&charges.device()).map_err(|error| failed(&error))?,
            read: seismic::Timeline::new(&charges.device()).map_err(|error| failed(&error))?,
            jobs: Mutex::new(Jobs::default()),
            arrived: Condvar::new(),
            state: Mutex::new(State {
                directory,
                named: vec![Named::FREE; slots as usize],
                served: BitSet::new(slots as usize),
                holds: HashMap::new(),
            }),
            failures: Mutex::new(BTreeMap::new()),
            waits: Mutex::new(TableWaits::default()),
            taken: AtomicU64::new(0),
            opened: AtomicU64::new(0),
            aborted: OnceLock::new(),
            kept,
        });
        // The directory starts with every entry empty.
        {
            let mut state = shared.state.lock().expect("stored table lock");
            let bytes = state.directory.entry_bytes();
            // SAFETY: no device work uses the table yet.
            unsafe { shared.directory.write_shared(0, &bytes) }.map_err(|error| failed(&error))?;
        }
        let filler = {
            let shared = shared.clone();
            seismic::threads::spawn("stored-table-filler", move || shared.fill())
            .map_err(|error| failed(&error))?
        };
        Ok(Self {
            shared,
            filler: Some(filler),
            queued: Mutex::new(0),
            settled: Default::default(),
        })
    }

    /// The slots as kernels bind them, `[records, record_rows, width]`:
    /// the slab store's logical region, valid across resizes.
    pub fn slots_tensor(&self) -> &seismic::Tensor {
        &self.shared.slots
    }

    /// The directory readers find a row's slot in (`gathered_row`).
    pub fn directory(&self) -> &seismic::Tensor {
        &self.shared.directory
    }

    /// What the table allocates beside its slots: its directory.
    pub fn directory_bytes(&self) -> u64 {
        self.shared.directory.storage_bytes()
    }

    /// Fill the slots with the rows steps named when the table was last
    /// served, before its first step.
    pub fn seed(&self) -> Result<(), String> {
        let state = self.shared.state.lock().expect("stored table lock");
        let rows = self
            .shared
            .kept
            .as_ref()
            .map_or_else(Vec::new, KeptRows::read)
            .into_iter()
            .filter(|row| *row < self.shared.rows)
            .take(self.shared.store.held())
            .collect::<Vec<_>>();
        match self.shared.bring(state, 0, &[rows], true) {
            Ok((_, None, _)) => {
                // Only warm sequentially when the table's held slots cover the
                // entire table; warming an uncovered table (e.g. 2.95M slots
                // over a 320M-row n-gram table) would fill every slot with
                // unaccessed rows `0..held`, contend on `state.lock()`, and
                // thrash the OS page cache.
                if self.shared.rows > 0 && self.shared.store.held() as u64 >= self.shared.rows {
                    let _ = self.shared.submit(Background::Warmup {
                        next: 0,
                        limit: self.shared.rows,
                        slot_cursor: 0,
                    });
                }
                Ok(())
            }
            Ok((_, Some(failure), _)) => Err(failure.error),
            Err(error) => Err(error),
        }
    }

    /// Hold `rows` (a request's prompt rows, in prompt order, with repeats)
    /// for `holder` ahead of the steps that will name them: the filler reads
    /// the ones no slot holds into free slots while no step waits, at most
    /// `reserve` (one step's rows) at a time, and holds each until a step
    /// that names it has read it, or `holder` is released. It opens no gate,
    /// and stops where holding more would leave fewer than `reserve` slots
    /// unheld, or no slot is free: steps read the rest.
    pub fn prefetch(&self, holder: u64, rows: Vec<u64>, reserve: usize) -> Result<Prefetched, String> {
        let (done, waiter) = mpsc::channel();
        self.shared.submit(Background::Prefetch { holder, rows, reserve: reserve.max(1), done })?;
        Ok(Prefetched(waiter))
    }

    /// `holder` ended: the rows it holds that no step named are free once no
    /// other holder holds them.
    pub fn release(&self, holder: u64) -> Result<(), String> {
        self.shared.submit(Background::Release { holder })
    }

    /// What its steps read after they were queued, so far.
    pub fn waits(&self) -> TableWaits {
        *self.shared.waits.lock().expect("stored table waits lock")
    }

    /// The records whose slots hold rows now.
    pub fn records(&self) -> u64 {
        self.shared.store.backed_records() as u64
    }

    /// What its decode steps read, by depth ([`RowStack`]).
    pub fn curve(&self) -> crate::assessment::TableCurve {
        self.shared.stack.lock().expect("stored table stack lock").curve.clone()
    }

    /// What the slots are charged now: of a banked table, the records it
    /// holds, a granule of its pool each
    /// ([`crate::planning::BankTable::held_bytes`], its plan's charge too);
    /// of one allocated whole, its allocation, which the table holds for its
    /// life. The slab store's address table, which the slots' logical view
    /// lies in (`Self::slots_tensor`), is not theirs.
    pub fn charged_bytes(&self) -> u64 {
        match &self.shared.store.backing {
            Backing::Whole(allocation) => allocation.charged_bytes(),
            Backing::Banked(pool) => {
                crate::planning::BankTable::held_bytes(pool.granule(), self.records())
                    .expect("invariant violated: a table's held records' bytes fit u64")
            }
        }
    }

    /// Hold `records` records of a banked table (`StoredSlots::Banked`), at
    /// least one and at most every one; a shrink with every step queued so
    /// far read (the domain brings the device past every begun step first).
    /// A shrink evicts the records whose rows are worth least
    /// ([`Shared::evict`]): it takes their rows out of the
    /// directory, publishes it, then frees their slabs, moving no row; a
    /// growth claims records from the pool (the store's lowest absent ones),
    /// then fills them as steps name rows. The pool's refusal of a growth
    /// (`Ok(Err)`) leaves the table serving the records it holds.
    pub fn resize(&self, records: u64) -> Result<Result<(), seismic::TensorError>, String> {
        // Held throughout: no step is queued between the check that every
        // queued step read and the shrink that relies on it.
        let queued = self.queued.lock().expect("stored table queue lock");
        let mut guard = self.shared.state.lock().expect("stored table lock");
        let state = &mut *guard;
        let Backing::Banked(_) = &self.shared.store.backing else {
            return Err("a stored table allocated whole has no resize".into());
        };
        let (held, extent) = (self.shared.store.backed_records() as u64, self.shared.store.store.capacity() as u64);
        let unread = records < held
            && !self.shared.read.reached(*queued).map_err(|error| format!("a stored table's queued reads: {error}"))?;
        if records == 0 || records > extent || unread {
            return Err(format!(
                "a stored table of {extent} records resizes to {records}, a shrink with every queued step read"
            ));
        }
        if records < held {
            return self.shared.evict(state, (held - records) as usize);
        }
        // Each record a granule of the pool, which grows by a block where
        // none is free, as its ledger entry admits. On refusal, roll back
        // any partial slabs added in this resize so the table's backed slabs
        // stay consistent with the abandoned growth claim.
        let mut added = Vec::new();
        for _ in held..records {
            match self.shared.store.store.add_slab(seismic::SlabFill::Zeroed) {
                Ok(slab) => added.push(slab),
                Err(error) => {
                    self.shared
                        .store
                        .store
                        .free_slabs(&added)
                        .map_err(|e| format!("a stored table could not roll back slabs {added:?}: {e}"))?;
                    if !added.is_empty() {
                        let pool = self.shared.store.store.pool();
                        pool.return_freed_sync(added.len() as u64 * pool.granule())
                            .map_err(|e| format!("a stored table could not return rolled-back slabs: {e}"))?;
                    }
                    return Ok(Err(error));
                }
            }
        }
        Ok(Ok(()))
    }

    /// A step that reads the table is being queued, with the rows it
    /// names: its timeline bindings. The step's gate opens once its rows
    /// are in their slots, after every step queued before it.
    pub fn queue(&self, rows: StepRows) -> Result<StoredStep, String> {
        if let Some(reason) = self.shared.aborted.get() {
            return Err(format!("the stored table was aborted: {reason}"));
        }
        let mut queued = self.queued.lock().expect("stored table queue lock");
        let step = *queued + 1;
        {
            let mut jobs = self.shared.jobs.lock().expect("stored table jobs lock");
            if jobs.closed {
                return Err("the stored table's filler has stopped".into());
            }
            jobs.steps.push_back(Job { step, rows });
        }
        self.shared.arrived.notify_one();
        *queued = step;
        Ok(StoredStep {
            gate: self.shared.gate.clone(),
            read: self.shared.read.clone(),
            value: step,
        })
    }

    /// Mark the table's device as lost or undrained: every pending or future
    /// `queue`, `abandon`, and filler wait fails immediately instead of
    /// waiting `SLOT_WAIT` for a dead device to advance the `read` timeline.
    pub fn abort(&self, reason: impl Into<String>) {
        let _ = self.shared.aborted.set(reason.into());
        // Wake any filler or waiter blocked on `self.shared.read.wait(...)`
        // for a device that will never signal again.
        let step = *self.queued.lock().expect("stored table queue lock");
        if step > 0 {
            let _ = self.shared.read.reach(step);
        }
    }

    /// Step `value` was queued but will never run: its read is done once
    /// every step before it has read. Precondition: no step queued after it
    /// has been submitted.
    pub fn abandon(&self, value: u64) -> Result<(), String> {
        if let Some(reason) = self.shared.aborted.get() {
            return Err(format!("the stored table was aborted: {reason}"));
        }
        // The filler opens the gate of every step it takes; the device
        // raises the read timeline as every step up to a value has read, and
        // with none of them pending the host raises it in the device's place
        // for the step that never runs.
        let lost = |error: seismic::ExecutionError| format!("an abandoned stored-table step's predecessors: {error}");
        let taken = self.shared.gate.wait_signalled(value, SLOT_WAIT).map_err(lost)?
            && self.shared.read.wait(value.saturating_sub(1), SLOT_WAIT).map_err(lost)?;
        if let Some(reason) = self.shared.aborted.get() {
            return Err(format!("the stored table was aborted: {reason}"));
        }
        if !taken {
            return Err("an abandoned stored-table step's predecessors did not read".into());
        }
        self.shared
            .read
            .reach(value)
            .map_err(|error| error.to_string())
    }

    /// Why step `value`'s rows were not all read, once its gate opened, and
    /// whose they were: the failed slots' reads found other rows, and their
    /// outputs are not to be used.
    pub fn failure(&self, value: u64) -> Option<StepFailure> {
        self.shared
            .failures
            .lock()
            .expect("stored table failures lock")
            .get(&value)
            .cloned()
    }

    /// Step `value`'s outcome was taken: its failure, and those of the
    /// steps before it, are forgotten.
    pub fn retire(&self, value: u64) {
        let mut failures = self
            .shared
            .failures
            .lock()
            .expect("stored table failures lock");
        *failures = failures.split_off(&(value + 1));
    }
}

impl Drop for StoredTable {
    /// The filler takes every step queued, so every gate a submitted step
    /// waits at opens, and stops.
    fn drop(&mut self) {
        self.shared.jobs.lock().expect("stored table jobs lock").closed = true;
        self.shared.arrived.notify_one();
        if let Some(filler) = self.filler.take() {
            filler.join().expect("the filler's panic ends the process");
        }
        crate::settle::Owed::settle(self);
    }
}

/// The rows its steps named are kept for the next load, once: as the load
/// settles, or else as the table drops.
impl crate::settle::Owed for StoredTable {
    fn settle(&self) {
        if self.settled.first() {
            let state = self.shared.state.lock().expect("stored table lock");
            self.shared.keep(&state);
        }
    }
}

impl Shared {
    /// Give the filler `background` work, behind every step.
    fn submit(&self, background: Background) -> Result<(), String> {
        {
            let mut jobs = self.jobs.lock().expect("stored table jobs lock");
            if jobs.closed {
                return Err("the stored table's filler has stopped".into());
            }
            jobs.background.push_back(background);
        }
        self.arrived.notify_one();
        Ok(())
    }

    /// The filler: each step in queue order, and its other work while no
    /// step waits, until the table drops with every step taken.
    fn fill(&self) {
        loop {
            let work = {
                let mut jobs = self.jobs.lock().expect("stored table jobs lock");
                loop {
                    if let Some(job) = jobs.steps.pop_front() {
                        break Work::Step(job);
                    }
                    if jobs.closed {
                        return;
                    }
                    if let Some(background) = jobs.background.pop_front() {
                        break Work::Background(background);
                    }
                    jobs = self.arrived.wait(jobs).expect("stored table jobs lock");
                }
            };
            match work {
                Work::Step(job) => self.fill_step(job),
                Work::Background(Background::Prefetch { holder, mut rows, reserve, done }) => {
                    // One step's rows at a time: a step queued meanwhile is
                    // taken before the rest.
                    let rest = rows.split_off(reserve.min(rows.len()));
                    if self.prefetch(holder, &rows, reserve) && !rest.is_empty() {
                        self.jobs
                            .lock()
                            .expect("stored table jobs lock")
                            .background
                            .push_front(Background::Prefetch { holder, rows: rest, reserve, done });
                    }
                }
                Work::Background(Background::Release { holder }) => self.release(holder),
                Work::Background(Background::Warmup { next, limit, slot_cursor }) => {
                    const WARMUP_CHUNK: u64 = 128;
                    if let Some((following, next_cursor)) = self.warmup(next, limit, slot_cursor, WARMUP_CHUNK) {
                        let mut jobs = self.jobs.lock().expect("stored table jobs lock");
                        if !jobs.closed {
                            jobs.background.push_back(Background::Warmup {
                                next: following,
                                limit,
                                slot_cursor: next_cursor,
                            });
                        }
                    }
                }
            }
        }
    }

    /// Step `step`: hold its rows, then open its gate.
    fn fill_step(&self, Job { step, rows }: Job) {
        self.taken.store(step, Ordering::SeqCst);
        if let Some(reason) = self.aborted.get() {
            self.failures
                .lock()
                .expect("stored table failures lock")
                .insert(step, StepFailure::every(format!("the stored table was aborted: {reason}")));
            let _ = self.gate.signal(step);
            self.opened.store(step, Ordering::SeqCst);
            return;
        }
        let selected = matches!(rows, StepRows::Selected(_));
        let failure = match rows {
            StepRows::Known(rows) => Ok(rows),
            StepRows::Selected(rows) => rows(),
        }
        .and_then(|rows| {
            let distinct = rows.iter().flatten().copied().collect::<BTreeSet<_>>();
            self.stack
                .lock()
                .expect("stored table stack lock")
                .read(&distinct.into_iter().collect::<Vec<_>>(), selected);
            let state = self.state.lock().expect("stored table lock");
            let (state, failure, read) = self.bring(state, step, &rows, true)?;
            let mut waits = self.waits.lock().expect("stored table waits lock");
            match selected {
                true => {
                    waits.selected_steps += 1;
                    waits.selected_rows += read;
                }
                false => {
                    waits.known_steps += 1;
                    waits.known_waited += u64::from(read > 0);
                    waits.known_rows += read;
                }
            }
            drop(waits);
            if step == KEPT_AFTER_STEPS {
                self.keep(&state);
            }
            Ok(failure)
        })
        .unwrap_or_else(|error| Some(StepFailure::every(error)));
        if let Some(failure) = failure {
            self.failures
                .lock()
                .expect("stored table failures lock")
                .insert(step, failure);
        }
        // Open the gate whatever happened: the work behind it drains.
        if let Err(error) = self.gate.signal(step) {
            self.failures
                .lock()
                .expect("stored table failures lock")
                .insert(step, StepFailure::every(error.to_string()));
        }
        self.opened.store(step, Ordering::SeqCst);
    }

    /// Hold `rows` for `holder` in slots free now ([`StoredTable::prefetch`]):
    /// the rows a slot holds are held where they are, and the others read
    /// into free slots, never waiting for one. Whether it may hold more.
    fn prefetch(&self, holder: u64, rows: &[u64], reserve: usize) -> bool {
        let mut guard = self.state.lock().expect("stored table lock");
        let state = &mut *guard;
        let Ok(read_now) = self.read.current() else {
            return false;
        };
        let slots = self.store.held();
        let mut seen = HashSet::with_capacity(rows.len());
        let mut absent = Vec::new();
        let mut more = true;
        // A row outside the table fails the step that names it.
        for &row in rows.iter().filter(|row| **row < self.rows && seen.insert(**row)) {
            if let Some(slot) = state.directory.use_slot(row) {
                let slot = slot as usize;
                if state.named[slot].is_held() {
                    hold(&mut state.holds, row, holder);
                    continue;
                }
                if state.holds.len() + absent.len() + reserve >= slots {
                    more = false;
                    break;
                }
                // Never overwrite an in-flight GPU step's retention tag with
                // `Named::HELD`, otherwise `release(holder)` could flip the
                // slot to `Named::FREE` before the device finishes reading it.
                if state.named[slot].free_at(&self.read, read_now) {
                    state.named[slot] = Named::HELD;
                    hold(&mut state.holds, row, holder);
                }
                continue;
            }
            if state.holds.len() + absent.len() + reserve >= slots {
                more = false;
                break;
            }
            absent.push(row);
        }
        let mut taken = Vec::with_capacity(absent.len());
        let mut claimed = (!absent.is_empty()).then(|| BitSet::new(state.named.len()));
        for _ in &absent {
            let (named, read, held) = (&state.named, &self.read, &self.store);
            // A slot of a record not held is skipped in O(1) per record.
            let skip = |slot: usize| held.unbacked_skip(slot);
            let kept = |slot: usize| {
                claimed.as_ref().is_some_and(|c| c.get(slot)) || !named[slot].free_at(read, read_now)
            };
            match state.directory.free_skipping(skip, kept) {
                Some((slot, _)) => {
                    // Free until its row is read in.
                    state.named[slot] = Named::FREE;
                    if let Some(claimed) = &mut claimed {
                        claimed.set(slot);
                    }
                    taken.push(slot);
                }
                // No slot is free now: steps read the rest.
                None => {
                    more = false;
                    break;
                }
            }
        }
        absent.truncate(taken.len());
        // A row that cannot be read is left to its step, which fails on it.
        // A fill, wanted at no instant: no step waits on it.
        let errors = self.read_rows(&self.store, &absent, &taken, Want::undated(0.));
        for ((row, slot), error) in absent.iter().zip(&taken).zip(errors) {
            if error.is_none() {
                state.directory.hold(*row, *slot, true);
                state.served.clear(*slot);
                state.named[*slot] = Named::HELD;
                hold(&mut state.holds, *row, holder);
            }
        }
        // A crowded directory is rebuilt by the next step, which waits for
        // the reads before it. The directory is host-shared storage the
        // table allocated: a write to it failing is a defect.
        self.publish(state).expect("the stored table's directory is written in place");
        more
    }

    /// `holder`'s holds go: a row no other holder holds is free once every
    /// step that named it has read it.
    fn release(&self, holder: u64) {
        let mut state = self.state.lock().expect("stored table lock");
        let State { holds, directory, named, .. } = &mut *state;
        holds.retain(|row, holders| {
            holders.retain(|held| *held != holder);
            let kept = !holders.is_empty();
            if let (false, Some(slot)) = (kept, directory.slot(*row)) {
                if named[slot as usize].is_held() {
                    named[slot as usize] = Named::FREE;
                }
            }
            kept
        });
    }

    /// Fill empty backed slots with `next..min(next + chunk, limit)` while no
    /// step or prompt prefetch waits: never evicts an occupied slot, never
    /// marks slots used or served, and stops as soon as all empty slots are
    /// filled or `limit` is reached.
    fn warmup(&self, next: u64, limit: u64, slot_cursor: usize, chunk: u64) -> Option<(u64, usize)> {
        if self.aborted.get().is_some() || next >= limit {
            return None;
        }
        let mut guard = self.state.lock().expect("stored table lock");
        let state = &mut *guard;
        let end = next.saturating_add(chunk).min(limit);
        let mut absent = Vec::new();
        for row in next..end {
            if state.directory.slot(row).is_none() {
                absent.push(row);
            }
        }
        if absent.is_empty() {
            return (end < limit).then_some((end, slot_cursor));
        }
        let total_slots = state.named.len();
        let record_rows = self.store.record_rows();
        let mut taken = Vec::with_capacity(absent.len());
        let mut cursor = slot_cursor;
        while cursor < total_slots && taken.len() < absent.len() {
            let record = cursor / record_rows;
            if !self.store.store.is_backed(record) {
                cursor = (record + 1).saturating_mul(record_rows);
                continue;
            }
            if state.directory.held(cursor).is_none() && state.named[cursor] == Named::FREE {
                taken.push(cursor);
            }
            cursor += 1;
        }
        if taken.is_empty() {
            return None;
        }
        let exhausted = taken.len() < absent.len();
        absent.truncate(taken.len());
        let errors = self.read_rows(&self.store, &absent, &taken, Want::undated(0.));
        for ((row, slot), error) in absent.iter().zip(&taken).zip(errors) {
            if error.is_none() {
                state.directory.hold(*row, *slot, false);
                state.served.clear(*slot);
                state.named[*slot] = Named::FREE;
            }
        }
        self.publish(state).expect("the stored table's directory is written in place");
        (!exhausted && end < limit).then_some((end, cursor))
    }

    /// Hold every row `rows` names per batch slot for step `step` (0 before
    /// the first step): rows a slot holds are named; the others are read
    /// into free slots and published. `served`: steps named the rows. The
    /// rows that could not be read are not published, and fail the batch
    /// slots that named them (`Ok(Some)`); a failure that is no row's fails
    /// the step (`Err`). Beside it, the rows it read. A step naming a row a
    /// prefetch holds takes the hold over: the row is held until it read it.
    fn bring<'a>(
        &'a self,
        mut state: std::sync::MutexGuard<'a, State>,
        step: u64,
        rows: &[Vec<u64>],
        served: bool,
    ) -> Result<(std::sync::MutexGuard<'a, State>, Option<StepFailure>, u64), String> {
        // Each row once, with the batch slots that name it.
        let mut naming = BTreeMap::<u64, Vec<usize>>::new();
        for (slot, rows) in rows.iter().enumerate() {
            for row in rows {
                naming.entry(*row).or_default().push(slot);
            }
        }
        let mut failed = BTreeSet::new();
        let mut errors = Vec::new();
        naming.retain(|row, slots| {
            let inside = *row < self.rows;
            if !inside {
                failed.extend(slots.iter().copied());
                errors.push(format!("table row {row} is outside the table's {} rows", self.rows));
            }
            inside
        });
        if naming.len() > self.store.held() {
            return Err("a step names more rows than the table has slots".into());
        }
        let mut absent = Vec::new();
        for row in naming.keys().copied() {
            match state.directory.use_slot(row) {
                Some(slot) => {
                    if state.named[slot as usize].is_held() {
                        state.holds.remove(&row);
                    }
                    state.named[slot as usize] = Named::by(step);
                    state.served.or_assign(slot as usize, served);
                }
                None => absent.push(row),
            }
        }
        // A free slot for each absent row.
        let mut taken = Vec::with_capacity(absent.len());
        // For `step > 0`, taken slots are immediately tagged `Named::by(step)`,
        // so `named[slot].is_step(step)` protects them without an extra bitset.
        // Only `step == 0` (`seed`, where `Named::by(0) == Named::FREE`) needs one.
        let mut claimed = (step == 0 && !absent.is_empty()).then(|| BitSet::new(state.named.len()));
        let mut read_now = self
            .read
            .current()
            .map_err(|error| format!("the stored table's reads: {error}"))?;
        // Once a full sweep finds no unheld free slot at `read_now`, later rows
        // skip straight to reclaiming `Named::HELD` instead of repeating O(active)
        // scans per absent row. Reset if `read_now` advances.
        let mut unheld_exhausted = false;
        for _ in &absent {
            let slot = loop {
                let State {
                    named,
                    directory,
                    holds,
                    ..
                } = &mut *state;
                let (read, held) = (&self.read, &self.store);
                // A slot is kept while a step that names its row may still
                // read it: this step, or one whose read is not done, or not
                // known to be (the device cannot say, which fails the step).
                // A slot of a record not held is skipped in O(1) per record.
                if !unheld_exhausted {
                    let skip = |slot: usize| held.unbacked_skip(slot);
                    let kept = |slot: usize| {
                        claimed.as_ref().is_some_and(|c| c.get(slot))
                            || named[slot].is_step(step)
                            || !named[slot].free_at(read, read_now)
                    };
                    if let Some((slot, _)) = directory.free_skipping(skip, kept) {
                        break slot;
                    }
                    // Refresh `read_now` once before evicting `Named::HELD` in case
                    // the device completed earlier reads during the sweep.
                    let latest = read
                        .current()
                        .map_err(|error| format!("the stored table's reads: {error}"))?;
                    if latest != read_now {
                        read_now = latest;
                        continue;
                    }
                    unheld_exhausted = true;
                }
                // Speculative prefetch holds (`Named::HELD`) are never read by
                // an in-flight device step and must never starve a real step
                // (for example after a table shrink reduces held slots).
                let skip = |slot: usize| held.unbacked_skip(slot);
                let kept_live = |slot: usize| {
                    claimed.as_ref().is_some_and(|c| c.get(slot))
                        || named[slot].is_step(step)
                        || (!named[slot].is_held() && !named[slot].free_at(read, read_now))
                };
                if let Some((slot, evicted_row)) = directory.free_skipping(skip, kept_live) {
                    if let Some(row) = evicted_row {
                        holds.remove(&row);
                    }
                    break slot;
                }
                let latest = read
                    .current()
                    .map_err(|error| format!("the stored table's reads: {error}"))?;
                if latest != read_now {
                    read_now = latest;
                    unheld_exhausted = false;
                    continue;
                }
                // Every remaining slot holds a row a step still reads: wait for
                // the oldest such read.
                let oldest = state.named
                    .iter()
                    .filter_map(|named| named.step().filter(|&n| n != step))
                    .min()
                    .ok_or("a step names more rows than the table has slots")?;
                drop(state);
                let waited = self.read.wait(oldest, SLOT_WAIT).map_err(|error| format!("the stored table's reads: {error}"))?;
                if let Some(reason) = self.aborted.get() {
                    return Err(format!("the stored table was aborted: {reason}"));
                }
                state = self.state.lock().expect("stored table lock");
                if !waited {
                    return Err("no slot of the stored table came free".into());
                }
                read_now = self
                    .read
                    .current()
                    .map_err(|error| format!("the stored table's reads: {error}"))?;
                unheld_exhausted = false;
            };
            state.named[slot] = Named::by(step);
            if let Some(claimed) = &mut claimed {
                claimed.set(slot);
            }
            taken.push(slot);
        }
        // Read the absent rows into their slots, then publish those that
        // were read; a row that was not leaves its slot free.
        let unread = self.read_rows(&self.store, &absent, &taken, Want::now());
        for ((row, slot), error) in absent.iter().zip(&taken).zip(unread) {
            match error {
                None => {
                    state.directory.hold(*row, *slot, true);
                    state.served.set_to(*slot, served);
                }
                Some(error) => {
                    failed.extend(naming[row].iter().copied());
                    errors.push(format!("table row {row}: {error}"));
                }
            }
        }
        if state.directory.crowded() {
            // No step reads the directory while it is rebuilt: every step
            // before this one has read it, and this one and the ones after
            // it wait at their gates.
            if step > 1 {
                drop(state);
                let waited = self.read.wait(step - 1, SLOT_WAIT).map_err(|error| format!("the stored table's reads: {error}"))?;
                if let Some(reason) = self.aborted.get() {
                    return Err(format!("the stored table was aborted: {reason}"));
                }
                state = self.state.lock().expect("stored table lock");
                if !waited {
                    return Err("the stored table's directory could not be rebuilt".into());
                }
            }
            state.directory.rebuild();
        }
        self.publish(&mut state)?;
        let failure = (!failed.is_empty()).then(|| StepFailure {
            slots: FailedSlots::Only(failed),
            error: format!("stored table rows: {}", errors.join("; ")),
        });
        Ok((state, failure, absent.len() as u64))
    }

    /// Read `absent`'s rows as stored, a range of each of the table's row
    /// tensors per row, wanted as `want`, then assemble and convert each into
    /// its slot of `taken` in `slots`: per row, why it was not, if it was
    /// not.
    fn read_rows(&self, slots: &Slots, absent: &[u64], taken: &[usize], want: Want) -> Vec<Option<String>> {
        let mut unread = vec![None; absent.len()];
        if absent.is_empty() {
            return unread;
        }
        // Every range's bytes of every absent row, a buffer per range, read
        // as one request per range, all in flight together.
        let buffers = self
            .ranges
            .iter()
            .map(|range| Arc::new(seismic_io::Buffer::new(absent.len() * range.bytes)))
            .collect::<Vec<_>>();
        let mut requests = Vec::with_capacity(self.ranges.len());
        for (range, buffer) in self.ranges.iter().zip(&buffers) {
            let reads = absent
                .iter()
                .enumerate()
                .map(|(index, row)| Range {
                    offset: range.first + row * range.bytes as u64,
                    length: range.bytes,
                    into: buffer.clone(),
                    at: index * range.bytes,
                })
                .collect();
            // SAFETY: the reads are distinct rows of `buffer`, which nothing
            // reads until the request has ended.
            match unsafe { range.source.request(reads, want) } {
                Ok(request) => requests.push(request),
                Err(error) => unread.fill(Some(error.to_string())),
            }
        }
        for request in requests {
            match request.wait() {
                Ended::Read { failed } => {
                    for (index, error) in failed {
                        unread[index].get_or_insert_with(|| error.to_string());
                    }
                }
                Ended::Panicked(panic) => panic.resume(),
            }
        }
        // SAFETY: every request that read into the buffers has ended (one
        // not made read none).
        let read = buffers.iter().map(|buffer| unsafe { buffer.bytes() }).collect::<Vec<_>>();
        let mut converted = vec![0u8; self.slot_bytes];
        let single_raw = self.ranges.len() == 1 && self.descriptor.transforms.is_empty();
        let single_bytes = if single_raw { self.ranges[0].bytes } else { 0 };
        let mut pieces = Vec::with_capacity(self.ranges.len());
        for (index, slot) in taken.iter().enumerate() {
            if unread[index].is_some() {
                continue;
            }
            if single_raw {
                let stored = &read[0][index * single_bytes..][..single_bytes];
                self.convert(stored, &mut converted);
            } else {
                pieces.clear();
                for (range, bytes) in self.ranges.iter().zip(&read) {
                    pieces.push(&bytes[index * range.bytes..][..range.bytes]);
                }
                // `new` assembled a row of these ranges.
                let stored = crate::import_transforms::assemble_row(&self.descriptor, self.width, &pieces)
                    .expect("a row's ranges assemble into one row as stored");
                self.convert(&stored, &mut converted);
            }
            // SAFETY: the slot's previous row has been read by every step
            // that named it, and no queued step names the slot's new row
            // before its gate opens.
            let (rows, offset) = slots.row(*slot, self.slot_bytes);
            if let Err(error) = unsafe { rows.write_shared(offset, &converted) } {
                unread[index] = Some(error.to_string());
            }
        }
        unread
    }

    /// The slot row of the row `stored` as stored (`row_conversion`).
    fn convert(&self, stored: &[u8], slot: &mut [u8]) {
        // `stored` is an assembled row, the record of a matrix of one row
        // of `width` values as stored, and `slot` a buffer of `slot_bytes`,
        // one resident row: one piece of the conversion (`Shared::new`).
        self.conversion
            .piece(self.width as usize, 1, 0..1, stored, slot)
            .expect("a stored row is one piece of the conversion into a slot's row");
    }

    /// Evict `count` of the records held, those whose rows are worth least:
    /// fewest held for prefetches, then fewest steps named, then fewest
    /// rows, then the last (the clock fills slots first to last, so the last
    /// hold the least valuable). Their rows leave the directory, which is
    /// published, and then their slabs are freed: no row moves. Every step
    /// queued has read the table (`StoredTable::resize`). The store's
    /// refusal (`Ok(Err)`) leaves the records not yet freed held, empty.
    fn evict(&self, state: &mut State, count: usize) -> Result<Result<(), seismic::TensorError>, String> {
        let record_rows = self.store.record_rows();
        let mut ranked = self
            .store
            .records()
            .map(|record| {
                let slots = record * record_rows..(record + 1) * record_rows;
                let held = slots.clone().filter(|slot| state.named[*slot].is_held()).count();
                let served = slots.clone().filter(|slot| state.served.get(*slot)).count();
                let rows = slots.filter(|slot| state.directory.held(*slot).is_some()).count();
                ((held, served, rows, std::cmp::Reverse(record)), record)
            })
            .collect::<Vec<_>>();
        ranked.sort_unstable();
        let evicted = ranked[..count].iter().map(|(_, record)| *record).collect::<Vec<_>>();
        for &record in &evicted {
            for slot in record * record_rows..(record + 1) * record_rows {
                state.directory.release(slot);
                state.named[slot] = Named::FREE;
                state.served.clear(slot);
            }
        }
        // The rows the evicted records held are no longer held.
        let State { holds, directory, .. } = &mut *state;
        holds.retain(|row, _| directory.slot(*row).is_some());
        self.publish(state)?;
        if let Err(error) = self.store.store.free_slabs(&evicted) {
            return Ok(Err(error));
        }
        Ok(Ok(()))
    }

    /// Write the directory entries that changed.
    fn publish(&self, state: &mut State) -> Result<(), String> {
        for (first, bytes) in state.directory.take_changes() {
            // SAFETY: a change never moves the entry of a row a reading
            // step names (`SlotDirectory`); a rebuild waited for every
            // reader.
            unsafe {
                self.directory
                    .write_shared(first * self.fields * 4, &bytes)
            }
            .map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    /// Keep the rows of every slot a step named, here or when the table was
    /// last served.
    fn keep(&self, state: &State) {
        let Some(kept) = &self.kept else {
            return;
        };
        let mut rows = (0..state.named.len())
            .filter(|slot| state.served.get(*slot))
            .filter_map(|slot| state.directory.held(slot))
            .collect::<Vec<_>>();
        rows.sort_unstable();
        kept.write(&rows);
    }
}

/// `holder` holds `row` (once, however often it asks).
fn hold(holds: &mut HashMap<u64, Vec<u64>>, row: u64, holder: u64) {
    let holders = holds.entry(row).or_default();
    if !holders.contains(&holder) {
        holders.push(holder);
    }
}
