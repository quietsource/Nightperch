//! Family-neutral accepted sequence state and its history ownership. A row
//! or bank is held exactly as long as a claim of it lives: the store's arenas
//! and bank pool are the one record of what its state occupies. Owned
//! advances can cross a submission boundary; their callers reconcile only
//! after physical completion has been observed.
mod advance;
mod bank;
mod codec;
mod domain;
mod layout;
mod mesh;

pub use advance::{
    CodecConversionStep, OwnedAdvanceBindings, OwnedAdvanceResolution, OwnedChainAdvance,
    OwnedChainedAdvance, OwnedCodecAdvance, OwnedCodecBindings, OwnedStateAdvance,
    OwnedSuccessorAdvance, OwnedTailRelocation, TentativeAdvance,
};
pub use bank::{BankComponent, recurrent_bank_bytes};
pub use domain::{
    HistoryDomainId, HistoryDomainKind, HistoryDomainLayout, HistoryDomainPlan, HistoryReads,
    HistorySource, chained_window_state_bytes, produced_domain, slab_regions, state_bytes,
};
pub use mesh::{
    BLOCKED_NGRAM_TOKEN, MeshAdvanceResolution, MeshChainAdvance, MeshCheckpoint, MeshOwnedAdvance,
    MeshOwnedTailRelocation, MeshPlacement, MeshScratchBank, MeshSequenceState, MeshStateStore,
    MeshTransaction, RankPlacement,
};

pub use codec::{
    AFFINE_GROUP, AffineGeometry, Codec, CodecIdentity, CodecSpec, ComponentDescriptor,
    ComponentRole, HistoryEncoding, HistoryValue, KvCodec, LayerRef, LayoutError, PlaneDescriptor, PlaneName,
    VectorKind,
};
pub use layout::{
    HistoryGeometry, HistoryPages, MAX_HISTORY_SPANS, ModelStateLayout, SLAB_ROW_TILE, bank_regions, bank_slab_bytes, banks_per_slab, history_codec,
    history_geometry, history_pages, history_smallest_slabs, kv_codec_policy, recurrent_smallest_slab, smallest_slabs, window_pages,
};

use seismic::{DType, Device, Pool, SlabFill, SlabTensor, Tensor};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

/// Failures owned by the state store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Request(String),
    Tensor(seismic::TensorError),
    Layout(LayoutError),
    Capacity {
        required: u64,
        available_bytes: u64,
    },
    BanksExhausted {
        capacity: usize,
    },
    /// A step's rows need a slab its provisioning did not back: the step
    /// fits once it provisions.
    Unbacked,
    UnsupportedBankComponent(BankComponent),
    /// A caller whose launch format carries one history domain met a store
    /// with another number of them.
    HistoryDomains {
        count: usize,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Request(message) => f.write_str(message),
            Self::Tensor(error) => write!(f, "{error}"),
            Self::Layout(error) => write!(f, "{error}"),
            Self::Capacity {
                required,
                available_bytes,
            } => write!(
                f,
                "state capacity requires {required} bytes but {available_bytes} bytes are available"
            ),
            Self::BanksExhausted { capacity } => {
                write!(f, "all {capacity} recurrent banks have live claims")
            }
            Self::Unbacked => f.write_str("a step's rows need a slab its provisioning did not back"),
            Self::UnsupportedBankComponent(component) => {
                write!(f, "recurrent bank component {component:?} is not supported")
            }
            Self::HistoryDomains { count } => {
                write!(
                    f,
                    "the store has {count} history domains where one is required"
                )
            }
        }
    }
}

impl std::error::Error for Error {}

impl Error {
    /// Whether this refuses a step only until it provisions as usual: its
    /// rows' slabs are not backed, or every recurrent bank is claimed. Any
    /// other error is a fault.
    pub fn until_provisioned(&self) -> bool {
        matches!(
            self,
            Self::Unbacked | Self::BanksExhausted { .. } | Self::Capacity { .. }
        )
    }
}

impl From<&str> for Error {
    fn from(message: &str) -> Self {
        Self::Request(message.to_owned())
    }
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Request(message)
    }
}

impl From<seismic::TensorError> for Error {
    fn from(error: seismic::TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl From<LayoutError> for Error {
    fn from(error: LayoutError) -> Self {
        Self::Layout(error)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentSpec {
    pub shape: Vec<usize>,
    pub dtype: DType,
}
impl ComponentSpec {
    /// Physical bytes in one component of a recurrent state bank: a
    /// nonempty numeric tensor (floating state, or integer words such as the
    /// n-gram token window), whose zero bits are its zero seed.
    pub fn bytes(&self) -> Result<usize, String> {
        if self.shape.is_empty() || self.shape.contains(&0) || !self.dtype.is_numeric() {
            return Err("state components require nonempty numeric tensors".into());
        }
        self.shape
            .iter()
            .try_fold(self.dtype.bytes() as usize, |n, d| n.checked_mul(*d))
            .ok_or_else(|| "state component allocation overflow".into())
    }
}

/// One logical attention-history component view over its domain's slab
/// table. `plane_index` numbers the planes of every stored domain of the
/// store in order (the index into [`StateStore::history_planes`]);
/// `component_index` is the component within its domain. `base_row` is
/// always zero: the plane's rows are its domain's rows.
#[derive(Clone)]
pub struct PlaneBuffer {
    pub plane_index: usize,
    pub domain: HistoryDomainId,
    pub component_index: usize,
    pub layer: LayerRef,
    pub vector: VectorKind,
    pub name: PlaneName,
    pub row_bytes: usize,
    pub slab_rows: u32,
    pub base_row: usize,
    pub buffer: Tensor,
}

/// History rows of one store: address-ordered, coalesced free holes, and the
/// referenced rows as address-ordered runs with a reference count.
///
/// Rows are placed in pages of `page_rows`, a whole number per slab and per
/// domain capacity, so every page is complete. A history takes rows
/// only in place after its end within its last page, or as whole free pages
/// (pages without a referenced row), so every page it references is
/// complete except its first and last, and its spans stay within its
/// domain's span limit however requests interleave, fork or are reclaimed
/// (see [`history_geometry`]). The rows after a history's end in its last
/// page are never given to another history: its page holds a referenced
/// row. A history whose last page is partial but whose next row another
/// history took, or where another live history ends at the same row and may
/// take it first (sibling forks), relocates that page's rows before it grows
/// ([`OwnedTailRelocation`]). A history takes the free page that begins at
/// its end when there is one; otherwise, as a fresh history does, the middle
/// page of the largest run of free pages, leaving the pages before it for
/// the history that ends there (a run at row 0 has none and is taken from
/// its start).
///
/// Placement sees only admitted slabs. A slab backed for steps queued behind
/// the one provisioned waits in `reserve`, empty and outside the free rows,
/// until a step's own demand admits it ([`HistoryDomain::admission`]): every
/// step then places its rows exactly as it would had it been provisioned
/// alone, whether it runs chained or not.
///
/// A row is referenced once by every history ([`Claims`]) covering it, so a
/// prefix is shared by any number of sequences and checkpoints at row
/// granularity, and a row returns to the free holes only when its last
/// history drops it. Every history is registered, so placement sees every
/// live history's end ([`Arena::tail_blocked`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlabState {
    Admitted,
    Reserved,
}

struct Arena {
    slab_rows: usize,
    page_rows: usize,
    /// Backed slabs and whether each is admitted to placement or held in reserve.
    slabs: BTreeMap<usize, SlabState>,
    free: Vec<(usize, usize)>,
    runs: BTreeMap<usize, Run>,
    referenced: usize,
    entries: BTreeMap<u64, Entry>,
    /// Reference counts of live entries ending at each row address, so
    /// [`Self::tail_blocked`] runs in O(log N) without scanning every entry.
    live_ends: BTreeMap<usize, usize>,
    next_entry: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    count: usize,
    references: usize,
}

impl Arena {
    /// An arena whose first `rows` (whole pages) are backed.
    fn new(rows: usize, slab_rows: usize, page_rows: usize) -> Self {
        assert!(page_rows > 0 && slab_rows.is_multiple_of(page_rows) && rows.is_multiple_of(page_rows));
        let mut free = Vec::new();
        append_ranges(&mut free, [(0, rows)], slab_rows);
        Self {
            slab_rows,
            page_rows,
            slabs: (0..rows.div_ceil(slab_rows))
                .map(|slab| (slab, SlabState::Admitted))
                .collect(),
            free,
            runs: BTreeMap::new(),
            referenced: 0,
            entries: BTreeMap::new(),
            live_ends: BTreeMap::new(),
            next_entry: 0,
        }
    }

    fn is_backed(&self, slab: usize) -> bool {
        self.slabs.contains_key(&slab)
    }

    fn is_admitted(&self, slab: usize) -> bool {
        self.slabs.get(&slab) == Some(&SlabState::Admitted)
    }

    fn backed_slabs(&self) -> BTreeSet<usize> {
        self.slabs.keys().copied().collect()
    }

    fn reserved_slabs(&self) -> impl Iterator<Item = usize> + '_ {
        self.slabs
            .iter()
            .filter_map(|(&slab, &state)| (state == SlabState::Reserved).then_some(slab))
    }

    fn admit_all_reserved(&mut self, logical_rows: usize) {
        let reserved: Vec<usize> = self.reserved_slabs().collect();
        for slab in reserved {
            self.admit_slab(slab, logical_rows);
        }
    }

    fn add_live_end(&mut self, end: Option<usize>) {
        if let Some(end) = end {
            *self.live_ends.entry(end).or_insert(0) += 1;
        }
    }

    fn remove_live_end(&mut self, end: Option<usize>) {
        if let Some(end) = end {
            let count = self
                .live_ends
                .get_mut(&end)
                .expect("invariant violated: live history end missing from live_ends");
            *count -= 1;
            if *count == 0 {
                self.live_ends.remove(&end);
            }
        }
    }

    fn register(&mut self, ranges: Vec<(usize, usize)>, live: bool) -> u64 {
        let id = self.next_entry;
        self.next_entry += 1;
        let mut joined = Vec::with_capacity(ranges.len());
        append_ranges(&mut joined, ranges, self.slab_rows);
        let entry = Entry {
            ranges: joined,
            live,
        };
        if live {
            self.add_live_end(entry.end());
        }
        self.entries.insert(id, entry);
        id
    }

    fn set_entry_live(&mut self, id: u64, live: bool) {
        let entry = self.entries.get_mut(&id).expect("registered history");
        if entry.live == live {
            return;
        }
        let end = entry.end();
        entry.live = live;
        if live {
            self.add_live_end(end);
        } else {
            self.remove_live_end(end);
        }
    }

    fn remove_entry(&mut self, id: u64) -> Option<Entry> {
        let entry = self.entries.remove(&id)?;
        if entry.live {
            self.remove_live_end(entry.end());
        }
        Some(entry)
    }

    fn mutate_entry_ranges<T>(
        &mut self,
        id: u64,
        mutate: impl FnOnce(&mut Vec<(usize, usize)>, usize) -> T,
    ) -> T {
        let slab_rows = self.slab_rows;
        let entry = self.entries.get_mut(&id).expect("registered history");
        let live = entry.live;
        let old_end = entry.end();
        let result = mutate(&mut entry.ranges, slab_rows);
        let new_end = entry.end();
        if live && old_end != new_end {
            self.remove_live_end(old_end);
            self.add_live_end(new_end);
        }
        result
    }

    /// One past the last row of the page holding `row`.
    fn page_end(&self, row: usize) -> usize {
        row / self.page_rows * self.page_rows + self.page_rows
    }

    /// Number of free pages (pages without a referenced row). A page lies
    /// within one slab, so within one hole.
    fn free_page_count(&self) -> usize {
        let mut count = 0;
        for &(start, len) in &self.free {
            let end = start + len;
            let first = start.next_multiple_of(self.page_rows);
            if first < end {
                count += (end - first) / self.page_rows;
            }
        }
        count
    }

    /// Number of free pages lying in `slab`.
    fn free_pages_in_slab(&self, slab: usize) -> usize {
        let slab_start = slab * self.slab_rows;
        let slab_end = slab_start + self.slab_rows;
        let first_hole = self.free.partition_point(|&(start, _)| start < slab_start);
        let mut count = 0;
        for &(start, len) in &self.free[first_hole..] {
            if start >= slab_end {
                break;
            }
            let end = start + len;
            let first = start.next_multiple_of(self.page_rows);
            if first < end {
                count += (end - first) / self.page_rows;
            }
        }
        count
    }

    /// Rows a fresh history can take: the rows of every free page.
    fn available(&self) -> usize {
        self.free_page_count() * self.page_rows
    }

    /// `(hole, start, count)` of rows a history ending at `end` can take in
    /// place within its last page, or `None` if it has no partial last page or
    /// those rows are not free.
    fn in_place_hole(&self, end: Option<usize>) -> Option<(usize, usize, usize)> {
        let end = end.filter(|end| end % self.page_rows != 0)?;
        let hole = self
            .free
            .binary_search_by_key(&end, |&(start, _)| start)
            .ok()?;
        let (start, count) = self.free[hole];
        let rest = self.page_end(start) - start;
        (count >= rest).then_some((hole, start, rest))
    }

    /// Rows a history ending at `end` can take in place: the free rows that
    /// begin at its end, up to the end of its last page.
    fn in_place(&self, end: Option<usize>) -> usize {
        self.in_place_hole(end).map_or(0, |(_, _, count)| count)
    }

    /// Whether a history ending at `end` has a partial last page whose next
    /// row another history took.
    fn tail_taken(&self, end: Option<usize>) -> bool {
        end.is_some_and(|end| {
            end % self.page_rows != 0
                && end < self.page_end(end - 1)
                && self.in_place(Some(end)) == 0
        })
    }

    /// Whether rows growing at `tail` must first relocate their history's
    /// last page: the page has rows after its end, but another history took
    /// the next one, or another live history ends at the same row and may
    /// take it first (sibling forks of one state, which a launch can grow
    /// together).
    fn tail_blocked(&self, tail: Tail) -> bool {
        let Tail::Extending { end, history } = tail else {
            return false;
        };
        if end % self.page_rows == 0 {
            return false;
        }
        if self.tail_taken(Some(end)) {
            return true;
        }
        let total = self.live_ends.get(&end).copied().unwrap_or(0);
        let self_counts = self
            .entries
            .get(&history)
            .is_some_and(|entry| entry.live && entry.end() == Some(end));
        total > usize::from(self_counts)
    }

    /// Rows a history ending at `end` can take (see [`Arena::claim`]).
    fn claimable(&self, end: Option<usize>) -> usize {
        self.in_place(end) + self.available()
    }

    /// The `(hole, start)` of the free page a history ending at `end` takes
    /// next (see the placement rule above). Every maximal contiguous run of
    /// free pages within one slab lies inside a single coalesced hole in
    /// `self.free`.
    fn next_page(&self, end: Option<usize>) -> (usize, usize) {
        if let Some(end) = end.filter(|end| end % self.page_rows == 0) {
            let idx = self.free.partition_point(|&(start, _)| start <= end);
            if idx > 0 {
                let hole = idx - 1;
                let (start, count) = self.free[hole];
                if end + self.page_rows <= start + count {
                    return (hole, end);
                }
            }
        }
        let mut largest: Option<(usize, usize, usize)> = None;
        for (hole, &(start, len)) in self.free.iter().enumerate() {
            let end = start + len;
            let first = start.next_multiple_of(self.page_rows);
            if first >= end {
                continue;
            }
            let pages = (end - first) / self.page_rows;
            if pages > 0 && largest.is_none_or(|(_, _, count)| pages > count) {
                largest = Some((hole, first, pages));
            }
        }
        let (hole, first, count) = largest.expect("claimed rows never exceed the available rows");
        let start = if first == 0 {
            0
        } else {
            first + ((count - 1) / 2) * self.page_rows
        };
        (hole, start)
    }

    /// Claim `count` rows, in logical order, for a history whose end is row
    /// `after`: in place after its end within its last page, then whole free
    /// pages. The caller has checked that its tail is not blocked and that
    /// `count <= self.claimable(after)`.
    fn claim(&mut self, after: Option<usize>, count: usize) -> Vec<(usize, usize)> {
        debug_assert!(!self.tail_taken(after));
        let mut claimed = Vec::new();
        let mut remaining = count;
        let mut end = after;
        while remaining > 0 {
            let (hole, start, taken) = self.in_place_hole(end).unwrap_or_else(|| {
                let (hole, start) = self.next_page(end);
                (hole, start, self.page_rows)
            });
            debug_assert!(
                self.free[hole].0 <= start && start < self.free[hole].0 + self.free[hole].1
            );
            let piece = self.take(hole, start - self.free[hole].0, taken.min(remaining));
            claimed.push(piece);
            end = Some(piece.0 + piece.1);
            remaining -= piece.1;
        }
        claimed
    }

    /// Insert a free hole lying within a single slab into `self.free`, merging
    /// in place with adjacent holes in the same slab.
    fn insert_free(&mut self, start: usize, count: usize) {
        if count == 0 {
            return;
        }
        let pos = self.free.partition_point(|&(hole, _)| hole < start);
        let slab = start / self.slab_rows;
        let merge_prev = pos > 0 && {
            let (prev_start, prev_count) = self.free[pos - 1];
            prev_start + prev_count == start && prev_start / self.slab_rows == slab
        };
        let merge_next = pos < self.free.len() && {
            let (next_start, _) = self.free[pos];
            start + count == next_start && next_start / self.slab_rows == slab
        };
        match (merge_prev, merge_next) {
            (true, true) => {
                let next_count = self.free.remove(pos).1;
                self.free[pos - 1].1 += count + next_count;
            }
            (true, false) => {
                self.free[pos - 1].1 += count;
            }
            (false, true) => {
                let (_, next_count) = self.free[pos];
                self.free[pos] = (start, count + next_count);
            }
            (false, false) => {
                self.free.insert(pos, (start, count));
            }
        }
    }

    /// Back `slab`, held in reserve until a demand admits it.
    fn back_slab(&mut self, slab: usize) {
        assert!(self.slabs.insert(slab, SlabState::Reserved).is_none());
    }

    /// Back `slab` and admit it at once, as a step provisioned alone does.
    fn back_admitted(&mut self, slab: usize, logical_rows: usize) {
        self.back_slab(slab);
        self.admit_slab(slab, logical_rows);
    }

    /// Admit a reserved slab to placement: its rows (within `logical_rows`)
    /// join the free rows.
    fn admit_slab(&mut self, slab: usize, logical_rows: usize) {
        let state = self.slabs.get_mut(&slab).expect("admitted slab must be backed");
        assert_eq!(*state, SlabState::Reserved);
        *state = SlabState::Admitted;
        let start = slab * self.slab_rows;
        let end = (start + self.slab_rows).min(logical_rows);
        self.insert_free(start, end - start);
    }

    /// Return an admitted slab without referenced rows to reserve. A slab
    /// another history took rows of since stays admitted.
    fn withdraw_slab(&mut self, slab: usize) {
        if !self.empty_slab(slab) {
            return;
        }
        let start = slab * self.slab_rows;
        let end = start + self.slab_rows;
        self.free.retain(|&(row, _)| row < start || row >= end);
        let state = self.slabs.get_mut(&slab).expect("withdrawn slab must be backed");
        assert_eq!(*state, SlabState::Admitted);
        *state = SlabState::Reserved;
    }

    fn empty_slab(&self, slab: usize) -> bool {
        let start = slab * self.slab_rows;
        self.runs.range(start..start + self.slab_rows).next().is_none()
    }

    fn unback_empty_slab(&mut self, slab: usize) {
        let start = slab * self.slab_rows;
        let end = start + self.slab_rows;
        assert!(self.empty_slab(slab));
        assert!(self.slabs.remove(&slab).is_some());
        self.free.retain(|&(row, _)| row < start || row >= end);
    }

    /// Remove `count` rows at `offset` within hole `hole`, keeping the free
    /// list address-ordered, and reference them once.
    fn take(&mut self, hole: usize, offset: usize, count: usize) -> (usize, usize) {
        let (start, size) = self.free[hole];
        let before = (offset > 0).then_some((start, offset));
        let after =
            (offset + count < size).then(|| (start + offset + count, size - offset - count));
        self.free
            .splice(hole..=hole, before.into_iter().chain(after));
        let start = start + offset;
        self.runs.insert(
            start,
            Run {
                count,
                references: 1,
            },
        );
        self.referenced += count;
        self.coalesce(start, start + count);
        (start, count)
    }

    /// Make `row` a run boundary if it lies strictly inside a run.
    fn boundary(&mut self, row: usize) {
        let Some((&start, &run)) = self.runs.range(..row).next_back() else {
            return;
        };
        if start + run.count > row {
            self.runs.insert(
                start,
                Run {
                    count: row - start,
                    references: run.references,
                },
            );
            self.runs.insert(
                row,
                Run {
                    count: start + run.count - row,
                    references: run.references,
                },
            );
        }
    }

    /// Add one reference to every row of a referenced range.
    fn retain(&mut self, start: usize, count: usize) {
        let end = start + count;
        self.boundary(start);
        self.boundary(end);
        let mut covered = 0;
        for (_, run) in self.runs.range_mut(start..end) {
            run.references += 1;
            covered += run.count;
        }
        debug_assert_eq!(covered, count, "a claim covers only referenced rows");
        self.coalesce(start, end);
    }

    /// Remove one reference from every row of a range; rows left without a
    /// reference return to the free holes.
    fn release(&mut self, start: usize, count: usize) {
        let end = start + count;
        self.boundary(start);
        self.boundary(end);
        let starts = self
            .runs
            .range(start..end)
            .map(|(&row, _)| row)
            .collect::<Vec<_>>();
        for row in starts {
            let run = self.runs.get_mut(&row).expect("run listed above");
            run.references -= 1;
            if run.references == 0 {
                let count = run.count;
                self.runs.remove(&row);
                self.referenced -= count;
                self.insert_free(row, count);
            }
        }
        self.coalesce(start, end);
    }

    /// Merge adjacent runs with equal reference counts around `[start, end)`
    /// so the run map stays proportional to sharing boundaries.
    fn coalesce(&mut self, start: usize, end: usize) {
        let first = self
            .runs
            .range(..start)
            .next_back()
            .map_or(start, |(&row, _)| row);
        let rows = self
            .runs
            .range(first..=end)
            .map(|(&row, _)| row)
            .collect::<Vec<_>>();
        let mut current: Option<usize> = None;
        for row in rows {
            let run = self.runs[&row];
            if let Some(previous) = current {
                let before = self.runs[&previous];
                if previous + before.count == row
                    && previous / self.slab_rows == row / self.slab_rows
                    && before.references == run.references
                {
                    self.runs.remove(&row);
                    self.runs.get_mut(&previous).expect("previous run").count += run.count;
                    continue;
                }
            }
            current = Some(row);
        }
    }

}

/// One registered history: address ranges in logical order (physically
/// adjacent ranges joined). `live` marks the history of a sequence, which can
/// still grow; checkpoints and tentative rows are frozen.
#[derive(Debug, PartialEq, Eq)]
struct Entry {
    ranges: Vec<(usize, usize)>,
    live: bool,
}

impl Entry {
    fn rows(&self) -> usize {
        self.ranges.iter().map(|(_, count)| count).sum()
    }

    fn end(&self) -> Option<usize> {
        self.ranges.last().map(|(start, count)| start + count)
    }
}

/// Append `ranges` to `into`, joining physically adjacent ranges.
fn append_ranges(
    into: &mut Vec<(usize, usize)>,
    ranges: impl IntoIterator<Item = (usize, usize)>,
    slab_rows: usize,
) {
    for (start, count) in ranges {
        let mut at = start;
        let mut remaining = count;
        while remaining > 0 {
            let taken = remaining.min(slab_rows - at % slab_rows);
            match into.last_mut() {
                Some((last, rows))
                    if *last + *rows == at && *last / slab_rows == at / slab_rows =>
                {
                    *rows += taken
                }
                _ => into.push((at, taken)),
            }
            at += taken;
            remaining -= taken;
        }
    }
}

/// The rows `histories` fresh histories of `rows` rows each hold in an empty
/// domain of `geometry`, each filled whole before the next begins, as a
/// store fills requests that arrive together: per history, its `(start,
/// count)` ranges in logical order. Slabs are backed as the store backs
/// them, the lowest unbacked while the free pages are short, and every row
/// is placed by the store's own rule ([`Arena::claim`]): a history keeps
/// to itself, away from the others.
pub fn fresh_history_ranges(
    geometry: HistoryGeometry,
    histories: usize,
    rows: usize,
) -> Vec<Vec<(usize, usize)>> {
    let mut arena = Arena::new(0, geometry.slab_rows, geometry.page_rows);
    let pages = rows.div_ceil(geometry.page_rows);
    (0..histories)
        .map(|_| {
            while arena.free_page_count() < pages {
                arena.back_admitted(arena.slabs.len(), usize::MAX);
            }
            let mut ranges = Vec::new();
            append_ranges(&mut ranges, arena.claim(None, rows), geometry.slab_rows);
            ranges
        })
        .collect()
}

/// Where rows grow in one domain: either a new history with no predecessor
/// row, or extending a live history after its last row `end` (which never
/// contends with itself for its next row in [`Arena::tail_blocked`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tail {
    /// The rows of a new history (or an empty history with no rows yet).
    New,
    /// Growing after `end`, belonging to live history `history`.
    Extending { end: usize, history: u64 },
}

impl Tail {
    fn end(self) -> Option<usize> {
        match self {
            Self::New => None,
            Self::Extending { end, .. } => Some(end),
        }
    }
}

/// A history's claims: one reference on each row of its ranges, registered in
/// the arena, so the arena knows every history's ranges and end.
/// Cloning adds a reference to every row, dropping removes one; appending and
/// splitting move references without touching the arena's counts.
struct Claims {
    arena: Rc<RefCell<Arena>>,
    id: u64,
}

impl Claims {
    /// Take ownership of rows already referenced once for this history.
    fn new(arena: &Rc<RefCell<Arena>>, ranges: Vec<(usize, usize)>) -> Self {
        let id = arena.borrow_mut().register(ranges, false);
        Self {
            arena: arena.clone(),
            id,
        }
    }

    fn entry<T>(&self, read: impl FnOnce(&Entry) -> T) -> T {
        read(&self.arena.borrow().entries[&self.id])
    }

    fn ranges(&self) -> Vec<(usize, usize)> {
        self.entry(|entry| entry.ranges.clone())
    }

    fn rows(&self) -> usize {
        self.entry(Entry::rows)
    }

    fn is_empty(&self) -> bool {
        self.entry(|entry| entry.ranges.is_empty())
    }

    fn end(&self) -> Option<usize> {
        self.entry(Entry::end)
    }

    /// Where this history grows: after its last row, or as a new history if empty.
    fn tail(&self) -> Tail {
        match self.end() {
            Some(end) => Tail::Extending {
                end,
                history: self.id,
            },
            None => Tail::New,
        }
    }

    fn set_live(&self, live: bool) {
        self.arena.borrow_mut().set_entry_live(self.id, live);
    }

    /// Unregister without releasing: the caller takes the references.
    fn into_ranges(self) -> Vec<(usize, usize)> {
        let entry = self
            .arena
            .borrow_mut()
            .remove_entry(self.id)
            .expect("registered history");
        entry.ranges
    }

    /// Move `next`'s rows (logically following this history's) onto its end.
    fn append(&mut self, next: Claims) {
        debug_assert!(Rc::ptr_eq(&self.arena, &next.arena));
        let ranges = next.into_ranges();
        self.arena
            .borrow_mut()
            .mutate_entry_ranges(self.id, |entry_ranges, slab_rows| {
                append_ranges(entry_ranges, ranges, slab_rows);
            });
    }

    /// Keep the first `keep` rows; return the remainder as a frozen history.
    fn split_off(&mut self, keep: usize) -> Claims {
        let tail = self
            .arena
            .borrow_mut()
            .mutate_entry_ranges(self.id, |entry_ranges, _| {
                let (head, tail) = split_ranges(entry_ranges, keep);
                *entry_ranges = head;
                tail
            });
        Claims::new(&self.arena, tail)
    }

    /// Release the first `rows` rows.
    fn drop_front(&mut self, rows: usize) {
        let head = self
            .arena
            .borrow_mut()
            .mutate_entry_ranges(self.id, |entry_ranges, _| {
                let (head, tail) = split_ranges(entry_ranges, rows);
                *entry_ranges = tail;
                head
            });
        drop(Claims::new(&self.arena, head));
    }
}

/// The first `keep` rows of `ranges` and the remainder.
#[allow(clippy::type_complexity)]
fn split_ranges(
    ranges: &[(usize, usize)],
    keep: usize,
) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let mut remaining = keep;
    let (mut head, mut tail) = (Vec::new(), Vec::new());
    for &(start, count) in ranges {
        if remaining >= count {
            remaining -= count;
            head.push((start, count));
        } else if remaining == 0 {
            tail.push((start, count));
        } else {
            head.push((start, remaining));
            tail.push((start + remaining, count - remaining));
            remaining = 0;
        }
    }
    (head, tail)
}

impl Clone for Claims {
    /// A frozen history referencing the same rows.
    fn clone(&self) -> Self {
        let mut arena = self.arena.borrow_mut();
        let ranges = arena.entries[&self.id].ranges.clone();
        for &(start, count) in &ranges {
            arena.retain(start, count);
        }
        let id = arena.register(ranges, false);
        Self {
            arena: self.arena.clone(),
            id,
        }
    }
}

impl Drop for Claims {
    fn drop(&mut self) {
        let mut arena = self.arena.borrow_mut();
        if let Some(entry) = arena.remove_entry(self.id) {
            for (start, count) in entry.ranges {
                arena.release(start, count);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankCapacity {
    pub active: usize,
    pub in_flight: usize,
    pub retained: usize,
}

impl BankCapacity {
    /// This capacity, refused where it has no active or in-flight request.
    pub fn validated(self) -> Result<Self, Error> {
        if self.active == 0 || self.in_flight == 0 {
            return Err(Error::Request(
                "bank pool requires positive active and in-flight capacity".into(),
            ));
        }
        Ok(self)
    }

    pub fn total(self) -> Result<usize, Error> {
        let this = self.validated()?;
        this.active
            .checked_add(this.in_flight)
            .and_then(|value| value.checked_add(this.retained))
            .ok_or_else(|| Error::Request("bank pool capacity overflow".into()))
    }

    /// The banks a store commits at construction: the pristine seed a first
    /// request starts from plus the successor banks one request holds in
    /// flight (`in_flight` is the requests' successors in all), so its first
    /// step of any kind grows no slab and the load's startup charge holds
    /// everything its warm-up forward and first prefill allocate. Further
    /// requests' banks grow the store by slabs the in-process guarantee covers.
    pub fn startup_banks(self) -> Result<usize, Error> {
        let this = self.validated()?;
        Ok(1 + this.in_flight.div_ceil(this.active))
    }

    /// Writable banks plus one permanently pristine seed for new sequences.
    pub fn storage_total(self) -> Result<usize, Error> {
        self.total()?
            .checked_add(1)
            .ok_or_else(|| Error::Request("zero seed bank count overflow".into()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateAllocationTrace {
    pub context_capacity: usize,
    pub history: Vec<HistoryDomainTrace>,
    pub bank_capacity: BankCapacity,
    pub recurrent_bank_bytes: u64,
    pub zero_seed_bytes: u64,
    pub recurrent_pool_bytes: u64,
}

/// One stored history domain as allocated: `capacity` reserved rows of
/// `row_bytes`, its slab and page rows, and its span limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryDomainTrace {
    pub kind: HistoryDomainKind,
    pub capacity: usize,
    pub row_bytes: u64,
    pub bytes: u64,
    pub slab_rows: usize,
    pub page_rows: usize,
    pub span_limit: usize,
}

/// The permanently pristine bank every new sequence starts from. It is never
/// on the free list, so no advance can name it as its successor.
pub const ZERO_SEED_BANK: usize = 0;

struct BankPoolInner {
    /// The writable banks the store holds at most.
    capacity: usize,
    /// One past the highest committed slot.
    committed: Cell<usize>,
    /// The claimed slots, the zero seed's among them for the store's life.
    claimed: RefCell<BTreeSet<usize>>,
    /// Committed slots whose slab is released.
    unavailable: RefCell<BTreeSet<usize>>,
}

/// A claim on one row of every recurrent component: its slot, fixed for the
/// claim's life, since no bank moves.
struct BankClaim {
    pool: Rc<BankPoolInner>,
    slot: usize,
}

impl Drop for BankClaim {
    fn drop(&mut self) {
        if self.slot != ZERO_SEED_BANK {
            assert!(self.pool.claimed.borrow_mut().remove(&self.slot), "a live bank's slot is claimed");
        }
    }
}

#[derive(Clone)]
struct BankHandle(Rc<BankClaim>);

impl BankHandle {
    fn index(&self) -> usize {
        self.0.slot
    }
}

/// The store's bank slots and their claims. The zero seed is permanently
/// claimed; writable slots are acquired lowest first.
struct BankPool {
    inner: Rc<BankPoolInner>,
}

impl BankPool {
    fn new(capacity: BankCapacity, committed: usize) -> Result<(Self, BankHandle), Error> {
        assert!(committed > ZERO_SEED_BANK, "a store commits its zero seed's slot");
        let inner = Rc::new(BankPoolInner {
            capacity: capacity.total()?,
            committed: Cell::new(committed),
            claimed: RefCell::new(BTreeSet::from([ZERO_SEED_BANK])),
            unavailable: RefCell::new(BTreeSet::new()),
        });
        let seed = BankHandle(Rc::new(BankClaim {
            pool: inner.clone(),
            slot: ZERO_SEED_BANK,
        }));
        Ok((Self { inner }, seed))
    }

    fn acquire(&self) -> Result<BankHandle, Error> {
        let slot = {
            let claimed = self.inner.claimed.borrow();
            let unavailable = self.inner.unavailable.borrow();
            (1..self.committed())
                .find(|slot| !claimed.contains(slot) && !unavailable.contains(slot))
                .ok_or(Error::BanksExhausted {
                    capacity: self.inner.capacity,
                })?
        };
        self.inner.claimed.borrow_mut().insert(slot);
        Ok(BankHandle(Rc::new(BankClaim {
            pool: self.inner.clone(),
            slot,
        })))
    }

    fn committed(&self) -> usize {
        self.inner.committed.get()
    }

    /// The claimed slots, the zero seed's among them.
    fn claimed(&self) -> BTreeSet<usize> {
        self.inner.claimed.borrow().clone()
    }

    fn available(&self) -> usize {
        self.committed() - self.inner.claimed.borrow().len() - self.inner.unavailable.borrow().len()
    }

    fn resize(&self, from: usize, to: usize) {
        assert_eq!(self.committed(), from);
        assert!(
            self.inner.claimed.borrow().iter().all(|&slot| slot < to),
            "a resize keeps every claimed slot"
        );
        self.inner.committed.set(to);
        self.inner
            .unavailable
            .borrow_mut()
            .retain(|&slot| slot < to);
    }

    fn mark_slab_unavailable(&self, start: usize, end: usize) {
        assert!(
            self.inner
                .claimed
                .borrow()
                .iter()
                .all(|&slot| slot < start || slot >= end),
            "a released bank slab holds no claimed bank"
        );
        self.inner.unavailable.borrow_mut().extend(start..end);
    }

    fn mark_slab_available(&self, start: usize, end: usize) {
        let mut unavailable = self.inner.unavailable.borrow_mut();
        for slot in start..end {
            unavailable.remove(&slot);
        }
    }
}

mod backing {
    use super::{Error, PlaneBuffer};
    use seismic::{SlabTensor, Tensor};
    use std::rc::Rc;

    /// One stored domain's history slab tensor and one past its highest backed
    /// row.
    pub(super) struct HistorySlabs {
        pub(super) slabs: SlabTensor,
        pub(super) rows: usize,
    }

    /// All stored history domains' slab tensors paired with their cached
    /// logical plane views. Every slab mutation goes through [`Self::mutate_domain`],
    /// invalidating cached views by construction.
    pub(super) struct HistoryBacking {
        slabs: Vec<HistorySlabs>,
        views: Option<Vec<PlaneBuffer>>,
    }

    impl HistoryBacking {
        pub(super) fn slabs(&self) -> &[HistorySlabs] {
            &self.slabs
        }

        pub(super) fn mutate_domain<T>(
            &mut self,
            index: usize,
            f: impl FnOnce(&mut HistorySlabs) -> T,
        ) -> T {
            self.views = None;
            f(&mut self.slabs[index])
        }

        pub(super) fn views_or_build(
            &mut self,
            build: impl FnOnce(&[HistorySlabs]) -> Result<Vec<PlaneBuffer>, Error>,
        ) -> Result<Vec<PlaneBuffer>, Error> {
            if let Some(views) = &self.views {
                return Ok(views.clone());
            }
            if self.slabs.iter().all(|history| history.rows == 0) {
                return Ok(Vec::new());
            }
            let views = build(&self.slabs)?;
            self.views = Some(views.clone());
            Ok(views)
        }
    }

    /// Recurrent bank slab tensor, its committed bank extent, and its cached
    /// logical arena views. Exists only when the store has recurrent
    /// components, so `banks` cannot exist without `slabs`, and every slab
    /// mutation goes through [`Self::mutate_slabs`], invalidating cached views
    /// by construction.
    pub(super) struct RecurrentBacking {
        slabs: SlabTensor,
        banks: usize,
        views: Option<Rc<[Tensor]>>,
    }

    impl RecurrentBacking {
        pub(super) fn new(slabs: SlabTensor, banks: usize) -> Self {
            Self {
                slabs,
                banks,
                views: None,
            }
        }

        pub(super) fn slabs(&self) -> &SlabTensor {
            &self.slabs
        }

        pub(super) fn banks(&self) -> usize {
            self.banks
        }

        pub(super) fn mutate_slabs<T>(
            &mut self,
            f: impl FnOnce(&mut SlabTensor, &mut usize) -> T,
        ) -> T {
            self.views = None;
            f(&mut self.slabs, &mut self.banks)
        }

        pub(super) fn views(&mut self, component_count: usize) -> Rc<[Tensor]> {
            if let Some(views) = &self.views {
                return views.clone();
            }
            let views: Rc<[Tensor]> = (0..component_count)
                .map(|index| self.slabs.logical_region(index).expect("backed recurrent slab"))
                .collect();
            self.views = Some(views.clone());
            views
        }
    }

    /// Slab-backed history rows (one slab tensor per stored domain) and
    /// recurrent banks, unified with their cached logical views. Graphs are
    /// sealed over the logical shapes; only backed rows and banks are handed
    /// out.
    pub(super) struct StoreBacking {
        pub(super) history: HistoryBacking,
        pub(super) recurrent: Option<RecurrentBacking>,
    }

    impl StoreBacking {
        pub(super) fn new(
            history: Vec<HistorySlabs>,
            recurrent: Option<RecurrentBacking>,
        ) -> Self {
            Self {
                history: HistoryBacking {
                    slabs: history,
                    views: None,
                },
                recurrent,
            }
        }

        pub(super) fn all_slabs(&self) -> impl Iterator<Item = &SlabTensor> {
            self.history
                .slabs
                .iter()
                .map(|history| &history.slabs)
                .chain(self.recurrent.iter().map(RecurrentBacking::slabs))
        }

        /// Drop cached views (which hold slab slots), count owned history and
        /// recurrent slabs separately, and drop every slab tensor before
        /// returning granules to their pools.
        pub(super) fn drop_and_count_owned_slabs(
            &mut self,
            count_owned: impl Fn(&SlabTensor) -> u64,
        ) -> (u64, u64) {
            self.history.views = None;
            if let Some(recurrent) = &mut self.recurrent {
                recurrent.views = None;
            }
            let history = self.history.slabs.iter().map(|h| count_owned(&h.slabs)).sum();
            let recurrent = self.recurrent.as_ref().map_or(0, |r| count_owned(r.slabs()));
            self.history.slabs.clear();
            self.recurrent = None;
            (history, recurrent)
        }
    }
}

use backing::{HistorySlabs, RecurrentBacking, StoreBacking};

/// One stored history domain of a store: its layout, placement geometry and
/// the arena of its rows (free space and per-row references).
struct HistoryDomain {
    kind: HistoryDomainKind,
    components: Vec<ComponentDescriptor>,
    row_bytes: u64,
    slab_rows: usize,
    page_rows: usize,
    window_reservation_rows: Option<usize>,
    /// Row addresses reserved for the domain and sealed into graphs.
    capacity: usize,
    span_limit: usize,
    arena: Rc<RefCell<Arena>>,
}

impl HistoryDomain {
    /// The slabs to admit so that the free pages hold a demand of `rows`
    /// page-rounded rows (see [`StateStore::page_demand`]): the lowest of
    /// those outside placement, reserved or unbacked, as a step provisioned
    /// alone would back them. Steps provisioned ahead back the same slabs
    /// in the same order, so each step admits what it would have grown.
    fn admission(&self, rows: usize) -> Result<Vec<usize>, Error> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        let arena = self.arena.borrow();
        let pages = rows.div_ceil(self.page_rows);
        let free = arena.free_page_count();
        let shortage = pages.saturating_sub(free);
        let mut slabs = Vec::new();
        let mut added_pages = 0;
        for slab in 0..self.capacity.div_ceil(self.slab_rows) {
            if added_pages >= shortage {
                break;
            }
            if !arena.is_admitted(slab) {
                let start = slab * self.slab_rows;
                added_pages +=
                    ((start + self.slab_rows).min(self.capacity) - start) / self.page_rows;
                slabs.push(slab);
            }
        }
        if added_pages < shortage {
            let required = (rows as u64)
                .checked_mul(self.row_bytes)
                .ok_or(LayoutError::ArithmeticOverflow("required history bytes"))?;
            let available_bytes = (added_pages + free)
                .checked_mul(self.page_rows)
                .and_then(|rows| (rows as u64).checked_mul(self.row_bytes))
                .ok_or(LayoutError::ArithmeticOverflow("available history bytes"))?;
            return Err(Error::Capacity {
                required,
                available_bytes,
            });
        }
        Ok(slabs)
    }

    /// Unbacked slabs among `admission(rows)`: the slabs to add.
    fn growth_slabs(&self, rows: usize) -> Result<usize, Error> {
        let arena = self.arena.borrow();
        Ok(self
            .admission(rows)?
            .into_iter()
            .filter(|&slab| !arena.is_backed(slab))
            .count())
    }

    /// One past the highest row of the backed slabs.
    fn backed_extent(&self, slabs: &SlabTensor) -> usize {
        slabs
            .backed()
            .into_iter()
            .map(|index| ((index + 1) * self.slab_rows).min(self.capacity))
            .max()
            .unwrap_or(0)
    }

    /// The first row a history at `position`, trimmed at `floor`,
    /// references, in the domain's rows: a position, or for Block the first
    /// block with no trimmed position, clamped to the completed blocks
    /// (`position / rate`).
    fn history_start(&self, position: usize, floor: usize) -> usize {
        match self.kind {
            HistoryDomainKind::Block { rate } => floor.div_ceil(rate).min(position / rate),
            kind => kind.retained_from(position).max(floor),
        }
    }

    /// The slabs a shrink keeping room for `rows` rows keeps, every
    /// reserved slab first admitted (a shrink runs with no step queued, its
    /// caller orphaning the queue, so none waits for a step's admission):
    /// each slab with a referenced row and, while the free pages of those
    /// fall short of the rows' pages, the lowest empty slabs, as
    /// [`Self::admission`] would back them again.
    fn retained_slabs(&self, rows: usize) -> BTreeSet<usize> {
        let mut arena = self.arena.borrow_mut();
        arena.admit_all_reserved(self.capacity);
        let mut keep = arena
            .slabs
            .keys()
            .copied()
            .filter(|&slab| !arena.empty_slab(slab))
            .collect::<BTreeSet<_>>();
        let mut room = keep
            .iter()
            .map(|&slab| arena.free_pages_in_slab(slab))
            .sum::<usize>();
        let pages = rows.div_ceil(self.page_rows);
        for &slab in arena.slabs.keys() {
            if room >= pages {
                break;
            }
            if keep.insert(slab) {
                room += arena.free_pages_in_slab(slab);
            }
        }
        keep
    }
}

/// Each stored history domain's rows are a shared arena; recurrent
/// components are arenas of banks, and each accepted version is one
/// immutable bank. A checkpoint retains both without copying tensor
/// contents.
///
/// Granule pools backing a [`StateStore`]: one pool for KV history slabs and
/// an optional dedicated pool for recurrent-state bank slabs (so large
/// recurrent banks on hybrid models never inflate KV history slabs' granule).
#[derive(Clone)]
pub struct StatePools {
    pub history: Pool,
    pub recurrent: Option<Pool>,
}

impl From<Pool> for StatePools {
    fn from(history: Pool) -> Self {
        Self { history, recurrent: None }
    }
}

/// Bytes freed from each state pool by [`StoreBindings::shrink_by_pool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShrinkRelease {
    pub history: u64,
    pub recurrent: u64,
}

impl ShrinkRelease {
    pub fn total(self) -> u64 {
        self.history + self.recurrent
    }
}

/// Each domain's reserved rows and the bank capacity are reservations
/// sealed into graphs. Backing slabs are added as demand grows and released
/// when empty, only through the store's [`StoreBindings`].
pub struct StateStore {
    device: Device,
    /// The granule pool for history slabs: each backed history slab is one of
    /// its granules.
    pool: Pool,
    /// The granule pool for recurrent bank slabs (when `component_specs` is
    /// non-empty); may be distinct from `pool` so large recurrent banks do not
    /// inflate history granules.
    recurrent_pool: Option<Pool>,
    /// Whether `recurrent_pool` is a distinct granule pool opened separately
    /// from `pool` (corresponding to `PoolClass::RecurrentState`).
    separate_recurrent_pool: bool,
    context_capacity: usize,
    domains: Vec<HistoryDomain>,
    /// Layers of Shared domains and the stored layers they read.
    shared: Vec<(LayerRef, HistorySource)>,
    /// The history reads of a launch row.
    reads: HistoryReads,
    bank_capacity: BankCapacity,
    recurrent_bank_bytes: u64,
    bank_slab_banks: usize,
    component_specs: Vec<ComponentSpec>,
    backing: RefCell<StoreBacking>,
    banks: BankPool,
    zero_seed: BankHandle,
}

/// One store's demand for `rows` free rows in one stored history domain.
/// An advance of `n` rows demands `n` rows in every domain of its store
/// ([`SequenceState::demands`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowDemand {
    pub domain: HistoryDomainId,
    pub rows: usize,
}

/// What the admitted requests' next steps claim of a store
/// ([`StoreBindings::shrink`]): each domain's page-rounded rows
/// (`SequenceState::demands`) and successor banks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NextSteps {
    pub rows: Vec<RowDemand>,
    pub banks: usize,
}

/// The one right to change a store's slab bindings: adding and releasing
/// slabs. [`StateStore::new`] hands out exactly one; it is never cloned.
/// Row and bank claims (advances, relocations, checkpoints) need no binding
/// right.
pub struct StoreBindings {
    store: Rc<StateStore>,
}

impl std::ops::Deref for StoreBindings {
    type Target = Rc<StateStore>;
    fn deref(&self) -> &Rc<StateStore> {
        &self.store
    }
}

impl StoreBindings {
    /// Add backing slabs so the free rows hold one step's `demands` and
    /// `banks` banks are free, with nothing queued behind it. A refused
    /// allocation returns a capacity error without publishing tentative
    /// backing or changing accepted state.
    pub fn provision(&mut self, demands: &[RowDemand], banks: usize) -> Result<(), Error> {
        self.store
            .provision_with_growth(demands, &[], banks, GrowthChoice::Preferred)
    }

    /// Back slabs for one step's `demands` and, held in reserve, for the
    /// rows `queued` of the steps queued behind it, which their own
    /// successors admit ([`TentativeAdvance::successors`]); admit the
    /// step's.
    pub fn provision_with_growth(
        &mut self,
        demands: &[RowDemand],
        queued: &[RowDemand],
        banks: usize,
        choice: GrowthChoice,
    ) -> Result<(), Error> {
        self.store
            .provision_with_growth(demands, queued, banks, choice)
    }

    /// Release every slab beyond the room `next` claims: what the admitted
    /// requests' next steps claim is not surplus, and nothing else is kept.
    /// Moves no row or bank ([`StateStore::shrink`]). Returns the bytes of
    /// the granules freed, which the caller returns to the OS through
    /// [`Pool::return_freed`], the one mechanism that empties sparse blocks.
    pub fn shrink(&mut self, next: &NextSteps) -> Result<u64, Error> {
        self.store.shrink(next)
    }

    /// Like [`Self::shrink`], returning history and recurrent bytes separately
    /// so callers return each to its own pool.
    pub fn shrink_by_pool(&mut self, next: &NextSteps) -> Result<ShrinkRelease, Error> {
        self.store.shrink_by_pool(next)
    }

    /// Whether [`Self::shrink_by_pool`] would release at least one slab beyond
    /// the room `next` claims, without mutating store bindings.
    pub fn has_shrinkable(&self, next: &NextSteps) -> Result<bool, Error> {
        self.store.has_shrinkable(next)
    }
}

/// The bytes of the slabs a state growth adds: each slab's bytes, which a
/// granule of the store's pool holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateGrowthClaim {
    pub minimum_bytes: u64,
    pub preferred_bytes: u64,
}

impl Drop for StateStore {
    /// The store's slabs leave its pool(s) with it, and the bytes their
    /// granules held return through each pool's one return path
    /// ([`Pool::return_freed`]): dropping a store returns its memory as
    /// releasing its slabs does, granules a flight still reads returning
    /// as it completes. A view of a slab's rows still holds its granule.
    ///
    /// # Panics
    /// Where the pool cannot return them: a device fault, which no caller
    /// of a drop can take. Dropped while its thread already panics, the
    /// fault is logged instead, the bytes stay owed to the OS in the pool,
    /// and the panic under way is the report: a second would abort the
    /// process before it reports.
    fn drop(&mut self) {
        // The cached logical views hold the slab stores' slots.
        let (history_slabs, recurrent_slabs) = self
            .backing
            .get_mut()
            .drop_and_count_owned_slabs(owned_slabs);
        let return_pool = |pool: &Pool, slabs: u64| {
            let freed = slabs * pool.granule();
            if freed == 0 {
                return;
            }
            if let Err(error) = pool.return_freed(freed) {
                if std::thread::panicking() {
                    tracing::error!(freed, %error, "a state store dropped while panicking could not return its bytes to the OS: they stay owed");
                    return;
                }
                panic!("a dropped state store's {freed} bytes could not return to the OS: {error}");
            }
        };
        return_pool(&self.pool, history_slabs);
        if let Some(recurrent_pool) = &self.recurrent_pool {
            return_pool(recurrent_pool, recurrent_slabs);
        }
    }
}

/// The slabs of `slabs` that are granules of its pool: every backed slot
/// past the lent ones, which view their owner's storage
/// ([`SlabTensor::lent`]).
fn owned_slabs(slabs: &SlabTensor) -> u64 {
    let lent = slabs.lent();
    slabs.backed().into_iter().filter(|slot| *slot >= lent).count() as u64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrowthChoice {
    Minimum,
    Preferred,
}

/// Snapshot of one rank's pre-provision history slab states and recurrent
/// bank backing, used by [`MeshStateStore::provision`] to unwind ranks `0..p`
/// atomically if rank `p` fails.
struct ProvisionSnapshot {
    history_slabs: Vec<BTreeMap<usize, SlabState>>,
    recurrent: Option<(BTreeSet<usize>, usize)>,
}

impl StateStore {
    /// A store of the given history domains and recurrent bank components.
    /// Every domain's reserved rows cover its row limit: the context for
    /// Token, `n` plus one advance of at most `max_advance` rows for
    /// Window(n). Each stored domain starts with one backed slab. Every slab
    /// is a granule of `pool`, the pool of the store on `device` the state
    /// lies in, and holds as many whole pages or banks as fit one
    /// ([`HistoryDomainLayout::geometry`], [`banks_per_slab`]): a granule
    /// below a page or a bank is refused. The store's one
    /// [`StoreBindings`] comes with it.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        charges: &seismic::Charges,
        pools: impl Into<StatePools>,
        context_capacity: usize,
        max_advance: usize,
        domains: Vec<HistoryDomainPlan>,
        component_specs: Vec<ComponentSpec>,
        bank_capacity: BankCapacity,
    ) -> Result<(Rc<Self>, StoreBindings), Error> {
        let StatePools { history: pool, recurrent: recurrent_pool_opt } = pools.into();
        if context_capacity == 0 {
            return Err(Error::Request(
                "history capacity must fit a positive sequence context".into(),
            ));
        }
        let (stored, shared) = domain::validate_domains(domains, context_capacity, max_advance)?;
        let reads = HistoryReads::new(&stored, &shared);
        let recurrent_bank_bytes = recurrent_bank_bytes(&component_specs)?;
        let regions = bank_regions(&component_specs);
        let separate_recurrent_pool = !component_specs.is_empty() && recurrent_pool_opt.is_some();
        let recurrent_pool = (!component_specs.is_empty())
            .then(|| recurrent_pool_opt.unwrap_or_else(|| pool.clone()));
        let bank_slab_banks = match &recurrent_pool {
            None => 0,
            Some(rpool) => banks_per_slab(&regions, rpool.granule()).map_err(Error::Request)?,
        };
        let reserved_banks = bank_capacity.storage_total()?;
        // Banks of a store without recurrent components have no storage.
        // When `bank_slab_banks == 1`, slab 0 holds `ZERO_SEED_BANK` alone:
        // kernels never write it, and an unbacked slab slot already maps to
        // the pool's zeroed `absent` granule, so slab 0 stays unbacked.
        let (committed_banks, startup_slabs, bank_start_slab) = if component_specs.is_empty() {
            (reserved_banks, 0, 0)
        } else if bank_slab_banks == 1 {
            let writable = bank_capacity.startup_banks()?.saturating_sub(1);
            ((1 + writable).min(reserved_banks), writable, 1)
        } else {
            let slabs = bank_capacity.startup_banks()?.div_ceil(bank_slab_banks);
            ((slabs * bank_slab_banks).min(reserved_banks), slabs, 0)
        };
        let (banks, zero_seed) = BankPool::new(bank_capacity, committed_banks)?;
        let recurrent = match &recurrent_pool {
            None => None,
            Some(rpool) => {
                let slabs = SlabTensor::in_pool(
                    charges,
                    rpool,
                    bank_slab_banks as u64,
                    reserved_banks as u64,
                    &regions,
                )?;
                // Kernels read a bank before any writes it.
                if startup_slabs > 0 {
                    slabs.add_slabs_from(bank_start_slab, startup_slabs, SlabFill::Zeroed)?;
                }
                Some(RecurrentBacking::new(slabs, committed_banks))
            }
        };
        let mut history = Vec::with_capacity(stored.len());
        let mut domains = Vec::with_capacity(stored.len());
        for domain in stored {
            let geometry = domain.pages.in_granule(domain.row_bytes, pool.granule()).map_err(Error::Request)?;
            let slabs = SlabTensor::in_pool(
                charges,
                &pool,
                geometry.slab_rows as u64,
                domain.logical_rows as u64,
                &slab_regions(&domain.components),
            )?;
            slabs.add_slab(SlabFill::Zeroed)?;
            let rows = geometry.slab_rows.min(domain.logical_rows);
            history.push(HistorySlabs { slabs, rows });
            domains.push(HistoryDomain {
                kind: domain.kind,
                components: domain.components,
                row_bytes: domain.row_bytes,
                slab_rows: geometry.slab_rows,
                page_rows: geometry.page_rows,
                window_reservation_rows: domain::window_reservation_rows(
                    domain.kind, geometry.page_rows, context_capacity, max_advance,
                )?,
                capacity: domain.logical_rows,
                span_limit: geometry.span_limit,
                arena: Rc::new(RefCell::new(Arena::new(
                    rows,
                    geometry.slab_rows,
                    geometry.page_rows,
                ))),
            });
        }
        let store = Rc::new(Self {
            device: charges.device(),
            pool,
            recurrent_pool,
            separate_recurrent_pool,
            context_capacity,
            domains,
            shared,
            reads,
            bank_capacity,
            recurrent_bank_bytes,
            bank_slab_banks,
            component_specs,
            backing: RefCell::new(StoreBacking::new(history, recurrent)),
            banks,
            zero_seed,
        });
        Ok((store.clone(), StoreBindings { store }))
    }
    pub fn component_specs(&self) -> &[ComponentSpec] {
        &self.component_specs
    }
    pub fn has_recurrent_components(&self) -> bool {
        !self.component_specs.is_empty()
    }

    /// Whether checkpoints taken from this store can be forked at arbitrary
    /// interior positions (`0 < position < checkpoint.position()`) without
    /// dedicated interior checkpoints: true only for pure causal KV stores
    /// with no recurrent components and no sliding-window or strided-block
    /// domains (matching [`StateCheckpoint::can_fork_interior_at`]).
    pub fn supports_unbounded_interior_fork(&self) -> bool {
        !self.has_recurrent_components()
            && self.domains.iter().all(|domain| {
                matches!(
                    domain.kind,
                    HistoryDomainKind::Token
                        | HistoryDomainKind::Shared { .. }
                        | HistoryDomainKind::Block { rate: 1 }
                )
            })
    }

    /// True iff this store holds zero live sequence/checkpoint/bank claims, zero
    /// reserved or extra slabs, and its exact startup empty allocation.
    pub(crate) fn is_pristine(&self) -> bool {
        if self.banks.claimed().len() != 1 {
            return false;
        }
        let history_pristine = self.domains.iter().all(|domain| {
            let arena = domain.arena.borrow();
            arena.referenced == 0
                && arena.entries.is_empty()
                && arena.next_entry == 0
                && arena.reserved_slabs().next().is_none()
                && arena.slabs.len() == 1
                && arena.is_admitted(0)
        });
        if !history_pristine {
            return false;
        }
        if let Some(recurrent) = &self.backing.borrow().recurrent {
            let Ok(reserved) = self.bank_capacity.storage_total() else {
                return false;
            };
            let Ok(startup) = self.bank_capacity.startup_banks() else {
                return false;
            };
            let expected_committed = if self.bank_slab_banks == 1 {
                let writable = startup.saturating_sub(1);
                (1 + writable).min(reserved)
            } else {
                let slabs = startup.div_ceil(self.bank_slab_banks);
                (slabs * self.bank_slab_banks).min(reserved)
            };
            if recurrent.banks() != expected_committed {
                return false;
            }
        }
        true
    }
    /// One arena per recurrent component, `[banks, ..component shape]`. A
    /// bank index selects the same row of every arena. Kernels read a
    /// sequence's accepted bank and write only an advance's successor bank;
    /// they never write an accepted bank or [`ZERO_SEED_BANK`].
    pub fn recurrent_arenas(&self) -> Rc<[Tensor]> {
        self.backing
            .borrow_mut()
            .recurrent
            .as_mut()
            .map_or_else(|| Rc::from([]), |recurrent| recurrent.views(self.component_specs.len()))
    }
    /// Banks reserved in each recurrent arena, including the zero seed.
    pub fn recurrent_bank_count(&self) -> Result<usize, Error> {
        self.bank_capacity.storage_total()
    }
    /// One past the highest backed row of a domain. The extent may include
    /// unbacked rows after an interior slab is freed;
    /// [`StateStore::committed_bytes`] measures the actual backing.
    pub fn committed_rows(&self, domain: HistoryDomainId) -> usize {
        self.backing.borrow().history.slabs()[domain.0].rows
    }
    /// One past the highest backed recurrent bank.
    pub fn committed_banks(&self) -> usize {
        self.backing
            .borrow()
            .recurrent
            .as_ref()
            .map_or_else(|| self.banks.committed(), RecurrentBacking::banks)
    }
    /// The granule pool its history slabs are drawn from.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// The granule pool its recurrent bank slabs are drawn from, when the
    /// store has recurrent components.
    pub fn recurrent_pool(&self) -> Option<&Pool> {
        self.recurrent_pool.as_ref()
    }

    /// Whether recurrent bank slabs live in a separate granule pool distinct
    /// from [`Self::pool`].
    pub fn has_separate_recurrent_pool(&self) -> bool {
        self.separate_recurrent_pool
    }

    fn bank_start_slab(&self) -> usize {
        usize::from(self.bank_slab_banks == 1)
    }

    /// Physical bytes of the committed backing: each slab store's address
    /// table and its backed slabs' bytes. The slabs are granules of the
    /// store's pool(s), which are charged for whole blocks of them.
    pub fn committed_bytes(&self) -> u64 {
        let backing = self.backing.borrow();
        let tables = backing
            .all_slabs()
            .map(SlabTensor::address_table_bytes)
            .sum::<u64>();
        tables + self.backed_slab_bytes()
    }

    /// Bytes of the backed slabs alone, granules of the store's pool(s): the
    /// committed backing less its address tables, which their own claim
    /// commits.
    pub fn backed_slab_bytes(&self) -> u64 {
        let (history, recurrent) = self.backed_slab_bytes_by_pool();
        history + recurrent
    }

    /// Bytes of backed slabs partitioned by backing granule pool:
    /// `(history_pool_bytes, separate_recurrent_pool_bytes)`. When recurrent
    /// banks share the history pool (`!self.has_separate_recurrent_pool()`),
    /// their slabs are counted in the first element and the second is `0`.
    pub fn backed_slab_bytes_by_pool(&self) -> (u64, u64) {
        let backing = self.backing.borrow();
        let history: u64 = backing
            .history
            .slabs()
            .iter()
            .map(|h| h.slabs.backed_count() as u64 * h.slabs.pool().granule())
            .sum();
        let recurrent: u64 = backing
            .recurrent
            .as_ref()
            .map_or(0, |r| r.slabs().backed_count() as u64 * r.slabs().pool().granule());
        if self.separate_recurrent_pool {
            (history, recurrent)
        } else {
            (history + recurrent, 0)
        }
    }

    /// Bytes of the backed slabs that still hold at least one referenced
    /// history row or claimed recurrent bank (including the zero seed slab
    /// when backed, matching [`Self::shrink`]), in each pool's granule units.
    /// Used by `StateSlabs::settle` so `backed`, `referenced`, and `written`
    /// share the same slab-granule units.
    pub fn referenced_slab_bytes(&self) -> u64 {
        let (history, recurrent) = self.referenced_slab_bytes_by_pool();
        history + recurrent
    }

    /// Bytes of referenced slabs partitioned by backing granule pool:
    /// `(history_pool_bytes, separate_recurrent_pool_bytes)`, matching
    /// [`Self::backed_slab_bytes_by_pool`].
    pub fn referenced_slab_bytes_by_pool(&self) -> (u64, u64) {
        let backing = self.backing.borrow();
        let history_slabs: u64 = self
            .domains
            .iter()
            .zip(backing.history.slabs())
            .map(|(domain, history)| {
                let arena = domain.arena.borrow();
                history.slabs.backed().into_iter().filter(|&slab| !arena.empty_slab(slab)).count() as u64
            })
            .sum();
        let history_bytes = history_slabs * self.pool.granule();
        let recurrent_bytes: u64 = backing.recurrent.as_ref().map_or(0, |recurrent| {
            let occupied = self.banks.claimed();
            let reserved = self.bank_capacity.storage_total().unwrap_or(usize::MAX);
            let slabs = recurrent
                .slabs()
                .backed()
                .into_iter()
                .filter(|&slab| {
                    let start = slab * self.bank_slab_banks;
                    let end = (start + self.bank_slab_banks).min(reserved);
                    (start..end).any(|bank| occupied.contains(&bank))
                })
                .count() as u64;
            slabs * recurrent.slabs().pool().granule()
        });
        if self.separate_recurrent_pool {
            (history_bytes, recurrent_bytes)
        } else {
            (history_bytes + recurrent_bytes, 0)
        }
    }

    /// The state its holders reference: every row some history claims and
    /// every recurrent bank some holder claims (the model's seed bank
    /// apart), at their bytes.
    pub fn referenced_bytes(&self) -> u64 {
        let history = self
            .domains
            .iter()
            .map(|domain| domain.arena.borrow().referenced as u64 * domain.row_bytes)
            .sum::<u64>();
        let banks = self.banks.claimed().len() as u64 - 1;
        history + banks * self.recurrent_bank_bytes
    }

    /// The state the store holds for its holders: what they reference and
    /// the model's seed bank. The rest of [`Self::committed_bytes`] is
    /// backing no claim uses.
    pub fn occupied_bytes(&self) -> u64 {
        self.referenced_bytes() + self.recurrent_bank_bytes
    }

    /// The store's stored history domains, in plan order.
    pub fn history_domains(&self) -> impl Iterator<Item = HistoryDomainId> {
        (0..self.domains.len()).map(HistoryDomainId)
    }
    /// The store's one stored history domain, for a caller whose launch
    /// format carries exactly one.
    pub fn sole_history_domain(&self) -> Result<HistoryDomainId, Error> {
        match self.domains.len() {
            1 => Ok(HistoryDomainId(0)),
            count => Err(Error::HistoryDomains { count }),
        }
    }
    pub fn history_domain_kind(&self, domain: HistoryDomainId) -> HistoryDomainKind {
        self.domains[domain.0].kind
    }
    /// Where `layer`'s attended history lives: its own stored domain (a
    /// pooled source's Block rows), or the source layer and domain a Shared
    /// domain binds. `None` for a layer without attended history in this
    /// store.
    pub fn history_source(&self, layer: LayerRef) -> Option<HistorySource> {
        self.domains
            .iter()
            .position(|domain| {
                domain
                    .components
                    .iter()
                    .any(|component| component.layer == layer && component.attended())
            })
            .map(|domain| HistorySource {
                domain: HistoryDomainId(domain),
                layer,
            })
            .or_else(|| {
                self.shared
                    .iter()
                    .find(|(shared, _)| *shared == layer)
                    .map(|(_, source)| *source)
            })
    }
    /// The stored domains of the produced rows of `layer`
    /// (`LayerRef::IndexKeys`, `Pooled` or their head forms): the Window of
    /// its raw projections or incomplete group (none for keys of a pooled
    /// source's rows, nor at rate 1), and the Block of its rows or keys, each
    /// one history read of a launch row (`history_reads`). `None` for a layer
    /// the store keeps none of.
    pub fn produced_domains(
        &self,
        layer: LayerRef,
    ) -> Option<(Option<HistoryDomainId>, HistoryDomainId)> {
        let find = |block: bool| {
            self.domains
                .iter()
                .position(|domain| {
                    matches!(domain.kind, HistoryDomainKind::Block { .. }) == block
                        && domain.components.iter().any(|component| component.layer == layer)
                })
                .map(HistoryDomainId)
        };
        Some((find(false), find(true)?))
    }
    /// Whether `domain` holds produced rows ([`produced_domain`]), which a
    /// launch's rows read as stored once written.
    pub fn is_produced_domain(&self, domain: HistoryDomainId) -> bool {
        let domain = &self.domains[domain.0];
        produced_domain(domain.kind, &domain.components)
    }
    /// The history reads of a launch row.
    pub fn history_reads(&self) -> &HistoryReads {
        &self.reads
    }
    /// Row addresses reserved for a domain: an exclusive bound on its rows.
    pub fn history_capacity(&self, domain: HistoryDomainId) -> usize {
        self.domains[domain.0].capacity
    }
    pub fn history_components(&self, domain: HistoryDomainId) -> &[ComponentDescriptor] {
        &self.domains[domain.0].components
    }
    pub fn history_row_bytes(&self, domain: HistoryDomainId) -> u64 {
        self.domains[domain.0].row_bytes
    }
    pub fn history_slab_rows(&self, domain: HistoryDomainId) -> usize {
        self.domains[domain.0].slab_rows
    }
    pub fn history_page_rows(&self, domain: HistoryDomainId) -> usize {
        self.domains[domain.0].page_rows
    }
    /// The most spans a history of the domain (or a Shared reader of it)
    /// presents to one launch; placement guarantees it (see
    /// [`history_geometry`]).
    pub fn span_limit(&self, domain: HistoryDomainId) -> usize {
        self.domains[domain.0].span_limit
    }
    /// The most spans any history of the store presents to one launch: the
    /// span class bound graphs are sealed to (1 without history).
    pub fn max_span_limit(&self) -> usize {
        self.domains
            .iter()
            .map(|domain| domain.span_limit)
            .max()
            .unwrap_or(1)
    }
    pub fn bank_slab_banks(&self) -> usize {
        self.bank_slab_banks
    }
    pub fn allocation_trace(&self) -> Result<StateAllocationTrace, Error> {
        let zero_seed_bytes = self.recurrent_bank_bytes;
        let recurrent_pool_bytes = self
            .recurrent_bank_bytes
            .checked_mul(
                u64::try_from(self.bank_capacity.storage_total()?)
                    .map_err(|_| Error::Request("bank capacity exceeds u64".into()))?,
            )
            .ok_or_else(|| Error::Request("recurrent pool byte count overflow".into()))?;
        Ok(StateAllocationTrace {
            context_capacity: self.context_capacity,
            history: self
                .domains
                .iter()
                .map(|domain| HistoryDomainTrace {
                    kind: domain.kind,
                    capacity: domain.capacity,
                    row_bytes: domain.row_bytes,
                    // Validated not to overflow at construction.
                    bytes: domain.row_bytes * domain.capacity as u64,
                    slab_rows: domain.slab_rows,
                    page_rows: domain.page_rows,
                    span_limit: domain.span_limit,
                })
                .collect(),
            bank_capacity: self.bank_capacity,
            recurrent_bank_bytes: self.recurrent_bank_bytes,
            zero_seed_bytes,
            recurrent_pool_bytes,
        })
    }
    pub fn history_allocated(&self) -> bool {
        self.backing
            .borrow()
            .history
            .slabs()
            .iter()
            .any(|history| history.rows != 0)
    }

    /// Exact new pool blocks `provision_with_growth` will allocate from the
    /// history pool and (when distinct) the recurrent pool for `demands`,
    /// `queued`, and `banks` under `choice`, accounting for claimable free
    /// granules already held in each pool (`Pool::free_granules`).
    pub fn growth_pool_blocks(
        &self,
        demands: &[RowDemand],
        queued: &[RowDemand],
        banks: usize,
        choice: GrowthChoice,
    ) -> Result<(u64, u64), Error> {
        let all = [demands, queued].concat();
        let plans = self.history_growth_plans(&all, choice)?;
        let history_slabs: usize = plans.iter().copied().sum();
        let bank_slabs = self.bank_growth_slabs(banks)?;
        let new_blocks = |pool: &Pool, slabs: usize| -> u64 {
            let needed = slabs.saturating_sub(pool.free_granules());
            if needed == 0 {
                return 0;
            }
            let per_block = usize::try_from((pool.block_bytes() / pool.granule()).max(1))
                .unwrap_or(usize::MAX);
            needed.div_ceil(per_block) as u64
        };
        if self.separate_recurrent_pool {
            let recurrent = self
                .recurrent_pool()
                .expect("separate_recurrent_pool implies recurrent_pool");
            Ok((
                new_blocks(&self.pool, history_slabs),
                new_blocks(recurrent, bank_slabs),
            ))
        } else {
            Ok((
                new_blocks(&self.pool, history_slabs.saturating_add(bank_slabs)),
                0,
            ))
        }
    }

    /// A read-only claim for the slabs a launch must add for its `demands`
    /// and the rows `queued` behind it. Minimum and preferred are equal
    /// while growth follows exact slab demand.
    pub fn growth_claim(
        &self,
        demands: &[RowDemand],
        queued: &[RowDemand],
        banks: usize,
    ) -> Result<StateGrowthClaim, Error> {
        let demands = [demands, queued].concat();
        Ok(StateGrowthClaim {
            minimum_bytes: self.growth_bytes(&demands, banks, GrowthChoice::Minimum)?,
            preferred_bytes: self.growth_bytes(&demands, banks, GrowthChoice::Preferred)?,
        })
    }

    fn growth_bytes(
        &self,
        demands: &[RowDemand],
        banks: usize,
        choice: GrowthChoice,
    ) -> Result<u64, Error> {
        let plans = self.history_growth_plans(demands, choice)?;
        let backing = self.backing.borrow();
        let bank_slabs = self.bank_growth_slabs(banks)?;
        let history_bytes = plans
            .iter()
            .zip(backing.history.slabs())
            .try_fold(0u64, |total, (&slabs, history)| {
                history
                    .slabs
                    .pool()
                    .granule()
                    .checked_mul(slabs as u64)
                    .and_then(|bytes| total.checked_add(bytes))
            })
            .ok_or_else(|| Error::Request("history slab claim overflows".into()))?;
        let bank_bytes = backing
            .recurrent
            .as_ref()
            .map_or(0, |recurrent| recurrent.slabs().pool().granule())
            .checked_mul(bank_slabs as u64)
            .ok_or_else(|| Error::Request("bank slab claim overflows".into()))?;
        history_bytes
            .checked_add(bank_bytes)
            .ok_or_else(|| Error::Request("state slab claim overflows".into()))
    }

    fn provision_with_growth(
        &self,
        demands: &[RowDemand],
        queued: &[RowDemand],
        banks: usize,
        choice: GrowthChoice,
    ) -> Result<(), Error> {
        let bank_slabs = self.bank_growth_slabs(banks)?;
        let plans = self.history_growth_plans(&[demands, queued].concat(), choice)?;
        // Growth of every domain and the banks is one fallible operation.
        let before = self
            .domains
            .iter()
            .map(|domain| domain.arena.borrow().backed_slabs())
            .collect::<Vec<_>>();
        for (index, &slabs) in plans.iter().enumerate() {
            if let Err(error) = self.add_history_slabs(HistoryDomainId(index), slabs) {
                self.rollback_history_growth(&before)?;
                return Err(error);
            }
        }
        if bank_slabs != 0 {
            if let Err(error) = self.add_bank_slabs(bank_slabs) {
                self.rollback_history_growth(&before)?;
                return Err(error);
            }
        }
        // Every slab the step's demands admit lies in the prefix backed for
        // them and the queued rows.
        self.admit(demands).map(drop)
    }

    /// Restore every domain's published history backing when a later part
    /// of one aggregate growth fails. No advance has claimed the newly added
    /// rows.
    fn rollback_history_growth(&self, before: &[BTreeSet<usize>]) -> Result<(), Error> {
        let mut freed = 0u64;
        for (index, (domain, before)) in self.domains.iter().zip(before).enumerate() {
            let added = domain
                .arena
                .borrow()
                .slabs
                .keys()
                .copied()
                .filter(|slab| !before.contains(slab))
                .collect::<Vec<_>>();
            if added.is_empty() {
                continue;
            }
            self.backing.borrow_mut().history.mutate_domain(
                index,
                |history| -> Result<(), Error> {
                    for slab in &added {
                        history.slabs.free_slab(*slab)?;
                        domain.arena.borrow_mut().unback_empty_slab(*slab);
                    }
                    history.rows = domain.backed_extent(&history.slabs);
                    Ok(())
                },
            )?;
            freed += added.len() as u64;
        }
        if freed > 0 {
            self.pool.return_freed_sync(freed * self.pool.granule())?;
        }
        Ok(())
    }

    /// Snapshot of backed/admitted slabs and recurrent bank backing taken
    /// before a multi-rank provision so a later rank's failure can unwind
    /// this rank to its exact pre-provision state.
    fn provision_snapshot(&self) -> ProvisionSnapshot {
        let history_slabs = self
            .domains
            .iter()
            .map(|domain| domain.arena.borrow().slabs.clone())
            .collect();
        let recurrent = self.backing.borrow().recurrent.as_ref().map(|recurrent| {
            (
                recurrent.slabs().backed().into_iter().collect(),
                recurrent.banks(),
            )
        });
        ProvisionSnapshot {
            history_slabs,
            recurrent,
        }
    }

    /// Restore this rank's history slabs, slab admissions, and recurrent bank
    /// slabs to `snapshot` after a multi-rank provision fails on another rank.
    /// No advance has claimed any newly added rows or banks.
    fn rollback_provision(&self, snapshot: ProvisionSnapshot) -> Result<(), Error> {
        let mut freed_history = 0u64;
        for (index, (domain, before)) in self
            .domains
            .iter()
            .zip(snapshot.history_slabs)
            .enumerate()
        {
            // Withdraw any previously-reserved slab that was admitted during this provision.
            {
                let mut arena = domain.arena.borrow_mut();
                for (&slab, &state) in &before {
                    if state == SlabState::Reserved && arena.is_admitted(slab) {
                        arena.withdraw_slab(slab);
                    }
                }
            }
            let added = domain
                .arena
                .borrow()
                .slabs
                .keys()
                .copied()
                .filter(|slab| !before.contains_key(slab))
                .collect::<Vec<_>>();
            if added.is_empty() {
                continue;
            }
            self.backing.borrow_mut().history.mutate_domain(
                index,
                |history| -> Result<(), Error> {
                    for slab in &added {
                        history.slabs.free_slab(*slab)?;
                        domain.arena.borrow_mut().unback_empty_slab(*slab);
                    }
                    history.rows = domain.backed_extent(&history.slabs);
                    Ok(())
                },
            )?;
            freed_history += added.len() as u64;
        }
        if freed_history > 0 {
            self.pool
                .return_freed_sync(freed_history * self.pool.granule())?;
        }

        if let Some((before_bank_slabs, before_committed_banks)) = snapshot.recurrent {
            let mut freed_banks = 0u64;
            let mut backing = self.backing.borrow_mut();
            if let Some(recurrent) = backing.recurrent.as_mut() {
                let reserved = self.bank_capacity.storage_total()?;
                let added = recurrent
                    .slabs()
                    .backed()
                    .into_iter()
                    .filter(|slab| !before_bank_slabs.contains(slab))
                    .collect::<Vec<_>>();
                if !added.is_empty() {
                    recurrent.mutate_slabs(|slabs, banks| -> Result<(), Error> {
                        for slab in &added {
                            slabs.free_slab(*slab)?;
                            let start = slab * self.bank_slab_banks;
                            let end = (start + self.bank_slab_banks).min(reserved);
                            self.banks.mark_slab_unavailable(start, end);
                        }
                        if before_committed_banks < *banks {
                            self.banks.resize(*banks, before_committed_banks);
                            *banks = before_committed_banks;
                        }
                        Ok(())
                    })?;
                    freed_banks = added.len() as u64;
                }
            }
            drop(backing);
            if freed_banks > 0 {
                let rpool = self.recurrent_pool.as_ref().unwrap_or(&self.pool);
                rpool.return_freed_sync(freed_banks * rpool.granule())?;
            }
        }
        Ok(())
    }

    fn bank_growth_slabs(&self, banks: usize) -> Result<usize, Error> {
        let shortage = banks.saturating_sub(self.banks.available());
        if shortage == 0 || !self.has_recurrent_components() {
            return Ok(0);
        }
        let reserved = self.bank_capacity.storage_total()?;
        let backing = self.backing.borrow();
        let slabs = backing
            .recurrent
            .as_ref()
            .expect("recurrent layout has slabs")
            .slabs();
        let backed = slabs.backed().into_iter().collect::<BTreeSet<_>>();
        let mut additional = 0;
        let mut added_banks = 0;
        for index in 0..reserved.div_ceil(self.bank_slab_banks) {
            if !backed.contains(&index) && added_banks < shortage {
                let start = index * self.bank_slab_banks;
                added_banks += (start + self.bank_slab_banks).min(reserved) - start;
                additional += 1;
            }
        }
        if added_banks < shortage {
            return Err(Error::BanksExhausted {
                capacity: self.bank_capacity.total()?,
            });
        }
        Ok(additional)
    }

    /// Plan whole slab additions, per stored domain, for the rows a launch
    /// needs beyond each domain's free rows. A history may continue in
    /// another span.
    fn history_growth_plans(
        &self,
        demands: &[RowDemand],
        _choice: GrowthChoice,
    ) -> Result<Vec<usize>, Error> {
        self.domains
            .iter()
            .zip(self.domain_demands(demands)?)
            .map(|(domain, rows)| domain.growth_slabs(rows))
            .collect()
    }

    /// Each stored domain's total of `demands`.
    fn domain_demands(&self, demands: &[RowDemand]) -> Result<Vec<usize>, Error> {
        let mut totals = vec![0usize; self.domains.len()];
        for demand in demands {
            let Some(total) = totals.get_mut(demand.domain.0) else {
                return Err(Error::Request(format!(
                    "row demand names absent history domain {:?}",
                    demand.domain
                )));
            };
            *total = total
                .checked_add(demand.rows)
                .ok_or(LayoutError::ArithmeticOverflow("domain row demand"))?;
        }
        Ok(totals)
    }

    /// Admit the slabs one step's `demands` need to placement
    /// ([`HistoryDomain::admission`]), before the step claims its rows.
    /// Admits nothing unless every one of them is backed: admitting never
    /// grows the store. Returns what it admitted.
    fn admit(&self, demands: &[RowDemand]) -> Result<Vec<(HistoryDomainId, usize)>, Error> {
        let mut admitted = Vec::new();
        for (index, (domain, rows)) in self
            .domains
            .iter()
            .zip(self.domain_demands(demands)?)
            .enumerate()
        {
            for slab in domain.admission(rows)? {
                if !domain.arena.borrow().is_backed(slab) {
                    return Err(Error::Unbacked);
                }
                admitted.push((HistoryDomainId(index), slab));
            }
        }
        for &(domain, slab) in &admitted {
            let domain = &self.domains[domain.0];
            domain.arena.borrow_mut().admit_slab(slab, domain.capacity);
        }
        Ok(admitted)
    }

    /// Return slabs [`StateStore::admit`] admitted for a step that never ran
    /// to reserve, those still without referenced rows.
    fn withdraw(&self, admitted: &[(HistoryDomainId, usize)]) {
        for &(domain, slab) in admitted {
            self.domains[domain.0]
                .arena
                .borrow_mut()
                .withdraw_slab(slab);
        }
    }

    /// Release every slab beyond the room `next` claims, moving no row or
    /// bank: each domain keeps its slabs with a referenced row and, while
    /// their free pages fall short of its rows in `next`, its lowest empty
    /// slabs ([`HistoryDomain::retained_slabs`]); the banks keep their slabs
    /// with a claimed bank (the zero seed's among them) and, while their
    /// free banks fall short of `next.banks`, the lowest empty ones. Returns
    /// the bytes of the granules the released slabs held, freed in the pool
    /// for outside demand: the pool returns them ([`Pool::return_freed`]).
    /// A released slab a caller still views keeps its granule until the view
    /// drops.
    fn shrink(&self, next: &NextSteps) -> Result<u64, Error> {
        self.shrink_by_pool(next).map(ShrinkRelease::total)
    }

    fn shrink_victims(
        &self,
        backing: &StoreBacking,
        next: &NextSteps,
    ) -> Result<(Vec<Vec<usize>>, Vec<usize>), Error> {
        let mut history_victims = Vec::with_capacity(self.domains.len());
        for index in 0..self.domains.len() {
            let domain = &self.domains[index];
            let id = HistoryDomainId(index);
            let rows = next
                .rows
                .iter()
                .filter(|demand| demand.domain == id)
                .try_fold(0usize, |total, demand| total.checked_add(demand.rows))
                .ok_or(LayoutError::ArithmeticOverflow("shrink row demand"))?;
            let keep = domain.retained_slabs(rows);
            let victims = backing
                .history
                .slabs()[index]
                .slabs
                .backed()
                .into_iter()
                .filter(|slab| !keep.contains(slab))
                .collect::<Vec<_>>();
            history_victims.push(victims);
        }
        let recurrent_victims = if let Some(recurrent) = backing.recurrent.as_ref() {
            let reserved = self.bank_capacity.storage_total()?;
            let span = |slab: usize| {
                let start = slab * self.bank_slab_banks;
                start..(start + self.bank_slab_banks).min(reserved)
            };
            let occupied = self.banks.claimed();
            let backed = recurrent.slabs().backed().into_iter().collect::<BTreeSet<_>>();
            let mut keep = backed
                .iter()
                .copied()
                .filter(|&slab| span(slab).any(|bank| occupied.contains(&bank)))
                .collect::<BTreeSet<_>>();
            let mut room = keep
                .iter()
                .map(|&slab| span(slab).filter(|bank| !occupied.contains(bank)).count())
                .sum::<usize>();
            for &slab in &backed {
                if room >= next.banks {
                    break;
                }
                if keep.insert(slab) {
                    room += span(slab).len();
                }
            }
            backed.difference(&keep).copied().collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        Ok((history_victims, recurrent_victims))
    }

    pub fn has_shrinkable(&self, next: &NextSteps) -> Result<bool, Error> {
        let backing = self.backing.borrow();
        let (history_victims, recurrent_victims) = self.shrink_victims(&backing, next)?;
        Ok(history_victims.iter().any(|victims| !victims.is_empty()) || !recurrent_victims.is_empty())
    }

    pub fn shrink_by_pool(&self, next: &NextSteps) -> Result<ShrinkRelease, Error> {
        self.shrink_pools(next, true, true)
    }

    /// Release only history slabs beyond `next`'s row demands, leaving
    /// recurrent bank slabs untouched.
    pub fn shrink_history_by_pool(&self, next: &NextSteps) -> Result<u64, Error> {
        Ok(self.shrink_pools(next, true, false)?.history)
    }

    /// Release only recurrent bank slabs beyond `next`'s bank demand, leaving
    /// history slabs untouched.
    pub fn shrink_recurrent_by_pool(&self, next: &NextSteps) -> Result<u64, Error> {
        Ok(self.shrink_pools(next, false, true)?.recurrent)
    }

    fn shrink_pools(&self, next: &NextSteps, shrink_history: bool, shrink_recurrent: bool) -> Result<ShrinkRelease, Error> {
        let mut history_released = 0u64;
        let mut recurrent_released = 0u64;
        let mut backing = self.backing.borrow_mut();
        let (history_victims, recurrent_victims) = self.shrink_victims(&backing, next)?;
        if shrink_history {
            for (index, victims) in history_victims.into_iter().enumerate() {
                if victims.is_empty() {
                    continue;
                }
                let domain = &self.domains[index];
                backing
                    .history
                    .mutate_domain(index, |history| -> Result<(), Error> {
                        for slab in victims {
                            assert!(history.slabs.free_slab(slab)?, "a backed history slab frees");
                            domain.arena.borrow_mut().unback_empty_slab(slab);
                            history_released += 1;
                        }
                        history.rows = domain.backed_extent(&history.slabs);
                        Ok(())
                    })?;
            }
        }
        let mut recurrent_granule = 0u64;
        if shrink_recurrent {
            if let Some(recurrent) = backing.recurrent.as_mut() {
                recurrent_granule = recurrent.slabs().pool().granule();
                let reserved = self.bank_capacity.storage_total()?;
                let span = |slab: usize| {
                    let start = slab * self.bank_slab_banks;
                    start..(start + self.bank_slab_banks).min(reserved)
                };
                if !recurrent_victims.is_empty() {
                    recurrent.mutate_slabs(|slabs, banks| -> Result<(), Error> {
                        for slab in recurrent_victims {
                            assert!(slabs.free_slab(slab)?, "a backed bank slab frees");
                            recurrent_released += 1;
                            let range = span(slab);
                            self.banks.mark_slab_unavailable(range.start, range.end);
                        }
                        let extent = slabs
                            .backed()
                            .into_iter()
                            .map(|slab| span(slab).end)
                            .max()
                            .unwrap_or(1);
                        if extent < *banks {
                            self.banks.resize(*banks, extent);
                            *banks = extent;
                        }
                        Ok(())
                    })?;
                }
            }
        }
        Ok(ShrinkRelease {
            history: history_released * self.pool.granule(),
            recurrent: recurrent_released * recurrent_granule,
        })
    }

    /// A copy of rows `from` to rows `to` in one history domain's slabs.
    fn history_row_copy(
        self: &Rc<Self>,
        domain: HistoryDomainId,
        from: Vec<usize>,
        to: Vec<usize>,
    ) -> Result<StoreCopy, Error> {
        let backing = self.backing.borrow();
        StoreCopy::new(
            self.clone(),
            &backing.history.slabs()[domain.0].slabs,
            from,
            to,
        )
    }

    /// Add whole history slabs to a domain, into its lowest unbacked slots,
    /// held in reserve until a step's demand admits them.
    fn add_history_slabs(&self, domain: HistoryDomainId, count: usize) -> Result<(), Error> {
        if count == 0 {
            return Ok(());
        }
        let mut backing = self.backing.borrow_mut();
        backing
            .history
            .mutate_domain(domain.0, |history| -> Result<(), Error> {
                let slab = &mut history.slabs;
                let mut added = Vec::new();
                for _ in 0..count {
                    match slab.add_slab(SlabFill::Zeroed) {
                        Ok(index) => added.push(index),
                        Err(error) => {
                            for index in &added {
                                slab.free_slab(*index)?;
                            }
                            if !added.is_empty() {
                                self.pool
                                    .return_freed_sync(added.len() as u64 * self.pool.granule())?;
                            }
                            return Err(error.into());
                        }
                    }
                }
                let domain = &self.domains[domain.0];
                let mut arena = domain.arena.borrow_mut();
                for index in added {
                    arena.back_slab(index);
                    history.rows = history
                        .rows
                        .max(((index + 1) * domain.slab_rows).min(domain.capacity));
                }
                Ok(())
            })
    }

    /// Add whole bank slabs into the lowest unbacked writable slots.
    fn add_bank_slabs(&self, count: usize) -> Result<(), Error> {
        if count == 0 {
            return Ok(());
        }
        let start_slab = self.bank_start_slab();
        let mut backing = self.backing.borrow_mut();
        let recurrent = backing
            .recurrent
            .as_mut()
            .expect("recurrent layout has slabs");
        let rpool = self.recurrent_pool.as_ref().unwrap_or(&self.pool);
        recurrent.mutate_slabs(|slab, banks| -> Result<(), Error> {
            let mut added = Vec::new();
            for _ in 0..count {
                match slab.add_slab_from(start_slab, SlabFill::Zeroed) {
                    Ok(index) => added.push(index),
                    Err(error) => {
                        for index in &added {
                            slab.free_slab(*index)?;
                        }
                        if !added.is_empty() {
                            rpool
                                .return_freed_sync(added.len() as u64 * rpool.granule())?;
                        }
                        return Err(error.into());
                    }
                }
            }
            let reserved = self.bank_capacity.storage_total()?;
            for index in added {
                let start = index * self.bank_slab_banks;
                let end = (start + self.bank_slab_banks).min(reserved);
                if end > *banks {
                    self.banks.resize(*banks, end);
                    *banks = end;
                }
                self.banks.mark_slab_available(start, end);
            }
            Ok(())
        })
    }

    pub fn history_planes(&self) -> Result<Vec<PlaneBuffer>, Error> {
        self.backing.borrow_mut().history.views_or_build(|slabs| {
            let mut views = Vec::new();
            for (index, (domain, history)) in self.domains.iter().zip(slabs).enumerate() {
                let planes =
                    domain
                        .components
                        .iter()
                        .enumerate()
                        .flat_map(|(component_index, component)| {
                            component
                                .planes()
                                .iter()
                                .map(move |plane| (component_index, component.layer, plane))
                        });
                for (region, (component_index, layer, plane)) in planes.enumerate() {
                    views.push(PlaneBuffer {
                        plane_index: views.len(),
                        domain: HistoryDomainId(index),
                        component_index,
                        layer,
                        vector: plane.vector,
                        name: plane.name,
                        row_bytes: plane.row_bytes,
                        slab_rows: u32::try_from(domain.slab_rows).expect("slab rows fit u32"),
                        base_row: 0,
                        buffer: history.slabs.logical_region(region)?,
                    });
                }
            }
            Ok(views)
        })
    }
    /// A domain's rows referenced by at least one claim; a shared row counts
    /// once.
    pub fn occupied_rows(&self, domain: HistoryDomainId) -> usize {
        self.domains[domain.0].arena.borrow().referenced
    }
    pub fn available_banks(&self) -> usize {
        self.banks.available()
    }
    /// Rows of the free backed pages of one domain: what advances beyond
    /// their histories' last pages can take without growth (see
    /// [`SequenceState::demands`]).
    pub fn free_rows(&self, domain: HistoryDomainId) -> usize {
        self.domains[domain.0].arena.borrow().available()
    }
    pub fn create(self: &Rc<Self>) -> Result<SequenceState, Error> {
        let bank = self.zero_seed.clone();
        let domains = self
            .domains
            .iter()
            .map(|domain| {
                let claims = Claims::new(&domain.arena, vec![]);
                claims.set_live(true);
                DomainHistory { start: 0, claims }
            })
            .collect();
        Ok(SequenceState {
            snapshot: HistorySnapshot {
                store: self.clone(),
                position: 0,
                history_start: 0,
                domains,
                bank,
                tape: 0,
            },
            expected_end: 0,
        })
    }
    /// Reserve the rows an advance of `count` rows from `position` adds to
    /// every stored domain (`HistoryDomainKind::advance_rows`), in logical
    /// order, each growing at that domain's `tails` tail (see [`Arena`] for
    /// placement). One domain's refusal releases the rows already reserved
    /// in the others. Reserving never adds slabs.
    fn reserve(&self, tails: &[Tail], position: usize, count: usize) -> Result<Vec<Claims>, Error> {
        let counts = self
            .domains
            .iter()
            .map(|domain| domain.kind.advance_rows(position, count))
            .collect::<Vec<_>>();
        self.reserve_rows(tails, &counts)
    }

    /// The demand of a history growing at each domain's `tails` tail by
    /// `counts[domain]` rows: in every stored domain, the page demand of
    /// those rows.
    fn demands(&self, tails: &[Tail], counts: &[usize]) -> Vec<RowDemand> {
        self.history_domains()
            .map(|domain| RowDemand {
                domain,
                rows: self.page_demand(domain, tails[domain.0].end(), counts[domain.0]),
            })
            .collect()
    }

    /// The free-page rows a history of `domain` ending at `end` needs to take
    /// `count` more rows: whatever its last page cannot hold in place,
    /// rounded up to whole pages.
    fn page_demand(&self, domain: HistoryDomainId, end: Option<usize>, count: usize) -> usize {
        let domain = &self.domains[domain.0];
        layout::page_demand_rows(domain.page_rows, domain.arena.borrow().in_place(end), count)
            .unwrap_or(usize::MAX)
    }

    /// Reserve `counts[domain]` rows in every stored domain (see
    /// [`StateStore::reserve`]). A domain taking no rows does not grow, so
    /// its tail may be blocked.
    fn reserve_rows(&self, tails: &[Tail], counts: &[usize]) -> Result<Vec<Claims>, Error> {
        if self
            .domains
            .iter()
            .zip(tails)
            .zip(counts)
            .any(|((domain, &tail), &count)| count > 0 && domain.arena.borrow().tail_blocked(tail))
        {
            return Err(Error::Request(
                "a history whose last page another history continued, or may continue first, must relocate it before it grows"
                    .into(),
            ));
        }
        let mut reserved = Vec::with_capacity(self.domains.len());
        for ((domain, &count), &tail) in self.domains.iter().zip(counts).zip(tails) {
            if count == 0 {
                reserved.push(Claims::new(&domain.arena, Vec::new()));
                continue;
            }
            let after = tail.end();
            let mut arena = domain.arena.borrow_mut();
            let claimable = arena.claimable(after);
            if claimable < count {
                let required = (count as u64)
                    .checked_mul(domain.row_bytes)
                    .ok_or(LayoutError::ArithmeticOverflow("required history bytes"))?;
                let available_bytes = (claimable as u64)
                    .checked_mul(domain.row_bytes)
                    .ok_or(LayoutError::ArithmeticOverflow("available history bytes"))?;
                return Err(Error::Capacity {
                    required,
                    available_bytes,
                });
            }
            let ranges = arena.claim(after, count);
            drop(arena);
            reserved.push(Claims::new(&domain.arena, ranges));
        }
        Ok(reserved)
    }

    /// A free successor bank. Claims never grow the store: its binding
    /// right's owner provisions banks first.
    fn successor_bank(&self) -> Result<BankHandle, Error> {
        self.banks.acquire()
    }


    /// The first `rows` rows (at most a page) of a free page, as a fresh
    /// history takes them: the destination of a relocated last page. `None`
    /// without a free page.
    fn reserve_page(&self, domain: HistoryDomainId, rows: usize) -> Option<Claims> {
        let arena = &self.domains[domain.0].arena;
        if rows == 0 || rows > self.domains[domain.0].page_rows || arena.borrow().available() == 0 {
            return None;
        }
        let ranges = arena.borrow_mut().claim(None, rows);
        Some(Claims::new(arena, ranges))
    }
}

/// The rows of `ranges` (a history whose first row is at logical position
/// `start`) at positions `from` and later.
fn ranges_from(ranges: &[(usize, usize)], start: usize, from: usize) -> Vec<(usize, usize)> {
    split_ranges(ranges, from.saturating_sub(start)).1
}

/// One stored domain's logical start position paired with its row claims.
#[derive(Clone)]
struct DomainHistory {
    /// The first position this domain's history references: the trim floor,
    /// or for Window(n) at least `position - n`.
    start: usize,
    /// Claims on exactly the rows `[start, position)`, in logical order.
    claims: Claims,
}

/// An accepted sequence position, its per-domain history claims, and its
/// recurrent bank version — shared by both live [`SequenceState`] and frozen
/// [`StateCheckpoint`].
#[derive(Clone)]
struct HistorySnapshot {
    store: Rc<StateStore>,
    position: usize,
    /// The trim floor: no domain references rows before it.
    history_start: usize,
    /// Per stored domain, its logical start and row claims.
    domains: Vec<DomainHistory>,
    bank: BankHandle,
    /// Rows of `bank`'s tape that complete the accepted recurrent state: the
    /// bank holds the state `tape` rows before `position`, and the next
    /// advance replays those tape rows before its own (see
    /// [`OwnedStateAdvance::begin_rows`]). 0 after a plain advance.
    tape: usize,
}

impl HistorySnapshot {
    fn position(&self) -> usize {
        self.position
    }
    fn bank_index(&self) -> usize {
        self.bank.index()
    }
    fn tape_rows(&self) -> usize {
        self.tape
    }
    fn belongs_to(&self, store: &Rc<StateStore>) -> bool {
        Rc::ptr_eq(&self.store, store)
    }
    fn history_ranges(&self, domain: HistoryDomainId) -> Vec<(usize, usize)> {
        self.domains[domain.0].claims.ranges()
    }
    fn history_start(&self, domain: HistoryDomainId) -> usize {
        self.domains[domain.0].start
    }
}

pub struct SequenceState {
    snapshot: HistorySnapshot,
    expected_end: usize,
}
impl SequenceState {
    pub fn position(&self) -> usize {
        self.snapshot.position()
    }
    pub fn supports_unbounded_interior_fork(&self) -> bool {
        self.snapshot.store.supports_unbounded_interior_fork()
    }
    pub fn belongs_to(&self, store: &Rc<StateStore>) -> bool {
        self.snapshot.belongs_to(store)
    }

    pub fn expected_end(&self) -> usize {
        self.expected_end
    }
    /// The accepted recurrent bank: the row of every recurrent arena that
    /// holds this sequence's state.
    pub fn bank_index(&self) -> usize {
        self.snapshot.bank_index()
    }
    /// The tape rows of the accepted bank that complete this sequence's
    /// recurrent state; the next advance reads version (bank, tape).
    pub fn tape_rows(&self) -> usize {
        self.snapshot.tape_rows()
    }
    pub fn anticipate(&mut self, position: usize) -> Result<(), String> {
        if position > self.snapshot.store.context_capacity {
            return Err("anticipated position exceeds context capacity".into());
        }
        self.expected_end = self.expected_end.max(position);
        Ok(())
    }
    /// This sequence's demand for appending `rows`: in every stored domain,
    /// the whole free pages beyond what its last page holds in place of the
    /// domain's rows of that advance, for provisioning a launch's backing
    /// before its advances begin.
    pub fn demands(&self, rows: usize) -> Vec<RowDemand> {
        let counts = self
            .snapshot
            .store
            .domains
            .iter()
            .map(|domain| domain.kind.advance_rows(self.snapshot.position, rows))
            .collect::<Vec<_>>();
        self.snapshot.store.demands(&self.tails(), &counts)
    }
    /// Where this history grows, per domain.
    fn tails(&self) -> Vec<Tail> {
        self.snapshot
            .domains
            .iter()
            .map(|domain| domain.claims.tail())
            .collect()
    }
    /// The demand of `queued` rows appended behind an advance of `rows`, as
    /// steps queued behind it: what appending both needs beyond
    /// [`Self::demands`] of `rows`.
    pub fn queued_demands(&self, rows: usize, queued: usize) -> Vec<RowDemand> {
        self.demands(rows.saturating_add(queued))
            .into_iter()
            .zip(self.demands(rows))
            .map(|(both, step)| RowDemand {
                domain: both.domain,
                rows: both.rows.saturating_sub(step.rows),
            })
            .collect()
    }
    /// Free rows to back or keep for a reservation. Unlike a launch queue,
    /// a reservation can cover the entire prompt; a window prebacks only its
    /// priced bound. Launch provisioning separately covers tentative rows.
    pub fn reservation_demands(&self, rows: usize) -> Vec<RowDemand> {
        let mut demands = self.demands(rows);
        for demand in &mut demands {
            if let Some(cap) = self.snapshot.store.domains[demand.domain.0].window_reservation_rows {
                demand.rows = demand.rows.min(cap);
            }
        }
        demands
    }

    /// The rows this history references in one domain, in logical order:
    /// positions `[history_start(domain), position)` (for Block, blocks
    /// `[history_start(domain), position / rate)`).
    pub fn history_ranges(&self, domain: HistoryDomainId) -> Vec<(usize, usize)> {
        self.snapshot.history_ranges(domain)
    }
    /// Every domain's ranges, in domain order.
    pub fn domain_ranges(&self) -> Vec<Vec<(usize, usize)>> {
        self.snapshot
            .domains
            .iter()
            .map(|domain| domain.claims.ranges())
            .collect()
    }
    /// The logical position of the first row this history references in a
    /// domain (for Block, the first block).
    pub fn history_start(&self, domain: HistoryDomainId) -> usize {
        self.snapshot.history_start(domain)
    }
    /// The referenced rows of a domain at positions `from` and later: the
    /// visible rows of a query whose window begins at `from`.
    pub fn visible_ranges(&self, domain: HistoryDomainId, from: usize) -> Vec<(usize, usize)> {
        ranges_from(
            &self.history_ranges(domain),
            self.snapshot.domains[domain.0].start,
            from,
        )
    }
    /// The spans of `domain`'s accepted history.
    pub fn domain_span_count(&self, domain: HistoryDomainId) -> usize {
        self.snapshot.domains[domain.0]
            .claims
            .entry(|entry| entry.ranges.len())
    }
    /// The most spans any domain's history has.
    pub fn span_count(&self) -> usize {
        self.snapshot
            .domains
            .iter()
            .map(|domain| domain.claims.entry(|entry| entry.ranges.len()))
            .max()
            .unwrap_or(0)
    }
    /// Stop seeing rows before logical position `before` in every domain.
    /// Exactly the trimmed rows lose this sequence's reference.
    pub fn trim_history(&mut self, before: usize) -> Result<(), String> {
        if before < self.snapshot.history_start || before > self.snapshot.position {
            return Err("history trim must lie within accepted logical positions".into());
        }
        self.snapshot.history_start = before;
        self.trim();
        Ok(())
    }

    /// Release each domain's references before its first retained position:
    /// the trim floor, and for Window(n) `position - n`.
    fn trim(&mut self) {
        for (domain, history) in self
            .snapshot
            .store
            .domains
            .iter()
            .zip(&mut self.snapshot.domains)
        {
            let retained =
                domain.history_start(self.snapshot.position, self.snapshot.history_start);
            if retained > history.start {
                history.claims.drop_front(retained - history.start);
                history.start = retained;
            }
        }
    }

    /// The domains whose partial last page this history must relocate
    /// before it grows, because another history (a sibling fork) continued
    /// that page or, live, ends there too and may continue it first
    /// ([`OwnedTailRelocation`]). Siblings relocate one at a time, so the
    /// last one left keeps growing in place.
    pub fn blocked_tails(&self) -> Vec<HistoryDomainId> {
        self.snapshot
            .store
            .history_domains()
            .filter(|&domain| {
                self.snapshot.store.domains[domain.0]
                    .arena
                    .borrow()
                    .tail_blocked(self.snapshot.domains[domain.0].claims.tail())
            })
            .collect()
    }

    /// The growth relocating [`SequenceState::blocked_tails`] needs: one
    /// free page per domain.
    pub fn relocation_demands(&self) -> Vec<RowDemand> {
        self.blocked_tails()
            .into_iter()
            .map(|domain| RowDemand {
                domain,
                rows: self.snapshot.store.history_page_rows(domain),
            })
            .collect()
    }

    /// A checkpoint at this position: it references the same rows (for
    /// Window(n), rows `[position - n, position)`), which forks and resumed
    /// requests share without copying.
    pub fn checkpoint(&self) -> StateCheckpoint {
        StateCheckpoint {
            snapshot: self.snapshot.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneCopy {
    pub plane_index: usize,
    pub from: Vec<usize>,
    pub to: Vec<usize>,
}

/// Pinned slab views and row maps for one unpublished copy of a history's
/// rows ([`OwnedTailRelocation::copy`]). The caller finishes every physical
/// copy before it commits.
pub struct StoreCopy {
    store: Rc<StateStore>,
    planes: Vec<Tensor>,
    copies: Vec<PlaneCopy>,
    slab_rows: u32,
    row_capacity: usize,
}

impl StoreCopy {
    fn new(
        store: Rc<StateStore>,
        slabs: &SlabTensor,
        from: Vec<usize>,
        to: Vec<usize>,
    ) -> Result<Self, Error> {
        let planes = (0..slabs.region_count())
            .map(|index| slabs.logical_region(index))
            .collect::<Result<Vec<_>, _>>()?;
        let copies = (0..planes.len())
            .map(|plane_index| PlaneCopy {
                plane_index,
                from: from.clone(),
                to: to.clone(),
            })
            .collect();
        Ok(Self {
            store,
            planes,
            copies,
            slab_rows: u32::try_from(slabs.rows_per_slab()).expect("slab rows fit u32"),
            row_capacity: usize::try_from(slabs.logical_rows()).expect("logical rows fit usize"),
        })
    }

    pub fn belongs_to(&self, store: &Rc<StateStore>) -> bool {
        Rc::ptr_eq(&self.store, store)
    }
    pub fn planes(&self) -> &[Tensor] {
        &self.planes
    }
    pub fn copies(&self) -> &[PlaneCopy] {
        &self.copies
    }
    pub fn slab_rows(&self) -> u32 {
        self.slab_rows
    }
    pub fn row_capacity(&self) -> usize {
        self.row_capacity
    }
    pub fn rows(&self) -> usize {
        self.copies.first().map_or(0, |copy| copy.from.len())
    }
    pub fn chunk(&self, start: usize, end: usize) -> Self {
        Self {
            store: self.store.clone(),
            planes: self.planes.clone(),
            copies: self
                .copies
                .iter()
                .map(|copy| PlaneCopy {
                    plane_index: copy.plane_index,
                    from: copy.from[start..end].to_vec(),
                    to: copy.to[start..end].to_vec(),
                })
                .collect(),
            slab_rows: self.slab_rows,
            row_capacity: self.row_capacity,
        }
    }
}

pub struct StateCheckpoint {
    snapshot: HistorySnapshot,
}

impl StateCheckpoint {
    pub fn position(&self) -> usize {
        self.snapshot.position()
    }
    pub fn bank_index(&self) -> usize {
        self.snapshot.bank_index()
    }
    pub fn tape_rows(&self) -> usize {
        self.snapshot.tape_rows()
    }
    pub fn belongs_to(&self, store: &Rc<StateStore>) -> bool {
        self.snapshot.belongs_to(store)
    }
    pub fn store(&self) -> &Rc<StateStore> {
        &self.snapshot.store
    }
    pub fn history_ranges(&self, domain: HistoryDomainId) -> Vec<(usize, usize)> {
        self.snapshot.history_ranges(domain)
    }
    pub fn history_start(&self, domain: HistoryDomainId) -> usize {
        self.snapshot.history_start(domain)
    }
    /// A live sequence sharing every row this checkpoint references.
    pub fn fork(&self) -> SequenceState {
        let snapshot = self.snapshot.clone();
        for domain in &snapshot.domains {
            domain.claims.set_live(true);
        }
        let expected_end = snapshot.position;
        SequenceState {
            snapshot,
            expected_end,
        }
    }

    /// Whether this checkpoint can be forked at an interior row `position`
    /// (`0 < position < self.position()`): only pure causal KV / window states
    /// with no recurrent banks or tape, where every stored domain still holds
    /// every row a query at `position` reads.
    pub fn can_fork_interior_at(&self, position: usize) -> bool {
        if position == 0
            || position >= self.snapshot.position
            || self.snapshot.store.has_recurrent_components()
            || self.snapshot.tape != 0
        {
            return false;
        }
        self.snapshot
            .store
            .domains
            .iter()
            .zip(&self.snapshot.domains)
            .all(|(domain, history)| match domain.kind {
                HistoryDomainKind::Token | HistoryDomainKind::Shared { .. } => history.start == 0,
                HistoryDomainKind::Window { rows } => {
                    history.start <= position.saturating_sub(rows)
                }
                HistoryDomainKind::Block { rate } => history.start == 0 && position.is_multiple_of(rate),
            })
    }

    /// A live sequence sharing the first `position` rows of this checkpoint.
    /// When `position == self.position()`, this is identical to [`Self::fork`].
    /// Interior positions require [`Self::can_fork_interior_at`].
    pub fn fork_at(&self, position: usize) -> Result<SequenceState, String> {
        if position == self.snapshot.position {
            return Ok(self.fork());
        }
        if !self.can_fork_interior_at(position) {
            return Err(format!(
                "checkpoint at position {} cannot fork at interior position {position}",
                self.snapshot.position
            ));
        }
        let mut snapshot = self.snapshot.clone();
        for (domain, history) in snapshot.store.domains.iter().zip(snapshot.domains.iter_mut()) {
            let keep = match domain.kind {
                HistoryDomainKind::Block { rate } => (position - history.start) / rate,
                HistoryDomainKind::Token
                | HistoryDomainKind::Window { .. }
                | HistoryDomainKind::Shared { .. } => position - history.start,
            };
            let current = history.claims.rows();
            if keep < current {
                drop(history.claims.split_off(keep));
            }
            history.claims.set_live(true);
        }
        snapshot.position = position;
        Ok(SequenceState {
            snapshot,
            expected_end: position,
        })
    }
}
/// Publish `count` rows, one per stored domain in `claims`, whose recurrent
/// version is (`following`, `tape`), then release the rows each window
/// domain no longer references.
fn install_commit(
    state: &mut SequenceState,
    claims: Vec<Claims>,
    following: &mut BankHandle,
    tape: usize,
    count: usize,
) {
    // Appending moves references: what a checkpoint or fork sharing this
    // history's rows sees never changes.
    for (history, claims) in state.snapshot.domains.iter_mut().zip(claims) {
        history.claims.append(claims);
    }
    std::mem::swap(&mut state.snapshot.bank, following);
    state.snapshot.tape = tape;
    state.snapshot.position += count;
    state.trim();
}
