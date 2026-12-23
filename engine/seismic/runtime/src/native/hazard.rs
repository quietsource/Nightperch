//! The order a submission's launches need, derived from what each launch
//! reaches (`docs/seismic/execution/binding-and-workflows.md`, "Workflow
//! composition").
//!
//! A launch reaches byte ranges of allocations ([`Reach`]): each bound
//! buffer's view, and through a slab view's address table each backed slab
//! region, reading or writing them as the kernel's ABI declares. It depends
//! on an earlier launch when one of them writes bytes the other reaches
//! (read after write, write after read, write after write).
//!
//! A host port (`&host tensor`, `&host mut tensor`) is the host's access:
//! once it sees the launch, the host reads the tensor or rewrites it. The
//! device never writes a host port, but a launch whose host rewrites one is
//! ordered as its writer ([`abi::host_writes`]): it follows every earlier
//! launch that reaches those bytes, and every later one that reads them
//! follows it. A protocol the host serves while work runs is ordered by
//! these declarations alone.
//!
//! [`abi::host_writes`]: super::abi::host_writes
//!
//! A launch depends on exactly the earlier launches it conflicts with
//! ([`Order`]). [`schedule`] runs each launch at its dependency level:
//! every launch of a level completes before any launch of a later level
//! starts, and the launches of one level are independent. A launch's level
//! is one past the highest level of an earlier launch it depends on, so a
//! launch may run before earlier launches it does not depend on, never
//! before one it does. CUDA's graphs keep stream order. Timeline operations
//! bound the reordering: no launch crosses one.

use super::Dispatch;
use super::DispatchList;
use crate::api::tensor::{Records, SlabReach};
use crate::driver::Allocation;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

/// One scheduled launch inside a timeline-free segment (for Vulkan ASAP
/// barrier scheduling, [`schedule_calls`]).
#[cfg(any(test, not(target_os = "macos")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LevelLaunch {
    /// Call offset relative to `calls.start` in the [`DispatchList`], so a
    /// cached graph's schedule is independent of where its segment lies in a
    /// later submission.
    pub(crate) offset: usize,
    /// Launch ordinal within the dispatch.
    pub(crate) ordinal: usize,
    /// Whether a compute memory barrier must precede this launch (true for
    /// the first launch of every level after the first).
    pub(crate) barrier: bool,
}

/// Order the encoded non-empty launches of `calls` into ASAP hazard levels,
/// breaking at `marks` (sorted call indices inside `calls` that no launch may
/// cross). Returns the scheduled launches (with offsets relative to
/// `calls.start`) and each mark's position in that sequence (the number of
/// scheduled launches preceding the mark).
#[cfg(any(test, not(target_os = "macos")))]
pub(crate) fn schedule_calls(
    list: &impl DispatchList,
    calls: Range<usize>,
    encoded: &[Vec<bool>],
    marks: &[usize],
) -> (Vec<LevelLaunch>, Vec<usize>) {
    let base = calls.start;
    let mut out = Vec::new();
    let mut mark_positions = Vec::with_capacity(marks.len());
    let mut order = Order::default();
    let mut segment: Vec<(usize, usize, usize)> = Vec::new();
    let mut buffers = Vec::new();
    let mut reaches = Vec::new();
    let mut accesses = Vec::new();
    let mut held = marks.iter().copied().peekable();

    let flush = |segment: &mut Vec<(usize, usize, usize)>, out: &mut Vec<LevelLaunch>| {
        segment.sort_by_key(|(level, ..)| *level);
        for level in segment.chunk_by(|first, second| first.0 == second.0) {
            for (pos, &(_, offset, ordinal)) in level.iter().enumerate() {
                let barrier = pos == 0 && !out.is_empty();
                out.push(LevelLaunch { offset, ordinal, barrier });
            }
        }
        segment.clear();
    };

    for index in calls {
        if held.peek() == Some(&index) {
            flush(&mut segment, &mut out);
            order = Order::default();
            while held.next_if_eq(&index).is_some() {
                mark_positions.push(out.len());
            }
        }
        buffers.clear();
        let dispatch = list.dispatch(index, &mut buffers);
        reaches.clear();
        list.reaches(index, &mut reaches);
        accesses.clear();
        dispatch_accesses(&dispatch, &reaches, &mut accesses);
        let repeat_first = dispatch
            .kernel
            .implementation
            .repeat
            .as_ref()
            .filter(|_| dispatch.rounds > 1)
            .map(|repeat| repeat.first);
        for ordinal in dispatch.kernel.implementation.dispatch_order(dispatch.rounds) {
            let Some(launch) = dispatch.launches[ordinal]
                .filter(|launch| encoded[index][ordinal] && !launch.is_empty())
            else {
                continue;
            };
            let alone = launch.barrier.is_some() || repeat_first == Some(ordinal);
            segment.push((order.place_next(&accesses, alone), index - base, ordinal));
        }
    }
    flush(&mut segment, &mut out);
    (out, mark_positions)
}

/// One step of encoding a submission ([`schedule`]).
#[cfg(any(test, target_os = "macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scheduled {
    /// The timeline operations at a boundary (before dispatch `.0`, or after
    /// the last).
    Timelines(usize),
    /// The next `.0` launches form a level.
    Level(usize),
    /// Launch `ordinal` of dispatch `index`.
    Launch { index: usize, ordinal: usize },
}

/// `list`'s launches repeated `repetitions` times, ordered for encoding:
/// between timeline operations, the launches by level, each level in
/// submission order. Launches that do no device work (inactive, or an empty
/// grid) are left out.
#[cfg(any(test, target_os = "macos"))]
pub(crate) fn schedule(list: &impl DispatchList, repetitions: usize) -> Vec<Scheduled> {
    let mut schedule = Vec::new();
    let mut order = Order::default();
    // The open segment's launches: (level, index, ordinal), in submission
    // order.
    let mut segment = Vec::new();
    let mut buffers = Vec::new();
    let mut reaches = Vec::new();
    let mut accesses = Vec::new();
    for _ in 0..repetitions {
        for index in 0..=list.count() {
            if !list.timelines(index).is_empty() {
                order_segment(&mut segment, &mut schedule);
                order = Order::default();
                schedule.push(Scheduled::Timelines(index));
            }
            if index == list.count() {
                break;
            }
            buffers.clear();
            let dispatch = list.dispatch(index, &mut buffers);
            reaches.clear();
            list.reaches(index, &mut reaches);
            accesses.clear();
            dispatch_accesses(&dispatch, &reaches, &mut accesses);
            for ordinal in dispatch.kernel.implementation.dispatch_order(dispatch.rounds) {
                if dispatch.launches[ordinal].is_none_or(|launch| launch.is_empty()) {
                    continue;
                }
                let alone = dispatch.launches[ordinal].is_some_and(|launch| launch.barrier.is_some());
                segment.push((order.place_next(&accesses, alone), index, ordinal));
            }
        }
    }
    order_segment(&mut segment, &mut schedule);
    schedule
}

/// The schedule of a sealed-plan submission, kept with the device's replays
/// (`graph_replays`): with its plans, what every dispatch reaches up to
/// where it lies ([`relative_placement`]) fixes it, so every submission of
/// those plans placed alike, wherever its storage lies, encodes one
/// schedule, and only a change in how its reaches meet derives levels
/// again. Deriving them costs a 64k decode step up to 1.2 ms of host time
/// on an M4 Pro, above the step's resolution.
#[cfg(any(test, target_os = "macos"))]
pub(crate) struct Schedule(pub(crate) Vec<Scheduled>);

#[cfg(any(test, target_os = "macos"))]
impl super::graph_replays::RecordedGraph for Schedule {
    /// One graph, of host data alone: Metal records no launch into device
    /// memory (`GraphCost::None`), so only the schedules' count is bounded.
    fn census(&self) -> seismic_compiler::graph_cost::GraphCensus {
        seismic_compiler::graph_cost::GraphCensus { graphs: 1, ..Default::default() }
    }
    fn idle(&self) -> Result<bool, crate::api::CallError> {
        Ok(true)
    }
    /// A schedule binds nothing, so one serves every run of its shape.
    fn updates_in_flight() -> bool {
        seismic_lang::registry::BackendName::Metal.graphs_update_in_flight()
    }
}

/// Reusable scratch buffers for computing [`relative_placement_with`] and
/// [`schedule_key`] without per-step heap allocations.
#[derive(Default)]
pub(crate) struct PlacementScratch {
    first: HashMap<u64, (u64, u64)>,
    reaches: Vec<Reach>,
}

/// What fixes the order of `calls` of `list` beside their sealed plans:
/// every range each dispatch reaches, in dispatch order, as its
/// allocation's place among the allocations reached before (first reached
/// first) and its offset from that allocation's first reach, with its
/// bytes, streamed into a 256-bit digest so the key is fixed-size regardless
/// of slab count. Two placements alike in these words meet alike: each
/// allocation's reaches are the other's moved by one distance, and reaches
/// of different allocations never meet, so every dependency of one is the
/// other's ([`Order`]). A slab view's reaches name the slabs its table
/// backs.
pub(crate) fn relative_placement_with(
    scratch: &mut PlacementScratch,
    list: &impl DispatchList,
    calls: Range<usize>,
) -> [u64; 4] {
    scratch.first.clear();
    let mut digest = Sha256::new();
    let mut buf = [0u8; 32];
    for index in calls {
        scratch.reaches.clear();
        list.reaches(index, &mut scratch.reaches);
        digest.update((scratch.reaches.len() as u64).to_le_bytes());
        for reach in &scratch.reaches {
            let places = scratch.first.len() as u64;
            let (place, origin) = *scratch.first.entry(reach.allocation).or_insert((places, reach.offset));
            // Two's complement: a reach before the allocation's first lies
            // at a distance below it.
            buf[0..8].copy_from_slice(&place.to_le_bytes());
            buf[8..16].copy_from_slice(&reach.offset.wrapping_sub(origin).to_le_bytes());
            buf[16..24].copy_from_slice(&reach.bytes.to_le_bytes());
            buf[24..32].copy_from_slice(&(reach.through as u64).to_le_bytes());
            digest.update(buf);
        }
    }
    if scratch.first.capacity() > 4096 {
        scratch.first.clear();
        scratch.first.shrink_to(1024);
    }
    let hash: [u8; 32] = digest.finalize().into();
    [
        u64::from_le_bytes(hash[0..8].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[8..16].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[16..24].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[24..32].try_into().expect("8 bytes")),
    ]
}

/// Fixed-size cache key for a Metal sealed-plan submission's schedule:
/// its first plan id followed by a 256-bit digest of all plan ids,
/// repetition count, and relative placement.
#[cfg(any(test, target_os = "macos"))]
pub(crate) fn schedule_key(
    scratch: &mut PlacementScratch,
    runs: &[super::PlanRun],
    repetitions: usize,
    list: &impl DispatchList,
) -> [u64; 5] {
    let placement = relative_placement_with(scratch, list, 0..list.count());
    let mut digest = Sha256::new();
    digest.update((runs.len() as u64).to_le_bytes());
    for run in runs {
        digest.update(run.plan.to_le_bytes());
    }
    digest.update((repetitions as u64).to_le_bytes());
    for word in placement {
        digest.update(word.to_le_bytes());
    }
    let hash: [u8; 32] = digest.finalize().into();
    [
        runs.first().map_or(0, |run| run.plan),
        u64::from_le_bytes(hash[0..8].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[8..16].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[16..24].try_into().expect("8 bytes")),
        u64::from_le_bytes(hash[24..32].try_into().expect("8 bytes")),
    ]
}

/// Append `segment`'s launches to `schedule` level by level, each level in
/// submission order, and empty it.
#[cfg(any(test, target_os = "macos"))]
fn order_segment(segment: &mut Vec<(usize, usize, usize)>, schedule: &mut Vec<Scheduled>) {
    // Stable: a level keeps submission order.
    segment.sort_by_key(|(level, ..)| *level);
    for level in segment.chunk_by(|first, second| first.0 == second.0) {
        schedule.push(Scheduled::Level(level.len()));
        schedule.extend(
            level
                .iter()
                .map(|&(_, index, ordinal)| Scheduled::Launch { index, ordinal }),
        );
    }
    segment.clear();
}

/// How a launch reaches bytes through one of its buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Through {
    /// The bound view itself.
    Binding,
    /// A slab view's address-table entries, its native binding, which the
    /// launch only reads.
    Table,
    /// A backed slab region, or a record port's records, reached by the
    /// addresses its table holds.
    Slab,
}

impl SlabReach {
    /// The reaches of buffer `buffer`, bound to this slab view's bytes
    /// `[offset, offset + bytes)` through its table, whose entry 0 is at
    /// `table_offset` of `table`, into `reaches`: the entries of the slots
    /// holding them, and the slab bytes that hold them
    /// ([`SlabReach::bytes`]).
    pub(crate) fn extend(
        &self,
        buffer: usize,
        table: &Allocation,
        table_offset: u64,
        offset: u64,
        bytes: u64,
        reaches: &mut Vec<Reach>,
    ) {
        use seismic_lang::registry::record_table_entry;
        let slots = self.slots(offset, bytes);
        reaches.push(Reach {
            buffer,
            allocation: table.identity(),
            offset: table_offset + record_table_entry(slots.start as u64),
            bytes: record_table_entry(slots.len() as u64),
            through: Through::Table,
        });
        reaches.extend(self.bytes(offset, bytes).map(|(allocation, range)| Reach {
            buffer,
            allocation,
            offset: range.start,
            bytes: range.end - range.start,
            through: Through::Slab,
        }));
    }

    /// O(1) summary of [`Self::extend`] when no non-slab binding in the
    /// submission touches this view's pool access group (`table`):
    /// - 1 `Through::Table` reach for the address-table entries,
    /// - 0 or 1 exact physical `Through::Slab` reach for any leading lent
    ///   slots (which lie contiguously in their lender allocation, so plain
    ///   views or other slab views aliasing the lender order against them
    ///   exactly), and
    /// - 0 or 1 logical `Through::Slab` reach over the pool-backed suffix in
    ///   `self.logical_allocation`.
    pub(crate) fn extend_logical(
        &self,
        buffer: usize,
        table: &Allocation,
        table_offset: u64,
        offset: u64,
        bytes: u64,
        reaches: &mut Vec<Reach>,
    ) {
        use seismic_lang::registry::record_table_entry;
        let slots = self.slots(offset, bytes);
        reaches.push(Reach {
            buffer,
            allocation: table.identity(),
            offset: table_offset + record_table_entry(slots.start as u64),
            bytes: record_table_entry(slots.len() as u64),
            through: Through::Table,
        });
        let end = offset + bytes;
        let pool_start = match self.lent_region {
            Some((lender_id, lender_base, lent_bytes)) => {
                let lent_end = end.min(lent_bytes);
                if offset < lent_end {
                    reaches.push(Reach {
                        buffer,
                        allocation: lender_id,
                        offset: lender_base + offset,
                        bytes: lent_end - offset,
                        through: Through::Slab,
                    });
                }
                offset.max(lent_bytes)
            }
            None => offset,
        };
        if pool_start < end {
            let pool_slots = self.slots(pool_start, end - pool_start);
            if self.any_backed(pool_slots) {
                reaches.push(Reach {
                    buffer,
                    allocation: self.logical_allocation,
                    offset: self.first_slot as u64 * self.slab_bytes + pool_start,
                    bytes: end - pool_start,
                    through: Through::Slab,
                });
            }
        }
    }

    /// The reaches of the whole view, as [`Self::extend`].
    pub(crate) fn extend_whole(&self, buffer: usize, table: &Allocation, table_offset: u64, reaches: &mut Vec<Reach>) {
        self.extend(buffer, table, table_offset, 0, self.slot_count as u64 * self.slab_bytes, reaches);
    }
}

impl Records {
    /// The reach of buffer `buffer`, bound to the table entries of records
    /// `[first, first + count)` of this view, which lie in storage of their
    /// own (a slab view's lie wherever its slabs do: its [`SlabReach`]): the
    /// bytes the records span, reached by their addresses. The entries
    /// themselves order nothing: device work only reads a record table (the
    /// host writes it).
    pub(crate) fn extend(
        &self,
        buffer: usize,
        first: u64,
        count: u64,
        reaches: &mut Vec<Reach>,
    ) {
        let (storage, start) = self
            .storage
            .as_ref()
            .expect("a slab view's records are reached through its slab reach");
        reaches.push(Reach {
            buffer,
            allocation: storage.identity(),
            offset: start + first * self.record,
            bytes: count * self.record,
            through: Through::Slab,
        });
    }
}

/// Bytes one launch reaches through its buffer `buffer` (ABI order).
#[derive(Clone, Copy)]
pub(crate) struct Reach {
    pub(crate) buffer: usize,
    /// [`Allocation::identity`].
    pub(crate) allocation: u64,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
    pub(crate) through: Through,
}

/// What one launch reaches of one allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Access {
    /// [`Allocation::identity`].
    allocation: u64,
    bytes: Range<u64>,
    write: bool,
}

impl Access {
    fn of(allocation: u64, offset: u64, bytes: u64, write: bool) -> Self {
        Self {
            allocation,
            bytes: offset..offset.checked_add(bytes).expect("a reached range's end fits u64"),
            write,
        }
    }
}

/// What every launch of `dispatch` reaches, into `accesses`: its `reaches`,
/// written as the kernel's ABI writes their buffers or its host rewrites
/// them, and its scalar-result slots when the kernel publishes scalars.
///
/// Its reaches are the bytes it binds (a slab view's, those its site
/// binds), never the whole view; binding refuses any two of them with a
/// written side that share a byte ([`exclusive_pairs`]).
///
/// [`exclusive_pairs`]: crate::api::tensor::exclusive_pairs
pub(crate) fn dispatch_accesses(
    dispatch: &Dispatch<'_>,
    reaches: &[Reach],
    accesses: &mut Vec<Access>,
) {
    let kernel = dispatch.kernel;
    accesses.extend(reaches.iter().map(|reach| {
        let write = kernel.writes(reach.buffer) && reach.through != Through::Table;
        Access::of(reach.allocation, reach.offset, reach.bytes, write)
    }));
    if let Some(scalars) = &kernel.scalars {
        accesses.push(Access::of(scalars.slots.identity(), 0, scalars.bytes(), true));
    }
}

/// Disjoint non-empty half-open byte intervals `[start, end)` mapped to their
/// maximum launch level (`start -> (end, level)`), supporting O(log K) overlap
/// queries and updates across large slab views instead of O(N) linear scans.
#[derive(Default)]
struct IntervalLevels {
    intervals: BTreeMap<u64, (u64, usize)>,
}

impl IntervalLevels {
    /// Maximum level among all stored intervals meeting `range`.
    fn max_overlap(&self, range: &Range<u64>) -> Option<usize> {
        if range.is_empty() || self.intervals.is_empty() {
            return None;
        }
        let mut best = None;
        if let Some((_, &(end, level))) = self.intervals.range(..range.start).next_back() {
            if end > range.start {
                best = Some(level);
            }
        }
        for (_, &(_, level)) in self.intervals.range(range.start..range.end) {
            best = Some(best.map_or(level, |b| b.max(level)));
        }
        best
    }

    /// Append every stored value whose interval meets `range` into `into`.
    fn collect_overlap(&self, range: &Range<u64>, into: &mut Vec<usize>) {
        if range.is_empty() || self.intervals.is_empty() {
            return;
        }
        if let Some((_, &(end, value))) = self.intervals.range(..range.start).next_back() {
            if end > range.start {
                into.push(value);
            }
        }
        for (_, &(_, value)) in self.intervals.range(range.start..range.end) {
            into.push(value);
        }
    }

    /// Remove `range` from the stored intervals, splitting any interval that
    /// extends past either end.
    fn clear(&mut self, range: &Range<u64>) {
        if range.is_empty() || self.intervals.is_empty() {
            return;
        }
        let mut suffix = None;
        if let Some((&start, &(end, level))) = self.intervals.range(..range.start).next_back() {
            if end > range.start {
                self.intervals.insert(start, (range.start, level));
                if end > range.end {
                    suffix = Some((range.end, end, level));
                }
            }
        }
        let keys: Vec<u64> = self
            .intervals
            .range(range.start..range.end)
            .map(|(&k, _)| k)
            .collect();
        for key in keys {
            let (end, level) = self.intervals.remove(&key).expect("key from range");
            if end > range.end {
                suffix = Some((range.end, end, level));
            }
        }
        if let Some((s, e, level)) = suffix {
            self.intervals.insert(s, (e, level));
        }
    }

    /// Replace `range` with `level` (for a write, which supersedes every
    /// earlier access to those bytes).
    fn set(&mut self, range: Range<u64>, level: usize) {
        if range.is_empty() {
            return;
        }
        if let Some(entry) = self.intervals.get_mut(&range.start) {
            if entry.0 == range.end {
                entry.1 = level;
                return;
            }
        }
        self.clear(&range);
        self.intervals.insert(range.start, (range.end, level));
    }

    /// Raise every byte in `range` to at least `level` (for a read, preserving
    /// higher levels on any sub-range already read at a deeper level).
    fn raise(&mut self, range: Range<u64>, level: usize) {
        if range.is_empty() {
            return;
        }
        if let Some(entry) = self.intervals.get_mut(&range.start) {
            if entry.0 == range.end {
                entry.1 = entry.1.max(level);
                return;
            }
        }
        let mut overlapping = Vec::new();
        if let Some((&start, &(end, old))) = self.intervals.range(..range.start).next_back() {
            if end > range.start {
                overlapping.push((start, end, old));
            }
        }
        for (&start, &(end, old)) in self.intervals.range(range.start..range.end) {
            overlapping.push((start, end, old));
        }
        if overlapping.is_empty() {
            self.intervals.insert(range.start, (range.end, level));
            return;
        }
        if overlapping.len() == 1
            && overlapping[0].0 <= range.start
            && overlapping[0].1 >= range.end
            && overlapping[0].2 >= level
        {
            return;
        }
        for &(start, _, _) in &overlapping {
            self.intervals.remove(&start);
        }
        let mut cursor = range.start;
        for (start, end, old) in overlapping {
            if start < range.start {
                self.intervals.insert(start, (range.start, old));
            }
            let ov_start = start.max(range.start);
            let ov_end = end.min(range.end);
            if cursor < ov_start {
                self.intervals.insert(cursor, (ov_start, level));
            }
            self.intervals.insert(ov_start, (ov_end, old.max(level)));
            cursor = ov_end;
            if end > range.end {
                self.intervals.insert(range.end, (end, old));
            }
        }
        if cursor < range.end {
            self.intervals.insert(cursor, (range.end, level));
        }
    }
}

/// The ranges of one allocation earlier launches of the segment reached that
/// a later launch can still depend on. A later read depends on the writes
/// it meets; a later write on the reads and writes. A write supersedes every
/// earlier read and write of its bytes.
#[derive(Default)]
struct Allocated {
    reads: IntervalLevels,
    writes: IntervalLevels,
}

/// The levels of one segment's launches, in submission order ([`schedule`]).
#[derive(Default)]
pub(crate) struct Order {
    reached: HashMap<u64, Allocated>,
    /// One past the highest level placed.
    top: usize,
    /// The lowest level a later launch may take: one past the last resident
    /// launch's.
    floor: usize,
}

impl Order {
    /// Place the next launch, which reaches `accesses`: its level, one past
    /// the highest of its conflicting earlier launches' (0 with none), and
    /// past the last resident launch's. An `alone` (resident) launch takes a
    /// level above every placed one, and no later launch shares it.
    pub(crate) fn place_next(&mut self, accesses: &[Access], alone: bool) -> usize {
        let mut needed = 0usize;
        for access in accesses {
            let Some(allocated) = self.reached.get(&access.allocation) else {
                continue;
            };
            if let Some(level) = allocated.writes.max_overlap(&access.bytes) {
                needed = needed.max(level + 1);
            }
            if access.write {
                if let Some(level) = allocated.reads.max_overlap(&access.bytes) {
                    needed = needed.max(level + 1);
                }
            }
        }
        let level = if alone { needed.max(self.top) } else { needed.max(self.floor) };
        if alone {
            self.floor = level + 1;
        }
        self.top = self.top.max(level + 1);
        for access in accesses {
            let allocated = self.reached.entry(access.allocation).or_default();
            if access.write {
                allocated.reads.clear(&access.bytes);
                allocated.writes.set(access.bytes.clone(), level);
            } else {
                allocated.reads.raise(access.bytes.clone(), level);
            }
        }
        level
    }
}

/// Disjoint non-empty half-open byte intervals `[start, end)` mapped to the
/// set of concurrent reader node indices since the last write to those bytes.
#[derive(Default)]
struct IntervalNodes {
    intervals: BTreeMap<u64, (u64, Vec<usize>)>,
}

impl IntervalNodes {
    /// Append every reader node index whose interval meets `range` into `into`.
    fn collect_overlap(&self, range: &Range<u64>, into: &mut Vec<usize>) {
        if range.is_empty() || self.intervals.is_empty() {
            return;
        }
        if let Some((_, (end, nodes))) = self.intervals.range(..range.start).next_back() {
            if *end > range.start {
                into.extend_from_slice(nodes);
            }
        }
        for (_, (_, nodes)) in self.intervals.range(range.start..range.end) {
            into.extend_from_slice(nodes);
        }
    }

    /// Remove `range` from the stored intervals, splitting any interval that
    /// extends past either end.
    fn clear(&mut self, range: &Range<u64>) {
        if range.is_empty() || self.intervals.is_empty() {
            return;
        }
        let mut suffix = None;
        if let Some((&start, (end, nodes))) = self.intervals.range(..range.start).next_back() {
            if *end > range.start {
                let end = *end;
                let nodes = nodes.clone();
                if end > range.end {
                    suffix = Some((range.end, end, nodes.clone()));
                }
                self.intervals.insert(start, (range.start, nodes));
            }
        }
        let keys: Vec<u64> = self
            .intervals
            .range(range.start..range.end)
            .map(|(&k, _)| k)
            .collect();
        for key in keys {
            let (end, nodes) = self.intervals.remove(&key).expect("key from range");
            if end > range.end {
                suffix = Some((range.end, end, nodes));
            }
        }
        if let Some((s, e, nodes)) = suffix {
            self.intervals.insert(s, (e, nodes));
        }
    }

    /// Record `node` as a concurrent reader of every byte in `range`.
    fn add(&mut self, range: Range<u64>, node: usize) {
        if range.is_empty() {
            return;
        }
        if let Some((end, nodes)) = self.intervals.get_mut(&range.start) {
            if *end == range.end {
                if nodes.last() != Some(&node) && !nodes.contains(&node) {
                    nodes.push(node);
                }
                return;
            }
        }
        let mut overlapping = Vec::new();
        if let Some((&start, (end, nodes))) = self.intervals.range(..range.start).next_back() {
            if *end > range.start {
                overlapping.push((start, *end, nodes.clone()));
            }
        }
        for (&start, (end, nodes)) in self.intervals.range(range.start..range.end) {
            overlapping.push((start, *end, nodes.clone()));
        }
        if overlapping.is_empty() {
            self.intervals.insert(range.start, (range.end, vec![node]));
            return;
        }
        for &(start, _, _) in &overlapping {
            self.intervals.remove(&start);
        }
        let mut cursor = range.start;
        for (start, end, mut old) in overlapping {
            if start < range.start {
                self.intervals.insert(start, (range.start, old.clone()));
            }
            let ov_start = start.max(range.start);
            let ov_end = end.min(range.end);
            if cursor < ov_start {
                self.intervals.insert(cursor, (ov_start, vec![node]));
            }
            if end > range.end {
                self.intervals.insert(range.end, (end, old.clone()));
            }
            if old.last() != Some(&node) && !old.contains(&node) {
                old.push(node);
            }
            self.intervals.insert(ov_start, (ov_end, old));
            cursor = ov_end;
        }
        if cursor < range.end {
            self.intervals.insert(cursor, (range.end, vec![node]));
        }
    }
}

#[derive(Default)]
struct DagAllocated {
    reads: IntervalNodes,
    writes: IntervalLevels,
}

/// Exact transitively-reduced buffer-hazard DAG of one segment's launches
/// (for CUDA graphs, where `DirectGraphBuilder::launch` accepts arbitrary
/// `after: &[usize]` predecessor edges).
#[derive(Default)]
pub(crate) struct DagOrder {
    reached: HashMap<u64, DagAllocated>,
    /// Current sink node indices in the open segment (no outgoing edges yet).
    sinks: Vec<usize>,
    /// Most recent `alone` (resident/barrier) node in the open segment.
    floor: Option<usize>,
    /// Node index of the first node placed in the open segment.
    segment_base: usize,
    /// Per-node transitive ancestor bitsets (indexed by `node - segment_base`).
    ancestors: Vec<Vec<u64>>,
}

impl DagOrder {
    /// Reset hazard state at a timeline or mark barrier before `next_node`.
    pub(crate) fn reset(&mut self, next_node: usize) {
        self.reached.clear();
        self.sinks.clear();
        self.floor = None;
        self.segment_base = next_node;
        self.ancestors.clear();
    }

    /// Place `node` (which must be `segment_base + placed_in_segment`), writing
    /// its minimal transitively-reduced predecessor node indices into `after`.
    ///
    /// - RAW: depends on the latest writer of any overlapping byte range.
    /// - WAR: depends on every concurrent reader since the last write.
    /// - WAW: depends on the latest writer of any overlapping byte range.
    /// - `alone`: depends on every current sink; clears prior reaches and
    ///   becomes the floor for subsequent launches without data predecessors.
    pub(crate) fn place_next(
        &mut self,
        node: usize,
        accesses: &[Access],
        alone: bool,
        after: &mut Vec<usize>,
    ) {
        debug_assert_eq!(
            node,
            self.segment_base + self.ancestors.len(),
            "DagOrder nodes in a segment are placed sequentially"
        );
        after.clear();
        if alone {
            after.extend_from_slice(&self.sinks);
            after.sort_unstable();
            self.reached.clear();
            self.floor = Some(node);
            self.sinks.clear();
            self.sinks.push(node);
        } else {
            self.collect_hazard_after(accesses, self.floor, self.segment_base, after);
            self.sinks.retain(|s| !after.contains(s));
            self.sinks.push(node);
            self.record_accesses(node, accesses);
        }
        self.push_ancestors(node, after);
    }

    /// Place `node` in a multi-lane DAG where RAW/WAR/WAW hazards are tracked
    /// globally across shared mutable allocations while `alone` barriers
    /// (`scope_floor` / `scope_sinks`) remain scoped strictly to the owning run
    /// so independent lanes never inherit false cross-lane barriers.
    pub(crate) fn place_next_scoped(
        &mut self,
        node: usize,
        accesses: &[Access],
        alone: bool,
        scope_base: usize,
        scope_floor: &mut Option<usize>,
        scope_sinks: &mut Vec<usize>,
        after: &mut Vec<usize>,
    ) {
        debug_assert_eq!(
            node,
            self.segment_base + self.ancestors.len(),
            "DagOrder nodes in a segment are placed sequentially"
        );
        after.clear();
        self.collect_hazard_after(accesses, None, scope_base, after);
        if alone {
            after.extend_from_slice(scope_sinks);
            self.sort_and_reduce_after(after);
            *scope_floor = Some(node);
            scope_sinks.clear();
            scope_sinks.push(node);
            self.sinks.retain(|s| !after.contains(s));
            self.sinks.push(node);
        } else {
            if let Some(floor) = *scope_floor {
                if !after.iter().any(|&p| p >= scope_base) && !after.contains(&floor) {
                    after.push(floor);
                    self.sort_and_reduce_after(after);
                }
            }
            scope_sinks.retain(|s| !after.contains(s));
            scope_sinks.push(node);
            self.sinks.retain(|s| !after.contains(s));
            self.sinks.push(node);
        }
        self.record_accesses(node, accesses);
        self.push_ancestors(node, after);
    }

    fn collect_hazard_after(
        &self,
        accesses: &[Access],
        floor: Option<usize>,
        _scope_base: usize,
        after: &mut Vec<usize>,
    ) {
        for access in accesses {
            let Some(allocated) = self.reached.get(&access.allocation) else {
                continue;
            };
            allocated.writes.collect_overlap(&access.bytes, after);
            if access.write {
                allocated.reads.collect_overlap(&access.bytes, after);
            }
        }
        self.sort_and_reduce_after(after);
        if after.is_empty() {
            if let Some(floor) = floor {
                after.push(floor);
            }
        }
    }

    fn sort_and_reduce_after(&self, after: &mut Vec<usize>) {
        after.sort_unstable();
        after.dedup();
        // Transitive reduction: drop `p` if any later predecessor `q > p`
        // already has `p` as a transitive ancestor. This keeps minimal
        // edges and preserves single-predecessor PDL chains.
        if after.len() > 1 {
            let base = self.segment_base;
            let mut reduced = Vec::with_capacity(after.len());
            for (i, &p) in after.iter().enumerate() {
                let p_rel = p - base;
                let p_word = p_rel / 64;
                let p_bit = 1u64 << (p_rel % 64);
                let covered = after[i + 1..].iter().any(|&q| {
                    let anc = &self.ancestors[q - base];
                    anc.get(p_word).is_some_and(|&w| w & p_bit != 0)
                });
                if !covered {
                    reduced.push(p);
                }
            }
            *after = reduced;
        }
    }

    fn record_accesses(&mut self, node: usize, accesses: &[Access]) {
        for access in accesses {
            let allocated = self.reached.entry(access.allocation).or_default();
            if access.write {
                allocated.reads.clear(&access.bytes);
                allocated.writes.set(access.bytes.clone(), node);
            } else {
                allocated.reads.add(access.bytes.clone(), node);
            }
        }
    }

    fn push_ancestors(&mut self, node: usize, after: &[usize]) {
        let rel = node - self.segment_base;
        let words = (rel + 64) / 64;
        let mut anc = vec![0u64; words];
        for &p in after {
            let p_rel = p - self.segment_base;
            anc[p_rel / 64] |= 1u64 << (p_rel % 64);
            for (dst, &src) in anc.iter_mut().zip(&self.ancestors[p_rel]) {
                *dst |= src;
            }
        }
        self.ancestors.push(anc);
    }
}
