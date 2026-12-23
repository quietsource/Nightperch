//! Streamed host tables.
//!
//! A host table (`host_tables`) claims its whole byte range in system RAM:
//! every row a served model may read stays in the OS file cache. A streamed
//! table claims a row cache instead. Its steps run the graphs a host
//! table's steps run, and gather the same source bytes.
//!
//! The row cache keeps the source rows of the latest steps, one to a slot.
//! A step's rows reach its upload one of two ways, by which costs it less:
//!
//! - a step most of whose rows the cache holds assembles them in a buffer
//!   the steps share: a held row is copied from its slot, and any other is
//!   read as a host table reads it and copied into a slot;
//! - a step most of whose rows are new takes as many adjacent slots and
//!   gathers into them: a new row is read straight into its slot as a host
//!   table reads it, a held one is moved there, and the step uploads the
//!   slots themselves.
//!
//! Either way a row the cache holds is not read again, and a step of new
//! rows alone copies nothing a host table's step does not.
//!
//! The slots and the shared buffer are host pages of their own, made once
//! at import, charged as they are made to the ledger entry the load claims
//! its host tables under, and freed from it as they return to the OS: the
//! one record of their bytes.
//!
//! A table a device kernel gathers is streamed on the device instead
//! (`device_table`).
//!
//! Nothing here knows which table it streams or what its consumer computes.

use crate::host_tables::{HostTable, HostTableError};
use crate::slot_directory::SlotDirectory;
use seismic::memory::{Backed, Entry, HostBlock, PageSize, Wiring};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The rows a streamed table holds: a host table's row cache in host memory,
/// a device table's slots on the device. Many times the distinct rows a
/// conversation names, and at least the rows one step can name on every
/// backend; a table of no more rows is held whole.
pub const STREAMED_TABLE_ROWS: u64 = 16_384;

/// The rows the row cache of a streamed host table of `rows` rows holds.
pub fn cached_rows(rows: u64) -> u64 {
    rows.min(STREAMED_TABLE_ROWS)
}

/// The row cache's bytes: `len` bytes at the start of a host block charged,
/// whole pages, to the entry it was taken from.
struct CacheBytes {
    block: Backed<HostBlock>,
    len: usize,
}

impl CacheBytes {
    /// `len` zero bytes in a block of their own charged to `entry`, its
    /// whole pages, in one change.
    fn take(len: usize, entry: &Arc<dyn Entry>) -> Result<Self, HostTableError> {
        let block = Backed::take(entry, len as u64, Wiring::Pageable, |charging| {
            let block = HostBlock::allocate(len as u64, PageSize::Host).map_err(HostTableError::Unallocated)?;
            charging.took_more(block.bytes() as u64 - len as u64);
            Ok::<_, HostTableError>(block)
        })?;
        Ok(Self { block, len })
    }
}

impl std::ops::Deref for CacheBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: the block holds at least `len` bytes, backed and
        // initialized, and lives as long as `self`.
        unsafe { std::slice::from_raw_parts(self.block.base().as_ptr(), self.len) }
    }
}

impl std::ops::DerefMut for CacheBytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as `deref`; the block is this value's alone, so the
        // exclusive borrow of it is the only access.
        unsafe { std::slice::from_raw_parts_mut(self.block.base().as_ptr(), self.len) }
    }
}

/// How each batch position in a step obtains its row bytes.
#[derive(Clone, Copy)]
enum RowSource {
    /// Already resident in cache slot `slot` before this batch.
    Cached(usize),
    /// Uncached first occurrence: read from the table into this position.
    Miss,
    /// Repeat of an earlier position in the same batch: copy from `first_pos`.
    Duplicate(usize),
}

/// The source rows of the latest steps, one to a slot.
struct RowCache {
    row_bytes: usize,
    slots: SlotDirectory,
    /// The slots' rows, then the buffer steps assemble their rows in, one
    /// after another, of the most rows a step gathers.
    bytes: CacheBytes,
    /// The bytes of the slots, where the buffer begins.
    slot_bytes: usize,
}

impl RowCache {
    fn new(slots: usize, step_rows: usize, table: &HostTable, entry: &Arc<dyn Entry>) -> Result<Self, HostTableError> {
        let slot_bytes = slots * table.row_bytes();
        Ok(Self {
            row_bytes: table.row_bytes(),
            slots: SlotDirectory::new(
                table.rows(),
                slots as u64,
                1,
                crate::planning::DirectoryForm::Dense,
            ),
            bytes: CacheBytes::take(slot_bytes + step_rows * table.row_bytes(), entry)?,
            slot_bytes,
        })
    }

    /// The source bytes of `rows`, one per batch row, in batch order.
    fn gather(&mut self, table: &HostTable, rows: &[i64]) -> Result<&[u8], HostTableError> {
        let indices = rows
            .iter()
            .map(|&row| table.row_index(row))
            .collect::<Result<Vec<_>, _>>()?;
        let held = indices
            .iter()
            .filter(|&&index| self.slots.slot(index).is_some())
            .count();
        // Moving a held row costs more than assembling it, and assembling
        // a new row more than reading it into place.
        match (2 * held < indices.len())
            .then(|| self.slots.free_adjacent(indices.len()))
            .flatten()
        {
            Some(first) => self.place(table, &indices, first),
            None => self.assemble(table, &indices),
        }
    }

    /// Classify each position in `indices` as a cache hit, first-seen miss, or
    /// duplicate of an earlier position in the same batch.
    fn plan_batch(&self, indices: &[u64]) -> Vec<RowSource> {
        let mut first_seen = HashMap::with_capacity(indices.len());
        indices
            .iter()
            .enumerate()
            .map(|(pos, &index)| {
                if let Some(&earlier) = first_seen.get(&index) {
                    return RowSource::Duplicate(earlier);
                }
                first_seen.insert(index, pos);
                match self.slots.slot(index) {
                    Some(slot) => RowSource::Cached(slot as usize),
                    None => RowSource::Miss,
                }
            })
            .collect()
    }

    /// Gather `indices` into the free adjacent slots from `first`.
    fn place(
        &mut self,
        table: &HostTable,
        indices: &[u64],
        first: usize,
    ) -> Result<&[u8], HostTableError> {
        let row_bytes = self.row_bytes;
        // `[first, first + indices.len())` are free slots (`free_adjacent`), so
        // we can batch-read all distinct misses into their destination slots
        // before mutating `self.slots`: an I/O error leaves the cache untouched.
        let plan = self.plan_batch(indices);
        let window = &mut self.bytes[first * row_bytes..(first + indices.len()) * row_bytes];
        table.gather_into(
            window
                .chunks_exact_mut(row_bytes)
                .zip(indices.iter().zip(&plan))
                .filter_map(|(dst, (&index, &source))| {
                    matches!(source, RowSource::Miss).then_some((index, dst))
                }),
        )?;
        for (offset, (&index, &source)) in indices.iter().zip(&plan).enumerate() {
            let slot = first + offset;
            match source {
                RowSource::Miss => {}
                RowSource::Cached(_) => {
                    let source = self.slots.use_slot(index).expect("cached slot") as usize;
                    self.bytes.copy_within(
                        source * row_bytes..(source + 1) * row_bytes,
                        slot * row_bytes,
                    );
                    self.slots.release(source);
                }
                RowSource::Duplicate(earlier) => {
                    let earlier_slot = first + earlier;
                    self.bytes.copy_within(
                        earlier_slot * row_bytes..(earlier_slot + 1) * row_bytes,
                        slot * row_bytes,
                    );
                    if let Some(prev) = self.slots.use_slot(index) {
                        self.slots.release(prev as usize);
                    }
                }
            }
            self.slots.hold(index, slot, true);
        }
        Ok(&self.bytes[first * row_bytes..(first + indices.len()) * row_bytes])
    }

    /// Gather `indices` into the shared buffer.
    ///
    /// # Panics
    /// Where a step names more rows than the buffer holds: more than its
    /// launch's row class.
    fn assemble(&mut self, table: &HostTable, indices: &[u64]) -> Result<&[u8], HostTableError> {
        let row_bytes = self.row_bytes;
        let plan = self.plan_batch(indices);
        let (held, buffer) = self.bytes.split_at_mut(self.slot_bytes);
        let holds = buffer.len() / row_bytes;
        let assembled = buffer.get_mut(..indices.len() * row_bytes).unwrap_or_else(|| {
            panic!(
                "invariant violated: a step assembles {} rows in a buffer of {holds}",
                indices.len()
            )
        });
        // Copy currently held rows before any later miss in the batch can evict
        // them, and batch-read all distinct misses into `assembled` at depth.
        for (pos, &source) in plan.iter().enumerate() {
            if let RowSource::Cached(slot) = source {
                assembled[pos * row_bytes..(pos + 1) * row_bytes]
                    .copy_from_slice(&held[slot * row_bytes..(slot + 1) * row_bytes]);
            }
        }
        table.gather_into(
            assembled
                .chunks_exact_mut(row_bytes)
                .zip(indices.iter().zip(&plan))
                .filter_map(|(dst, (&index, &source))| {
                    matches!(source, RowSource::Miss).then_some((index, dst))
                }),
        )?;
        for (pos, (&index, &source)) in indices.iter().zip(&plan).enumerate() {
            if let RowSource::Duplicate(earlier) = source {
                assembled.copy_within(
                    earlier * row_bytes..(earlier + 1) * row_bytes,
                    pos * row_bytes,
                );
            }
            if self.slots.use_slot(index).is_some() {
                continue;
            }
            if let Some((slot, _)) = self.slots.free(|_| false) {
                held[slot * row_bytes..(slot + 1) * row_bytes]
                    .copy_from_slice(&assembled[pos * row_bytes..(pos + 1) * row_bytes]);
                self.slots.hold(index, slot, true);
            }
        }
        Ok(&*assembled)
    }
}

pub struct StreamedTable {
    table: HostTable,
    rows: Mutex<RowCache>,
}

impl StreamedTable {
    /// `table` streamed through a row cache of [`cached_rows`] rows and a
    /// buffer of `step_rows`, the most rows a step gathers, charged to
    /// `entry`: the load's host-tables claim's.
    pub fn new(table: HostTable, step_rows: usize, entry: &Arc<dyn Entry>) -> Result<Self, HostTableError> {
        let cached = cached_rows(table.rows()) as usize;
        Self::caching(table, cached, step_rows, entry)
    }

    /// `new`, with a row cache of `cached_rows` rows.
    fn caching(table: HostTable, cached_rows: usize, step_rows: usize, entry: &Arc<dyn Entry>) -> Result<Self, HostTableError> {
        Ok(Self {
            rows: Mutex::new(RowCache::new(cached_rows, step_rows, &table, entry)?),
            table,
        })
    }

    /// The table's rows.
    pub fn rows(&self) -> u64 {
        self.table.rows()
    }

    /// Hand `take` the source bytes of `rows` (table row indices, one per
    /// batch row, in batch order).
    pub fn gather<T>(
        &self,
        rows: &[i64],
        take: impl FnOnce(&[u8]) -> T,
    ) -> Result<T, HostTableError> {
        let mut cache = self.rows.lock().expect("row cache lock");
        cache.gather(&self.table, rows).map(take)
    }
}
