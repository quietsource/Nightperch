//! Which of a fixed number of slots holds each row of a table.
//!
//! A slot holds one row tile: the rows a storage lays out together (one row
//! for a host cache and for most device storage). The directory gives every
//! held row its slot, and frees slots by a clock: it takes the next slot
//! whose tile was not used since it last passed, and passes over a used one
//! once.
//!
//! The directory is also the device's: a reader finds a row's slot in it
//! (`gathered_row`, target.seismic) in one of two forms (`DirectoryForm`),
//! and the host writes the entries that changed (`take_changes`).
//!
//! It serves the row cache and the value slots of a streamed host table
//! (`streamed_table`) and the slots of a device table (`device_table`).

use crate::planning::DirectoryForm;

/// A hashed directory's empty bucket, which ends a probe.
const EMPTY: i32 = -1;
/// A hashed directory's bucket whose row left, which a probe passes.
const TOMBSTONE: i32 = -2;
/// Sentinel in `SlotDirectory::tile` indicating that a slot tile holds no table tile.
/// Valid table row indices are strictly less than `u32::MAX` (in fact `<= i32::MAX`).
const NO_TILE: u32 = u32::MAX;

/// Compact fixed-length bitset backed by `Vec<u64>` (1 bit per slot instead of 1 byte).
pub(crate) struct BitSet {
    words: Vec<u64>,
    len: usize,
}

impl BitSet {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            words: vec![0u64; len.div_ceil(64)],
            len,
        }
    }

    #[inline]
    pub(crate) fn get(&self, index: usize) -> bool {
        assert!(index < self.len, "bitset index {index} out of bounds for len {}", self.len);
        (self.words[index >> 6] & (1u64 << (index & 63))) != 0
    }

    #[inline]
    pub(crate) fn set(&mut self, index: usize) {
        assert!(index < self.len, "bitset index {index} out of bounds for len {}", self.len);
        self.words[index >> 6] |= 1u64 << (index & 63);
    }

    #[inline]
    pub(crate) fn clear(&mut self, index: usize) {
        assert!(index < self.len, "bitset index {index} out of bounds for len {}", self.len);
        self.words[index >> 6] &= !(1u64 << (index & 63));
    }

    #[inline]
    pub(crate) fn set_to(&mut self, index: usize, value: bool) {
        if value {
            self.set(index);
        } else {
            self.clear(index);
        }
    }

    #[inline]
    pub(crate) fn or_assign(&mut self, index: usize, value: bool) {
        if value {
            self.set(index);
        }
    }

    #[inline]
    pub(crate) fn take(&mut self, index: usize) -> bool {
        assert!(index < self.len, "bitset index {index} out of bounds for len {}", self.len);
        let word = &mut self.words[index >> 6];
        let mask = 1u64 << (index & 63);
        let was = (*word & mask) != 0;
        *word &= !mask;
        was
    }
}

/// The bucket a hashed directory of `buckets` (a power of two) probes first
/// for `row`: murmur3's 32-bit finalizer, as `gathered_bucket`
/// (target.seismic) computes it.
pub(crate) fn bucket(row: i32, buckets: usize) -> usize {
    hash(row) as usize & (buckets - 1)
}

/// Murmur3's 32-bit finalizer of `row`.
pub(crate) fn hash(row: i32) -> u32 {
    let mut h = row as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// Every held row's slot, as the device reads it.
enum Entries {
    /// Per table row, its slot or -1. `changed`: the rows from the first to
    /// the last whose entry changed since the changes were last taken.
    Dense {
        slot: Vec<i32>,
        changed: Option<(u64, u64)>,
    },
    /// Linearly probed (row, slot) buckets, a power of two at least twice
    /// the slots. `changed`: the buckets written since the changes were
    /// last taken.
    Hashed {
        buckets: Vec<[i32; 2]>,
        held: usize,
        tombstones: usize,
        changed: Vec<usize>,
    },
}

impl Entries {
    fn slot(&self, row: u64) -> Option<u64> {
        let slot = match self {
            Self::Dense { slot, .. } => *slot.get(usize::try_from(row).ok()?)?,
            Self::Hashed { buckets, .. } => buckets[Self::find(buckets, row)?][1],
        };
        u64::try_from(slot).ok()
    }

    /// The bucket holding `row`.
    fn find(buckets: &[[i32; 2]], row: u64) -> Option<usize> {
        let key = i32::try_from(row).ok()?;
        let mut probe = bucket(key, buckets.len());
        for _ in 0..buckets.len() {
            match buckets[probe][0] {
                found if found == key => return Some(probe),
                EMPTY => return None,
                _ => probe = (probe + 1) & (buckets.len() - 1),
            }
        }
        None
    }

    fn set(&mut self, row: u64, held: i32) {
        match self {
            Self::Dense { slot, changed } => {
                slot[row as usize] = held;
                *changed = Some(changed.map_or((row, row + 1), |(low, high)| {
                    (low.min(row), high.max(row + 1))
                }));
            }
            Self::Hashed {
                buckets,
                held: count,
                tombstones,
                changed,
            } => {
                let key = i32::try_from(row).expect("a hashed table's rows are I32");
                match (Self::find(buckets, row), held >= 0) {
                    (Some(at), true) => buckets[at][1] = held,
                    (Some(at), false) => {
                        // The row leaves; probes pass its bucket still.
                        buckets[at] = [TOMBSTONE, EMPTY];
                        *count -= 1;
                        *tombstones += 1;
                        changed.push(at);
                    }
                    (None, false) => {}
                    (None, true) => {
                        // The first bucket from the row's own that holds no
                        // row: a tombstone the probe passes, or the empty
                        // bucket that ends it.
                        let mut probe = bucket(key, buckets.len());
                        while buckets[probe][0] >= 0 {
                            probe = (probe + 1) & (buckets.len() - 1);
                        }
                        if buckets[probe][0] == TOMBSTONE {
                            *tombstones -= 1;
                        }
                        buckets[probe] = [key, held];
                        *count += 1;
                        changed.push(probe);
                    }
                }
            }
        }
    }
}

pub(crate) struct SlotDirectory {
    /// Rows of the table.
    rows: u64,
    /// Rows of one tile.
    tile_rows: u64,
    entries: Entries,
    /// Per tile of slots, the first row of the table tile it holds, or
    /// `NO_TILE` (`u32::MAX`) when empty.
    tile: Vec<u32>,
    /// Per tile of slots, whether its tile was used since the clock last
    /// passed it.
    used: BitSet,
    /// The tile of slots the clock looks at next. The clock turns from the
    /// last tile of slots in use toward the first, so that of slots filled in
    /// order of value, first to last, it reaches the least valuable first.
    hand: usize,
    /// The leading tiles of slots in use; the others hold nothing.
    active: usize,
}

impl SlotDirectory {
    /// A directory of `rows` table rows over `slots` slots, both whole tiles
    /// of `tile_rows` rows, in `form`. A hashed directory's rows are I32.
    pub fn new(rows: u64, slots: u64, tile_rows: u64, form: DirectoryForm) -> Self {
        assert!(
            rows < u32::MAX as u64,
            "SlotDirectory rows ({rows}) must fit in u32 excluding NO_TILE sentinel"
        );
        let slot_tiles = (slots / tile_rows) as usize;
        let entries = match form {
            DirectoryForm::Dense => Entries::Dense {
                slot: vec![EMPTY; rows as usize],
                changed: None,
            },
            DirectoryForm::Hashed => Entries::Hashed {
                buckets: vec![[EMPTY, EMPTY]; form.entries(rows, slots) as usize],
                held: 0,
                tombstones: 0,
                changed: Vec::new(),
            },
        };
        Self {
            rows,
            tile_rows,
            entries,
            tile: vec![NO_TILE; slot_tiles],
            used: BitSet::new(slot_tiles),
            hand: slot_tiles.saturating_sub(1),
            active: slot_tiles,
        }
    }

    /// Use the leading `tiles` tiles of slots, at most every one: a tile
    /// past them is released.
    pub fn limit(&mut self, tiles: usize) {
        let tiles = tiles.min(self.tile.len());
        for tile in tiles..self.active {
            self.release(tile);
        }
        self.active = tiles;
        self.hand = tiles.saturating_sub(1);
    }

    pub fn tile_rows(&self) -> u64 {
        self.tile_rows
    }

    /// Whether `row` is a row of the table.
    pub fn has_row(&self, row: u64) -> bool {
        row < self.rows
    }

    /// The slot holding `row`; `None` of a row not held or outside the table.
    pub fn slot(&self, row: u64) -> Option<u64> {
        self.entries.slot(row)
    }

    /// The slot holding `row`, whose tile is used from here on.
    pub fn use_slot(&mut self, row: u64) -> Option<u64> {
        let slot = self.slot(row)?;
        self.used.set((slot / self.tile_rows) as usize);
        Some(slot)
    }

    /// The first row of the table tile the tile of slots `slot_tile` holds.
    pub fn held(&self, slot_tile: usize) -> Option<u64> {
        let first = self.tile[slot_tile];
        (first != NO_TILE).then_some(u64::from(first))
    }

    /// Every entry of the directory as the device holds it, little-endian
    /// I32, and the entries that changed since are none.
    pub fn entry_bytes(&mut self) -> Vec<u8> {
        match &mut self.entries {
            Entries::Dense { slot, changed } => {
                *changed = None;
                slot.iter().flat_map(|slot| slot.to_le_bytes()).collect()
            }
            Entries::Hashed {
                buckets, changed, ..
            } => {
                changed.clear();
                buckets.iter().flatten().flat_map(|field| field.to_le_bytes()).collect()
            }
        }
    }

    /// The entries that changed since the changes were last taken, as runs
    /// of adjacent entries: the first entry of each run and its bytes,
    /// little-endian I32, ascending. A dense directory's changes are one run
    /// from the first changed row to the last.
    pub fn take_changes(&mut self) -> Vec<(u64, Vec<u8>)> {
        match &mut self.entries {
            Entries::Dense { slot, changed } => changed
                .take()
                .map(|(low, high)| {
                    let bytes = slot[low as usize..high as usize]
                        .iter()
                        .flat_map(|slot| slot.to_le_bytes())
                        .collect();
                    (low, bytes)
                })
                .into_iter()
                .collect(),
            Entries::Hashed {
                buckets, changed, ..
            } => {
                // Buckets a few apart are written together.
                const GAP: usize = 16;
                let mut changed = std::mem::take(changed);
                changed.sort_unstable();
                changed.dedup();
                let mut runs = Vec::new();
                let mut at = 0;
                while at < changed.len() {
                    let mut end = at + 1;
                    while end < changed.len() && changed[end] - changed[end - 1] <= GAP {
                        end += 1;
                    }
                    let (first, last) = (changed[at], changed[end - 1]);
                    let bytes = buckets[first..=last]
                        .iter()
                        .flatten()
                        .flat_map(|field| field.to_le_bytes())
                        .collect();
                    runs.push((first as u64, bytes));
                    at = end;
                }
                runs
            }
        }
    }

    /// Whether a hashed directory's tombstones lengthen its probes enough
    /// that it should be rebuilt (`rebuild`): fewer than a quarter of its
    /// buckets are empty.
    pub fn crowded(&self) -> bool {
        match &self.entries {
            Entries::Dense { .. } => false,
            Entries::Hashed {
                buckets,
                held,
                tombstones,
                ..
            } => 4 * (held + tombstones) > 3 * buckets.len(),
        }
    }

    /// Enter every held row again into empty buckets, dropping the
    /// tombstones. Every bucket changes: a reader may not probe the
    /// directory meanwhile.
    pub fn rebuild(&mut self) {
        let rows = match &mut self.entries {
            Entries::Dense { .. } => return,
            Entries::Hashed {
                buckets,
                held,
                tombstones,
                ..
            } => {
                let rows = buckets
                    .iter()
                    .filter(|[row, _]| *row >= 0)
                    .copied()
                    .collect::<Vec<_>>();
                buckets.fill([EMPTY, EMPTY]);
                (*held, *tombstones) = (0, 0);
                rows
            }
        };
        for [row, slot] in rows {
            self.entries.set(row as u64, slot);
        }
        if let Entries::Hashed {
            buckets, changed, ..
        } = &mut self.entries
        {
            *changed = (0..buckets.len()).collect();
        }
    }

    /// Hold no tile in the tile of slots `slot_tile`: the first row of the
    /// one it held.
    pub fn release(&mut self, slot_tile: usize) -> Option<u64> {
        self.used.clear(slot_tile);
        let first = std::mem::replace(&mut self.tile[slot_tile], NO_TILE);
        if first == NO_TILE {
            return None;
        }
        let first = u64::from(first);
        for row in first..first + self.tile_rows {
            self.entries.set(row, EMPTY);
        }
        Some(first)
    }

    /// Hold the table tile of first row `first` in the tile of slots
    /// `slot_tile`, which holds none. `used`: whether the clock passes it
    /// once before it takes it.
    pub fn hold(&mut self, first: u64, slot_tile: usize, used: bool) {
        let first_u32 = u32::try_from(first).expect("held row fits u32");
        assert_ne!(first_u32, NO_TILE, "held row collides with NO_TILE sentinel");
        let first_slot = slot_tile as u64 * self.tile_rows;
        for row in 0..self.tile_rows {
            self.entries.set(first + row, (first_slot + row) as i32);
        }
        self.tile[slot_tile] = first_u32;
        self.used.set_to(slot_tile, used);
    }

    /// A tile of slots to hold another tile in: the clock's next one that is
    /// neither used since it last passed nor `kept`, released, and the first
    /// row of the tile it held. The clock passes every tile of slots at most
    /// twice, the first time taking from each its use; `None` when it finds
    /// none, as of a directory without slots. Only the tiles in use are
    /// taken ([`Self::limit`]).
    pub fn free(&mut self, kept: impl Fn(usize) -> bool) -> Option<(usize, Option<u64>)> {
        match self.try_free(|slot_tile| Ok::<_, std::convert::Infallible>(kept(slot_tile))) {
            Ok(free) => free,
            Err(never) => match never {},
        }
    }

    /// [`Self::free`] by a predicate that may fail to say whether a tile is
    /// kept: its first error ends the search, nothing released.
    pub fn try_free<E>(&mut self, kept: impl Fn(usize) -> Result<bool, E>) -> Result<Option<(usize, Option<u64>)>, E> {
        self.try_free_skipping(|_| 0, kept)
    }

    /// [`Self::free`] where `skip(slot_tile)` returns the number of contiguous
    /// ineligible tiles ending at `slot_tile` (moving backward with the clock
    /// hand) to jump over in O(1) without consulting `kept` or clearing `used`,
    /// or `0` when `slot_tile` is eligible.
    pub fn free_skipping(
        &mut self,
        skip: impl FnMut(usize) -> usize,
        mut kept: impl FnMut(usize) -> bool,
    ) -> Option<(usize, Option<u64>)> {
        match self.try_free_skipping(skip, |slot_tile| Ok::<_, std::convert::Infallible>(kept(slot_tile))) {
            Ok(free) => free,
            Err(never) => match never {},
        }
    }

    /// [`Self::try_free`] with O(1) backward range skipping for contiguous
    /// ineligible tiles (such as unbacked slabs of a shrunk [`crate::stored_table::StoredTable`]).
    pub fn try_free_skipping<E>(
        &mut self,
        mut skip: impl FnMut(usize) -> usize,
        mut kept: impl FnMut(usize) -> Result<bool, E>,
    ) -> Result<Option<(usize, Option<u64>)>, E> {
        let tiles = self.active;
        if tiles == 0 {
            return Ok(None);
        }
        let mut remaining = 2 * tiles;
        while remaining > 0 {
            let slot_tile = self.hand;
            let jump = skip(slot_tile);
            if jump > 0 {
                let jump = jump.min(remaining);
                let step = jump % tiles;
                self.hand = if self.hand >= step {
                    self.hand - step
                } else {
                    self.hand + tiles - step
                };
                remaining -= jump;
                continue;
            }
            self.hand = (self.hand + tiles - 1) % tiles;
            remaining -= 1;
            if kept(slot_tile)? || self.used.take(slot_tile) {
                continue;
            }
            return Ok(Some((slot_tile, self.release(slot_tile))));
        }
        Ok(None)
    }

    /// The first of `count` adjacent tiles of slots, each released: the
    /// clock's next ones, the tiles that end at the hand. `None` of a
    /// directory with fewer.
    pub fn free_adjacent(&mut self, count: usize) -> Option<usize> {
        let tiles = self.active;
        if count > tiles {
            return None;
        }
        if self.hand + 1 < count {
            self.hand = tiles - 1;
        }
        let first = self.hand + 1 - count;
        for slot_tile in first..first + count {
            self.release(slot_tile);
        }
        self.hand = (first + tiles - 1) % tiles;
        Some(first)
    }
}
