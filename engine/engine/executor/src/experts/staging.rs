//! Staging records: the landing pool a file read lands in, as the model
//! file stores it, before it is converted into its tier record
//! (`landing`), by the host, or where the device is priced sooner, by a
//! decode barrier's convert, which reads it in place. Every record is free,
//! read into, or taken by a request until the device is past it. A free
//! record holds nothing: where an expert is has one answer, the directory's
//! (`Directory::located`).
//!
//! The pool has its own lock, beside residency's: the request service's
//! look takes a request's records before residency's lock
//! (`watcher::decode`), and reads ahead take theirs under it; a record is
//! freed where its landing settles.

use std::sync::{Mutex, MutexGuard};

/// A staged expert: a streamed layer (an index of the bank's layers) and
/// one of its experts.
pub(super) type Staged = (usize, usize);

/// The staging records, each free or taken, under their own lock.
pub(super) struct StagingPool {
    /// The free records.
    free: Mutex<Vec<u32>>,
    /// Its records.
    records: usize,
}

impl StagingPool {
    /// `records` records, every one free.
    pub fn new(records: u32) -> Self {
        Self { free: Mutex::new((0..records).collect()), records: records as usize }
    }

    fn held(&self) -> MutexGuard<'_, Vec<u32>> {
        self.free.lock().expect("the staging pool is never left by a panic")
    }

    /// Its records.
    pub fn records(&self) -> usize {
        self.records
    }

    /// Its records free now.
    pub fn free(&self) -> usize {
        self.held().len()
    }

    /// Take a free record `< limit`, of more than `keep` free: none where
    /// `keep` or fewer are free or no free record is `< limit`.
    pub fn take_beyond_within(&self, keep: usize, limit: u32) -> Option<u32> {
        let mut free = self.held();
        if free.len() <= keep {
            return None;
        }
        let pos = free
            .iter()
            .enumerate()
            .filter(|&(_, &record)| record < limit)
            .max_by_key(|&(_, &record)| record)
            .map(|(index, _)| index)?;
        Some(free.swap_remove(pos))
    }

    /// Take up to `count` free records, as many as are free.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn take_up_to(&self, count: usize) -> Vec<u32> {
        self.take_up_to_within(count, u32::MAX)
    }

    /// Take up to `count` free records `< limit`, preferring the highest
    /// eligible indices so target demand misses preserve `0..demand` for
    /// draft-only pools when upper hint slots are free.
    pub fn take_up_to_within(&self, count: usize, limit: u32) -> Vec<u32> {
        let mut free = self.held();
        let mut taken = Vec::with_capacity(count.min(free.len()));
        for _ in 0..count {
            let Some(pos) = free
                .iter()
                .enumerate()
                .filter(|&(_, &record)| record < limit)
                .max_by_key(|&(_, &record)| record)
                .map(|(index, _)| index)
            else {
                break;
            };
            taken.push(free.swap_remove(pos));
        }
        taken
    }

    /// Free `record`.
    pub fn release(&self, record: u32) {
        let mut free = self.held();
        assert!((record as usize) < self.records && !free.contains(&record), "staging record {record} freed twice or out of {}", self.records);
        free.push(record);
    }
}
