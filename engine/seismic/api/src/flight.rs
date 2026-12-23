//! Host-written device resources reused across work in flight: a ring with
//! one entry for each use the submitter can have in flight at once.
//!
//! An entry's turn comes again only after the ring's capacity of later uses,
//! and the capacity is what the submitter can have in flight, so the work
//! that last used it has completed by then. Reuse is guarded by that work's
//! completion alone: an entry whose work has not completed when its turn
//! comes is an invariant violation, and the ring panics rather than wait.

use std::collections::VecDeque;

/// Device work whose completion releases a ring entry it used.
pub trait FlightCompletion {
    type Error;
    /// Whether the work has completed, without waiting.
    fn is_complete(&self) -> bool;
    /// The completed work's outcome. Called only once it is complete, so it
    /// does not wait.
    fn finish(self) -> Result<(), Self::Error>;
}

impl FlightCompletion for crate::NativeTensorBatchCompletion {
    type Error = crate::CallError;

    fn is_complete(&self) -> bool {
        crate::NativeTensorBatchCompletion::is_complete(self)
    }

    fn finish(self) -> Result<(), Self::Error> {
        self.wait()
    }
}

struct Entry<T, C> {
    value: T,
    /// The work that last used it, until its next use observes it.
    last: Option<C>,
}

impl<T, C: FlightCompletion> Entry<T, C> {
    fn complete(&self) -> bool {
        self.last.as_ref().is_none_or(FlightCompletion::is_complete)
    }
}

/// A ring of `T` reused in turn, each entry only once the work that last
/// used it has completed.
pub struct FlightRing<T, C: FlightCompletion> {
    /// In turn: the front is the least recently used.
    entries: VecDeque<Entry<T, C>>,
    /// Entries a shrink released while their work was in flight, kept until
    /// it completes so nothing the device reads is freed.
    retiring: Vec<Entry<T, C>>,
    /// First completion error observed while shrinking or retiring entries,
    /// surfaced on the next [`Self::retire`] or [`Self::next`].
    pending_error: Option<C::Error>,
}

impl<T, C: FlightCompletion> Default for FlightRing<T, C> {
    fn default() -> Self {
        Self { entries: VecDeque::new(), retiring: Vec::new(), pending_error: None }
    }
}

impl<T, C: FlightCompletion> FlightRing<T, C> {
    /// Entries in turn.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Hold `entries` entries, each new one made by `make`. A shrink releases
    /// the least recently used; one whose work is in flight retires once it
    /// completes. Completed entries dropped during the shrink observe their
    /// completion via [`FlightCompletion::finish`], recording any error to be
    /// surfaced by [`Self::retire`] or [`Self::next`]. On a `make` failure the
    /// entries made before it are held.
    pub fn resize<E>(&mut self, entries: usize, mut make: impl FnMut() -> Result<T, E>) -> Result<(), E> {
        self.shrink_where(entries, |_| true);
        while self.entries.len() < entries {
            self.entries.push_back(Entry { value: make()?, last: None });
        }
        Ok(())
    }

    /// Shrink the ring to at most `target` entries, preferring to detach
    /// entries for which `release_first` returns `true` (least recently used
    /// first) before falling back to the front of the ring. Completed
    /// retiring and detached entries are observed and returned without
    /// dropping them (so a caller can free pinned host/device backing
    /// off-thread); entries whose work is still in flight move to `retiring`
    /// and retire once their work completes.
    pub fn shrink_take_where(&mut self, target: usize, mut release_first: impl FnMut(&T) -> bool) -> Vec<T> {
        let mut taken = Vec::new();
        let mut i = 0;
        while i < self.retiring.len() {
            if self.retiring[i].complete() {
                let completed = self.retiring.swap_remove(i);
                taken.push(self.finish_and_take(completed));
            } else {
                i += 1;
            }
        }
        while self.entries.len() > target {
            let index = self
                .entries
                .iter()
                .position(|entry| release_first(&entry.value))
                .unwrap_or(0);
            let released = self
                .entries
                .remove(index)
                .expect("a ring longer than its target has an entry");
            if released.complete() {
                taken.push(self.finish_and_take(released));
            } else {
                self.retiring.push(released);
            }
        }
        taken
    }

    /// Shrink the ring to at most `target` entries, preferring to release
    /// entries for which `release_first` returns `true` (least recently used
    /// first) before falling back to the front of the ring. Entries whose work
    /// is still in flight retire once it completes.
    pub fn shrink_where(&mut self, target: usize, release_first: impl FnMut(&T) -> bool) {
        drop(self.shrink_take_where(target, release_first));
    }

    /// The next entry in turn, the work that last used it observed: its
    /// outcome is returned before the entry is.
    ///
    /// # Panics
    /// The ring is empty, or the entry's work has not completed: more uses
    /// are in flight than the capacity the ring was sized for.
    pub fn next(&mut self) -> Result<FlightUse<'_, T, C>, C::Error> {
        self.retire()?;
        let mut entry = self.entries.pop_front().expect("FlightRing::next precondition: the ring holds an entry");
        assert!(
            entry.complete(),
            "a flight ring's entry is reused while the work that last used it is in flight: \
             more uses are in flight than the {} its capacity holds",
            self.entries.len() + 1
        );
        let observed = entry.last.take().map_or(Ok(()), FlightCompletion::finish);
        // The entry stays in turn whatever its last work's outcome.
        let entry = FlightUse { ring: self, entry: Some(entry) };
        observed.map(|()| entry)
    }

    /// Every entry held, in turn and retiring.
    pub fn values(&self) -> impl Iterator<Item = &T> {
        self.entries.iter().chain(&self.retiring).map(|entry| &entry.value)
    }

    /// Observe and drop retiring entries whose work has completed, returning
    /// the first completion error recorded by retiring or shrinking entries.
    pub fn retire(&mut self) -> Result<(), C::Error> {
        self.retire_completed();
        match self.pending_error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn finish_and_take(&mut self, mut entry: Entry<T, C>) -> T {
        if let Some(last) = entry.last.take() {
            if let Err(error) = last.finish() {
                self.pending_error.get_or_insert(error);
            }
        }
        entry.value
    }

    fn record_completion(&mut self, entry: Entry<T, C>) {
        drop(self.finish_and_take(entry));
    }

    fn retire_completed(&mut self) {
        let mut i = 0;
        while i < self.retiring.len() {
            if self.retiring[i].complete() {
                let completed = self.retiring.swap_remove(i);
                self.record_completion(completed);
            } else {
                i += 1;
            }
        }
    }
}

/// One use of a ring entry. Its work's completion, once submitted, guards
/// the entry's next use ([`Self::submitted`]); a use dropped unsubmitted
/// returns the entry with nothing in flight.
pub struct FlightUse<'a, T, C: FlightCompletion> {
    ring: &'a mut FlightRing<T, C>,
    entry: Option<Entry<T, C>>,
}

impl<T, C: FlightCompletion> FlightUse<'_, T, C> {
    pub fn value(&mut self) -> &mut T {
        &mut self.entry.as_mut().expect("a live use holds its entry").value
    }

    /// The work that uses the entry was submitted: its completion guards
    /// the entry's next use.
    pub fn submitted(mut self, completion: C) {
        self.entry.as_mut().expect("a live use holds its entry").last = Some(completion);
    }
}

impl<T, C: FlightCompletion> Drop for FlightUse<'_, T, C> {
    fn drop(&mut self) {
        if let Some(entry) = self.entry.take() {
            self.ring.entries.push_back(entry);
        }
    }
}
