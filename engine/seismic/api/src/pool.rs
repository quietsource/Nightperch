//! A store's granule pool on a device: the storage slab stores
//! ([`crate::SlabTensor::in_pool`]) take their slabs from, one granule each.

use crate::{Charges, Contract, Device, TensorError};

pub use seismic_runtime::pool::{block_bytes, block_bytes_for_capacity, BlockSize, BlockSizing, NativeAllocations, SizingError, BLOCK_ALIGNMENT};

/// One store's granule pool on a device: blocks of the backend's plain
/// allocations, each charged to the pool's ledger entry, cut into granules
/// that slabs claim and release in process, beside the absent granule every
/// free slot names, charged to an entry of its own ([`PoolCharges`]).
/// Clones name the same pool.
#[derive(Clone)]
pub struct Pool {
    inner: seismic_runtime::pool::Pool,
}

/// A weak handle to a [`Pool`], holding no strong reference to its storage.
#[derive(Clone)]
pub struct WeakPool {
    inner: seismic_runtime::pool::WeakPool,
}

impl WeakPool {
    pub fn upgrade(&self) -> Option<Pool> {
        self.inner.upgrade().map(|inner| Pool { inner })
    }
}

/// The charges a pool's memory is made through, of one device: its blocks
/// through one, its absent granule through the other.
#[derive(Clone)]
pub struct PoolCharges {
    inner: seismic_runtime::pool::PoolCharges,
}

impl PoolCharges {
    /// Every byte of the pool made through `charges`: a tally's or a
    /// fixture's, which counts what the pool holds without telling its
    /// granules apart.
    pub fn one(charges: &Charges) -> Self {
        Self { inner: seismic_runtime::pool::PoolCharges::one(charges.inner()) }
    }

    /// The pool's blocks made through `blocks`, its absent granule through
    /// `absent`: a ledger's, which holds the absent granule apart from the
    /// granules a claim can take.
    ///
    /// # Panics
    /// Where they are charges of two devices.
    pub fn apart(blocks: &Charges, absent: &Charges) -> Self {
        Self { inner: seismic_runtime::pool::PoolCharges::apart(blocks.inner().clone(), absent.inner().clone()) }
    }
}

impl Pool {
    /// The granule pool of the store `contract` places in on `charges`'
    /// device, of `granule`-byte granules (a multiple of 256) in
    /// `block_bytes`-byte blocks ([`block_bytes`]), made through `charges`
    /// as every allocation is (their entries of that store, the kind they
    /// are confined to): a new pool, holding no block until it grows, which
    /// its clones share. A load opens one per store it places in; a fixture
    /// opens its own beside it.
    ///
    /// # Panics
    /// Through charges that allocate nothing in that store
    /// ([`Charges::none`], [`Device::charges_in`] of another store).
    pub fn open(charges: &PoolCharges, contract: Contract, granule: u64, block_bytes: u64) -> Result<Pool, TensorError> {
        seismic_runtime::pool::Pool::open(&charges.inner, contract, granule, block_bytes).map(|inner| Pool { inner })
    }
}

impl Device {
    /// How the device's backend makes its native allocations
    /// ([`BlockSizing::allocations`]), what a pool's blocks are sized by.
    pub fn native_allocations(&self) -> NativeAllocations {
        seismic_runtime::pool::Pool::native_allocations(self.inner())
    }
}

impl Pool {
    pub fn granule(&self) -> u64 {
        self.inner.granule()
    }

    pub fn block_bytes(&self) -> u64 {
        self.inner.block_bytes()
    }

    /// The bytes the pool holds in its store, as charged to its entries.
    pub fn held_bytes(&self) -> u64 {
        self.inner.held_bytes()
    }

    /// Granules claimable now, in process.
    pub fn free_granules(&self) -> usize {
        self.inner.free_granules()
    }

    /// Bytes freed for outside demand not yet returned to the OS or driver.
    pub fn owed(&self) -> u64 {
        self.inner.owed()
    }

    /// Whether the pool has blocks awaiting flight completion before dropping
    /// to the OS/driver, or an `await_owed` waiter is in flight.
    pub fn releasing(&self) -> bool {
        self.inner.releasing()
    }

    /// Register a one-shot callback to fire once every block currently
    /// releasing or awaited has dropped to the OS/driver.
    pub fn wake_on_release(&self, wake: impl FnOnce() + Send + 'static) {
        self.inner.wake_on_release(wake)
    }

    /// Allocate one block, admitted by the pool's entry first. Refused with
    /// the entry's capacity error, nothing changes.
    pub fn grow(&self) -> Result<(), TensorError> {
        self.inner.grow()
    }

    /// Return `freed` bytes, what a shrink of the pool's holders freed for
    /// outside demand: every empty block, then, while those fall short of
    /// it, the emptiest block emptied (its live slabs copied into free
    /// granules elsewhere, their stores' tables repointed) and returned,
    /// until they reach it or the emptiest block cannot be emptied (a view
    /// holds one of its slabs). An emptying waits for
    /// the pool's work in flight (at most one flight) and holds off new work
    /// on the pool while it copies. The bytes returned.
    /// Whether [`Self::return_freed`] with `freed == 0` can return an empty
    /// block or vacate a serving block right now without waiting for future
    /// granule releases.
    pub fn can_return_freed(&self) -> bool {
        self.inner.can_return_freed()
    }

    pub fn return_freed(&self, freed: u64) -> Result<u64, TensorError> {
        self.inner.return_freed(freed)
    }

    /// Return every currently empty block to the OS or driver without vacating
    /// partially-occupied blocks (infallible: submits no GPU work).
    pub fn return_empty_blocks(&self) -> u64 {
        self.inner.return_empty_blocks()
    }

    /// Synchronously return `freed` bytes to the OS or driver, waiting on any
    /// in-flight fences so every returned block is physically freed before
    /// returning.
    pub fn return_freed_sync(&self, freed: u64) -> Result<u64, TensorError> {
        self.inner.return_freed_sync(freed)
    }

    pub fn downgrade(&self) -> WeakPool {
        WeakPool { inner: self.inner.downgrade() }
    }

    pub(crate) fn inner(&self) -> &seismic_runtime::pool::Pool {
        &self.inner
    }
}
