//! A device's granule pools (`seismic_memory::pool`) and the slab
//! stores over them: the storage the expert bank's records and the KV slabs
//! live in.
//!
//! - A load opens one pool per store a contract places in, once
//!   ([`Pool::open`]); fixtures open their own beside it. Its blocks are the backend's plain allocations
//!   (`OpenedKind::allocate_block`), each charged to the pool's ledger entry
//!   by the backend that makes it, through the device's charges
//!   ([`PoolCharges`]) as every allocation is.
//! - A slab is one granule. A store's address table holds each slot's region
//!   addresses, in the device's own memory, and each entry is written in
//!   place as one 8-byte store: by the host as a slab is added or freed
//!   where the host addresses the table, else as device work ordered after
//!   the work submitted before it, as it is when a slab moves
//!   ([`Pool::return_freed`]) and while a move's write of the table is
//!   pending; never by a host write through staging, which waits for the
//!   device's queue. So a
//!   slab is added, freed or moved beside device work that reads the table,
//!   never waiting on it: device work in flight reads the old address or
//!   the new one, each a whole slab's bytes held until that work completes.
//! - A free slot names the pool's absent granule, zero and held by no slab,
//!   so a masked load of a free slot reads device memory of a whole slab.
//! - The pool's blocks, its absent granule and its stores' tables share one
//!   hazard domain: device work bound to a store is a use of its pool, host
//!   access to a slab orders after it, and a granule a slab released is
//!   claimable once the pool's work submitted by then completes. A released
//!   granule leaves its slab once no view of it remains ([`SlabHold`]).
//! - A block is returned to the OS once every granule of it is free: no
//!   work in flight then reaches it, but its storage's release waits for
//!   every use of the domain, so a block leaves the pool at once and is
//!   released as the work in flight when it left ends, from that work's
//!   completion, never by a wait on the thread that returned it
//!   ([`Pool::return_freed`]).
//! - A block is emptied for outside demand by moving its live slabs into
//!   free granules of other blocks: each slab's copy and its store's
//!   repoint are device work ordered after the work submitted before them
//!   and before the work submitted after (`native::moves`), each moved
//!   slab's old granule released behind it, so the yield that asks for the
//!   bytes spends only their enqueue. A slab a view holds never moves: work
//!   no native queue orders (a transfer) holds the views of what it reads
//!   and writes until it completes, so no move copies bytes still landing.
//! - A store's leading slabs may be lent: records of an allocation its owner
//!   made, viewed for the store's life and never freed.

use crate::api::device::DeviceInner;
use crate::api::tensor::TensorInner;
use crate::api::TensorError;
use crate::completion::DeviceCompletion;
use crate::driver::{AccessGroup, Allocation, DeviceUses};
use crate::native::moves::{self, MoveStep};
use crate::memory::{Charges, Entry, Wiring};
use seismic_compiler::errors::ExecutionError;
use seismic_lang::ids::RepresentationId;
use seismic_memory::pool::{BlockId, Blocks, Claimed, Fence, GranuleId, GranulePool, Move};
use seismic_topology::Contract;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};

/// How a pool's blocks are sized, which its opener decides
/// ([`Pool::open`]'s `block_bytes`).
pub use seismic_memory::pool::{block_bytes, block_bytes_for_capacity, BlockSize, BlockSizing, NativeAllocations, SizingError};

/// The alignment every native allocation a block is starts at, at least:
/// what a slab's alignment divides (`seismic::SlabLayout::slab_alignment`
/// starts at it).
///
/// A layout contract the runtime imposes on every backend, not a device
/// limit it reads, so it is one constant and not a per-backend query: a
/// slab's offsets inside a granule, and so the layout the kernels are
/// compiled against, are the same on every device. Every block's address is
/// checked against it as the block is allocated ([`Blocks::allocate`]): a
/// device whose allocations are weaker fails that check, loudly, rather
/// than shaping the layout to it.
pub const BLOCK_ALIGNMENT: u64 = 256;

/// The work that read a released granule: the pool's newest uses when it
/// was released.
impl Fence for DeviceUses {
    fn completed(&self) -> bool {
        self.ended()
    }

    fn wait(&self) {
        self.retire();
    }
}

/// A block's view of its pool's entry: every charge the backend makes for
/// the block passes through it to the entry, which it counts, so the bytes
/// the block holds in its store are exactly what was charged for it,
/// whatever the backend rounded or took beside it.
struct BlockEntry {
    entry: Arc<dyn Entry>,
    charged: AtomicU64,
}

impl Entry for BlockEntry {
    fn store(&self) -> &seismic_topology::StoreIdentity {
        self.entry.store()
    }

    fn change(&self) -> crate::memory::Change {
        self.entry.change()
    }

    fn on_close(&self, closed: Box<dyn FnOnce() + Send>) {
        self.entry.on_close(closed);
    }

    fn closed(&self) -> bool {
        self.entry.closed()
    }

    fn take(&self, change: &crate::memory::Change, bytes: u64, wiring: Wiring) -> Result<(), crate::memory::Refused> {
        self.entry.take(change, bytes, wiring)?;
        self.charged.fetch_add(bytes, Ordering::AcqRel);
        Ok(())
    }

    fn took(&self, change: &crate::memory::Change, bytes: u64, wiring: Wiring) {
        self.entry.took(change, bytes, wiring);
        self.charged.fetch_add(bytes, Ordering::AcqRel);
    }

    fn freed(&self, change: &crate::memory::Change, bytes: u64, wiring: Wiring) {
        let before = self.charged.fetch_sub(bytes, Ordering::AcqRel);
        assert!(before >= bytes, "invariant violated: a block frees {bytes} of the {before} bytes charged for it");
        self.entry.freed(change, bytes, wiring);
    }
}

/// One block of a pool: its allocation, and what was charged for it.
struct PoolBlock {
    allocation: Arc<Allocation>,
    charged: Arc<BlockEntry>,
}

impl PoolBlock {
    /// The bytes it holds in its store, as charged to the pool's entry.
    fn held(&self) -> u64 {
        self.charged.charged.load(Ordering::Acquire)
    }
}

/// A pool's blocks: allocations of its store from the backend's plain
/// allocator, in the pool's hazard domain.
#[derive(Clone)]
struct PoolBlocks {
    device: Arc<DeviceInner>,
    /// The kinds of the pool's contract that lie in its store, in placement
    /// order: a block lies along the path of the one it lands in.
    kinds: Vec<u32>,
    access: Arc<AccessGroup>,
}

impl Blocks for PoolBlocks {
    type Block = PoolBlock;
    type Fence = DeviceUses;
    type Error = ExecutionError;

    fn allocate(&self, bytes: u64, entry: &Arc<dyn Entry>, fill: SlabFill) -> Result<PoolBlock, ExecutionError> {
        let charged = Arc::new(BlockEntry { entry: entry.clone(), charged: AtomicU64::new(0) });
        let through: Arc<dyn Entry> = charged.clone();
        let allocation = self.device.allocate_block(&self.kinds, bytes, &through, self.access.clone(), fill)?;
        let address = self.device.allocation_address(&allocation, 0);
        assert!(
            address % BLOCK_ALIGNMENT == 0,
            "invariant violated: a native allocation at {address:#x} is not {BLOCK_ALIGNMENT}-byte aligned"
        );
        Ok(PoolBlock { allocation, charged })
    }

    fn held(&self, block: &PoolBlock) -> u64 {
        block.held()
    }

    fn address(&self, block: &PoolBlock) -> u64 {
        self.device.allocation_address(&block.allocation, 0)
    }
}

/// Who holds a granule: a store's slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Holder {
    store: u64,
    slot: usize,
}

/// The charges a pool's memory is made through, both of one device: its
/// blocks, whose granules its slabs claim and release, through `blocks`;
/// its absent granule, which no slab holds and the pool holds for its life,
/// through `absent`. A ledger that counts what the blocks' entry holds
/// beyond its slabs' granules as granules a claim can take holds the absent
/// granule apart, so it is never counted as one.
#[derive(Clone)]
pub struct PoolCharges {
    blocks: Charges,
    absent: Charges,
}

impl PoolCharges {
    /// Every byte of the pool made through `charges`: a tally's or a
    /// fixture's, which counts what the pool holds without telling its
    /// granules apart.
    pub fn one(charges: &Charges) -> Self {
        Self { blocks: charges.clone(), absent: charges.clone() }
    }

    /// The pool's blocks made through `blocks`, its absent granule through
    /// `absent`.
    ///
    /// # Panics
    /// Where they are charges of two devices.
    pub fn apart(blocks: Charges, absent: Charges) -> Self {
        absent.of_device(blocks.device());
        Self { blocks, absent }
    }
}

/// One store's granule pool on a device. Clones name the same pool.
#[derive(Clone)]
pub struct Pool(Arc<PoolShared>);

/// A weak handle to a granule pool ([`Pool::downgrade`]), used by reclaimers
/// so the store's ledger holds no strong reference to the pool.
#[derive(Clone)]
pub struct WeakPool(Weak<PoolShared>);

impl WeakPool {
    pub fn upgrade(&self) -> Option<Pool> {
        self.0.upgrade().map(Pool)
    }
}

impl Pool {
    pub fn downgrade(&self) -> WeakPool {
        WeakPool(Arc::downgrade(&self.0))
    }
}

struct PoolShared {
    device: Arc<DeviceInner>,
    contract: Contract,
    blocks: PoolBlocks,
    entry: Arc<dyn Entry>,
    granule: u64,
    block_bytes: u64,
    /// One zero granule no slab holds, which every free slot of the pool's
    /// stores names, in the pool's hazard domain (as every block and table
    /// of the pool is).
    absent: PoolBlock,
    state: Mutex<PoolState>,
    grow_gate: seismic_memory::pool::GrowGate,
}

struct PoolState {
    granules: GranulePool<PoolBlocks, Holder>,
    /// The stores claiming from the pool, by identity: whose tables a
    /// vacate repoints.
    stores: HashMap<u64, Weak<Slots>>,
    /// Blocks out of the pool, every granule free, each with the pool's
    /// uses when it left: released as those end ([`Pool::return_empty`]).
    releasing: Vec<(PoolBlock, Arc<DeviceUses>)>,
    /// Number of [`Pool::return_empty`] calls currently dropping released
    /// blocks outside the pool lock.
    dropping: usize,
    /// Total bytes of released blocks currently dropping outside the pool lock
    /// (counted in [`Pool::held_bytes`] until their backing allocations drop).
    dropping_bytes: u64,
    /// Whether a thread waits on released granules' and releasing blocks'
    /// flights ([`Pool::await_owed`]): one at a time.
    waiting: bool,
    /// Callbacks registered via [`Pool::wake_on_release`], drained and fired
    /// outside the pool lock once `releasing` is empty, `dropping == 0`, and
    /// `waiting` is false.
    wakers: Vec<Box<dyn FnOnce() + Send>>,
    /// Unsettled [`AdoptFence`]s created by [`Slots::adopt`] whose async
    /// `MoveStep::Copy` completions should be retired once their flights end
    /// ([`Pool::return_freed_sync`] and [`Pool::await_owed`]).
    pending_adopts: Vec<Arc<AdoptFence>>,
}

impl PoolState {
    fn is_releasing(&self) -> bool {
        !self.releasing.is_empty() || self.waiting || self.dropping > 0
    }
}

impl PoolShared {
    fn state(&self) -> MutexGuard<'_, PoolState> {
        seismic_memory::assert_blocking_allocation_allowed("PoolShared::state");
        self.state.lock().expect("granule pool lock poisoned")
    }

    /// Allocate one pool block outside all pool and slab locks.
    fn allocate_block(&self, fill: SlabFill) -> Result<PoolBlock, ExecutionError> {
        seismic_memory::assert_blocking_allocation_allowed("PoolShared::allocate_block");
        self.blocks.allocate(self.block_bytes, &self.entry, fill)
    }

    /// Perform one single-flight growth step outside all pool and slab locks.
    /// Returns `Ok(true)` if this thread allocated and installed a block, or
    /// `Ok(false)` if it waited for another thread's growth to finish.
    fn grow_once(&self, fill: SlabFill) -> Result<bool, ExecutionError> {
        match self.grow_gate.enter_or_wait() {
            seismic_memory::pool::GrowTurn::Waited => Ok(false),
            seismic_memory::pool::GrowTurn::Grow(_guard) => {
                let block = self.allocate_block(fill)?;
                self.state().granules.install(block, fill);
                Ok(true)
            }
        }
    }

    /// The newest uses of the pool's hazard domain: what a granule released
    /// now waits for.
    fn uses(&self) -> DeviceUses {
        self.absent.allocation.last_device_uses()
    }
}

impl Pool {
    /// A new pool of the store `contract` places in on `charges`' device,
    /// of `granule`-byte granules in `block_bytes`-byte blocks
    /// (`seismic_memory::pool::block_bytes`), made through `charges` (its
    /// blocks through one, its absent granule, allocated now, through the
    /// other), each charged to their entry of that store, in the kind they
    /// are confined to where they are, holding no block until it grows. Its
    /// owner decides who shares it, by its clones: a load opens each of its
    /// stores' pools once and hands it to every store that claims from it,
    /// while each load, tuning or qualification fixture on the device holds
    /// pools of its own, at its own granule, beside them. Refused for a
    /// block of no whole granules, or charges confined to a kind of none of
    /// the store's.
    ///
    /// # Panics
    /// Through charges that allocate nothing in that store
    /// ([`Charges::none`]): a pool's granules are bytes.
    pub fn open(charges: &PoolCharges, contract: Contract, granule: u64, block_bytes: u64) -> Result<Self, TensorError> {
        let refused = |why: String| TensorError::SlabLayout(why);
        let device = charges.blocks.device();
        let topology = device.topology();
        let store = topology
            .first_store(device.info(), contract)
            .ok_or_else(|| refused(format!("{contract:?} places in no store of the device")))?;
        let made = charges.blocks.of(contract, granule)?;
        let absent = charges.absent.of(contract, granule)?;
        assert_eq!(made.kinds, absent.kinds, "invariant violated: a pool's absent granule made in other kinds than its blocks");
        let (entry, absent) = (made.entry.clone(), absent.entry.clone());
        if granule == 0
            || granule % BLOCK_ALIGNMENT != 0
            || block_bytes < granule
            || block_bytes % granule != 0
            || block_bytes / granule > u64::from(u32::MAX)
        {
            return Err(refused(format!(
                "a pool block of {block_bytes} bytes is no whole number of {granule}-byte granules, \
                 each a multiple of {BLOCK_ALIGNMENT} bytes"
            )));
        }
        let kinds = device
            .info()
            .placement(contract)
            .iter()
            .map(|&id| topology.kind(id).expect("a placement names kinds of its revision"))
            .filter(|kind| {
                kind.paths()
                    .first()
                    .and_then(|&path| topology.access_path(path))
                    .is_some_and(|path| path.store() == store)
            })
            .map(|kind| kind.native().id)
            .filter(|kind| made.kinds.contains(kind))
            .collect::<Vec<_>>();
        if kinds.is_empty() {
            return Err(refused(format!("a pool of {contract:?} made through charges confined to none of its store's kinds {:?}", made.kinds)));
        }
        let access = Arc::new(AccessGroup::default());
        let blocks = PoolBlocks { device: device.clone(), kinds, access: access.clone() };
        let absent = blocks.allocate(granule, &absent, SlabFill::Zeroed)?;
        let shared = Arc::new(PoolShared {
            device: device.clone(),
            contract,
            blocks: blocks.clone(),
            entry: entry.clone(),
            granule,
            block_bytes,
            absent,
            state: Mutex::new(PoolState {
                granules: GranulePool::new(blocks, granule, block_bytes),
                stores: HashMap::new(),
                releasing: Vec::new(),
                dropping: 0,
                dropping_bytes: 0,
                waiting: false,
                wakers: Vec::new(),
                pending_adopts: Vec::new(),
            }),
            grow_gate: seismic_memory::pool::GrowGate::new(),
        });
        Ok(Self(shared))
    }

    /// How `device`'s backend makes its native allocations, as discovery
    /// reports them (`seismic_topology::Limits::allocations`): what a
    /// pool's blocks are sized by (`seismic_memory::pool::block_bytes`).
    pub fn native_allocations(device: &Arc<DeviceInner>) -> NativeAllocations {
        device.info.limits().allocations()
    }

    pub fn granule(&self) -> u64 {
        self.0.granule
    }

    pub fn block_bytes(&self) -> u64 {
        self.0.block_bytes
    }

    /// The bytes the pool holds in its store: its blocks, those out of it
    /// not yet released among them, and its absent granule, as charged to
    /// its entries.
    pub fn held_bytes(&self) -> u64 {
        let state = self.0.state();
        state.granules.held_bytes()
            + state.releasing.iter().map(|(block, _)| block.held()).sum::<u64>()
            + state.dropping_bytes
            + self.0.absent.held()
    }

    /// Granules claimable now, in process.
    pub fn free_granules(&self) -> usize {
        self.0.state().granules.free_granules()
    }

    /// Bytes freed for outside demand not yet returned to the OS or driver.
    pub fn owed(&self) -> u64 {
        self.0.state().granules.owed()
    }

    /// Whether the pool has blocks awaiting flight completion before dropping
    /// to the OS/driver, blocks currently dropping outside the pool lock, or
    /// an `await_owed` waiter in flight.
    pub fn releasing(&self) -> bool {
        self.0.state().is_releasing()
    }

    /// Register a one-shot callback to fire once every block currently
    /// releasing, dropping, or awaited by [`Self::await_owed`] has dropped to
    /// the OS/driver. Fires immediately outside the pool lock if nothing is
    /// releasing, dropping, or awaited.
    pub fn wake_on_release(&self, wake: impl FnOnce() + Send + 'static) {
        let immediate = {
            let mut state = self.0.state();
            if !state.is_releasing() {
                Some(wake)
            } else {
                state.wakers.push(Box::new(wake));
                None
            }
        };
        if let Some(wake) = immediate {
            wake();
        }
    }

    /// Drain and fire registered release wakers outside the pool lock when no
    /// blocks remain in `releasing`, none are dropping off-lock, and no
    /// `await_owed` waiter is running.
    fn fire_release_wakers(&self) {
        let wakers = {
            let mut state = self.0.state();
            if !state.is_releasing() {
                std::mem::take(&mut state.wakers)
            } else {
                Vec::new()
            }
        };
        for wake in wakers {
            wake();
        }
    }

    /// Block until `releasing` is empty, `dropping == 0`, and `waiting` is false.
    pub(crate) fn wait_release_idle(&self) {
        let done = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let signal = done.clone();
        self.wake_on_release(move || {
            let (lock, cond) = &*signal;
            *lock.lock().expect("release wait lock poisoned") = true;
            cond.notify_all();
        });
        let (lock, cond) = &*done;
        let mut finished = lock.lock().expect("release wait lock poisoned");
        while !*finished {
            finished = cond.wait(finished).expect("release wait lock poisoned");
        }
    }

    /// Allocate one block, admitted by the pool's entry first: the pool's
    /// grow step, allocated outside the pool's lock. Refused
    /// (`ExecutionError::AllocationCapacity` where the entry refuses), nothing
    /// changes.
    pub fn grow(&self) -> Result<(), TensorError> {
        while !self.0.grow_once(SlabFill::Zeroed).map_err(TensorError::Execution)? {}
        Ok(())
    }

    /// Take every block whose granules are all free out of the pool: the
    /// bytes they hold, returned to the OS or driver. No work in flight
    /// reaches such a block, but its storage's release waits for every use
    /// of the pool's hazard domain, which it shares: a block that left with
    /// none in flight is released now, the others once the work in flight
    /// when they left ends, from its completion ([`Self::await_owed`]). So
    /// this never waits for device work; claims and releases of other
    /// granules go on meanwhile.
    fn return_empty(&self, async_drop: bool) -> u64 {
        // The uses before the blocks leave: work submitted after reaches
        // no granule of theirs, every one free.
        let uses = Arc::new(self.0.uses());
        let (bytes, released, released_bytes) = {
            let mut state = self.0.state();
            let returned = state.granules.return_empty();
            let bytes: u64 = returned.iter().map(|(_, held)| held).sum();
            state.releasing.extend(returned.into_iter().map(|(block, _)| (block, uses.clone())));
            let (released, releasing): (Vec<_>, Vec<_>) =
                std::mem::take(&mut state.releasing).into_iter().partition(|(_, uses)| uses.ended());
            state.releasing = releasing;
            let released_bytes: u64 = released.iter().map(|(block, _)| block.held()).sum();
            if !released.is_empty() {
                state.dropping += 1;
                state.dropping_bytes += released_bytes;
            }
            (bytes, released, released_bytes)
        };
        if !released.is_empty() {
            // Released outside the pool's lock, behind work that has ended.
            // Keep `dropping > 0` and `dropping_bytes` charged until `released`
            // has physically dropped so `releasing()`, `held_bytes()`, and
            // `wake_on_release()` never observe idle early.
            struct DropGuard {
                pool: Pool,
                bytes: u64,
            }
            impl Drop for DropGuard {
                fn drop(&mut self) {
                    let wakers = {
                        let mut state = self.pool.0.state();
                        state.dropping -= 1;
                        state.dropping_bytes -= self.bytes;
                        if !state.is_releasing() {
                            std::mem::take(&mut state.wakers)
                        } else {
                            Vec::new()
                        }
                    };
                    for wake in wakers {
                        wake();
                    }
                }
            }
            let guard = DropGuard { pool: self.clone(), bytes: released_bytes };
            if async_drop {
                let handle = seismic_memory::pool::after(Vec::<Arc<DeviceUses>>::new(), move || {
                    let _guard = guard;
                    drop(released);
                });
                drop(handle);
            } else {
                let _guard = guard;
                drop(released);
            }
        } else {
            self.fire_release_wakers();
        }
        bytes
    }

    /// Return every block whose granules are currently all free to the OS or
    /// driver without vacating partially-occupied blocks (infallible: submits
    /// no GPU work). Blocks with no in-flight uses drop synchronously on this
    /// thread so freshly rolled-back empty blocks immediately release their
    /// ledger charge and device memory before the caller retries; any empty
    /// block still behind an active flight is queued for `await_owed()`.
    pub fn return_empty_blocks(&self) -> u64 {
        let returned = self.return_empty(false);
        self.await_owed();
        returned
    }

    fn return_freed_inner(&self, freed: u64, spawn_waiter: bool) -> Result<(u64, bool), TensorError> {
        self.0.state().granules.owe(freed);
        let mut returned = self.return_empty(spawn_waiter);
        let mut skip = std::collections::BTreeSet::new();
        let mut deferred = false;
        loop {
            let owed = self.0.state().granules.owed() > 0;
            if !owed {
                break;
            }
            match self.vacate_emptiest(&mut skip) {
                Ok(VacateStep::Vacated(bytes)) => returned += bytes,
                Ok(VacateStep::Skipped) => continue,
                Ok(VacateStep::Deferred) => {
                    deferred = true;
                    break;
                }
                Ok(VacateStep::None) => break,
                Err(TensorError::Execution(
                    error @ (ExecutionError::DeviceRefused { .. }
                    | ExecutionError::AllocationCapacity { .. }
                    | ExecutionError::AllocationFailed(_)),
                )) => {
                    // Under memory pressure, keep any empty blocks already
                    // returned and leave remaining owed bytes queued for later
                    // drain rather than poisoning shrink/reclaim as broken.
                    tracing::warn!(
                        returned,
                        owed = self.0.state().granules.owed(),
                        "pool block vacation deferred after device capacity refusal: {error}"
                    );
                    break;
                }
                Err(error) => return Err(error),
            }
        }
        // What emptied meanwhile: a vacated block whose copies completed as
        // they were submitted, its bytes counted already, and any other.
        returned += self.return_empty(spawn_waiter);
        if spawn_waiter {
            self.await_owed();
        }
        Ok((returned, deferred))
    }

    /// Return `freed` bytes to the OS or driver, what a shrink of the
    /// pool's holders freed for outside demand, with whatever the pool
    /// still owes: every empty block first ([`Self::return_empty`]), then,
    /// while what is owed exceeds the granules still awaiting the flight
    /// that read them, the emptiest block emptied ([`Self::vacate_emptiest`])
    /// until nothing is owed past them or the emptiest block cannot be
    /// emptied, then whatever emptied meanwhile. A granule awaiting its flight is no shortfall: it returns as
    /// that flight ends, from its completion ([`Self::await_owed`]), so no
    /// copy, and no wait for the flight, is spent on it. Only this call
    /// vacates: the yield that asks for the bytes is the one that enqueues
    /// the copies. It never waits for device work (but on Metal, whose
    /// copies the host makes once the pool's work has ended,
    /// `native::moves`).
    ///
    /// The bytes returned: of the blocks out of the pool, each released to
    /// the OS now or as the work in flight when it left ends, and of the
    /// blocks emptied, each released as its slabs' copies complete. No later
    /// call returns them again; the pool's entries are charged for each until
    /// it is released, so its ledger shows the return then.
    /// Whether [`Self::return_freed`] with `freed == 0` can return an empty
    /// block or vacate a serving block right now without waiting for future
    /// granule releases.
    pub fn can_return_freed(&self) -> bool {
        self.0.state().granules.can_return_freed()
    }

    pub fn return_freed(&self, freed: u64) -> Result<u64, TensorError> {
        self.return_freed_inner(freed, true).map(|(returned, _)| returned)
    }

    /// Synchronously return `freed` bytes to the OS or driver, waiting on any
    /// in-flight fences that pin freed granules or vacated blocks so every
    /// returned block is physically dropped and its ledger entry freed before
    /// this call returns.
    pub fn return_freed_sync(&self, freed: u64) -> Result<u64, TensorError> {
        let (mut returned, mut deferred) = match self.return_freed_inner(freed, false) {
            Ok(outcome) => outcome,
            Err(error) => {
                self.await_owed();
                return Err(error);
            }
        };
        loop {
            let fences = {
                let mut state = self.0.state();
                let mut fences = state.granules.awaited().unwrap_or_default();
                fences.extend(state.releasing.iter().map(|(_, uses)| uses.clone()));
                fences
            };
            if fences.is_empty() {
                if deferred && self.0.state().granules.owed() > 0 {
                    if let Err(error) = self.0.device.wait_host_gates_open() {
                        self.await_owed();
                        return Err(TensorError::Execution(error));
                    }
                    let (more_returned, more_deferred) = match self.return_freed_inner(0, false) {
                        Ok(outcome) => outcome,
                        Err(error) => {
                            self.await_owed();
                            return Err(error);
                        }
                    };
                    returned += more_returned;
                    deferred = more_deferred;
                    continue;
                }
                break;
            }
            for fence in &fences {
                fence.wait();
            }
            returned += self.return_empty(false);
            let more = self.0.state().granules.owed() > 0;
            if more {
                let (more_returned, more_deferred) = match self.return_freed_inner(0, false) {
                    Ok(outcome) => outcome,
                    Err(error) => {
                        self.await_owed();
                        return Err(error);
                    }
                };
                returned += more_returned;
                deferred = more_deferred;
            } else {
                deferred = false;
            }
        }
        self.wait_release_idle();
        self.settle_pending_adopts();
        Ok(returned)
    }

    /// Wait on and settle any [`AdoptFence`]s queued by [`Slots::adopt`] on
    /// this non-blocking-free thread, flipping `AdoptFence::settled` to `true`
    /// and dropping their `DeviceCompletion`s so subsequent host reads inside
    /// `NoBlockingAllocationGuard` take the lock-free fast path.
    fn settle_pending_adopts(&self) {
        let adopts = std::mem::take(&mut self.0.state().pending_adopts);
        for fence in adopts {
            let _ = fence.wait();
        }
    }

    /// Where blocks wait on flights to return, return them as those flights
    /// end: a thread of its own blocks on them
    /// ([`seismic_memory::pool::after`]), woken by their completion, and
    /// returns what emptied and what may be released ([`Self::return_empty`]),
    /// then waits again on what is still in flight. It waits on the
    /// granules released behind a flight where the pool owes the OS bytes,
    /// on those of a block emptied for it whatever is owed, and on the work
    /// a block out of the pool waits for. It never vacates: a copy out runs
    /// only inside the yield that asked for the bytes
    /// ([`Self::return_freed`]), never in the background mid-decode, so a
    /// debt that emptied blocks do not pay waits for the next yield. One
    /// such thread at a time; with nothing in flight to wait on, none runs.
    fn await_owed(&self) {
        let fences = {
            let mut state = self.0.state();
            if state.waiting {
                return;
            }
            let mut fences = state.granules.awaited().unwrap_or_default();
            fences.extend(state.releasing.iter().map(|(_, uses)| uses.clone()));
            if fences.is_empty() && state.pending_adopts.is_empty() {
                return;
            }
            state.waiting = true;
            fences
        };
        self.spawn_await_owed(fences);
    }

    fn spawn_await_owed(&self, fences: Vec<Arc<DeviceUses>>) {
        let pool = self.clone();
        let handle = seismic_memory::pool::after(fences, move || {
            // Keep `waiting = true` across `return_empty()` and the re-check
            // so `wake_on_release()` / `releasing()` never observe a gap before
            // newly emptied blocks have physically dropped.
            pool.return_empty(false);
            pool.settle_pending_adopts();
            let next = {
                let mut state = pool.0.state();
                let mut fences = state.granules.awaited().unwrap_or_default();
                fences.extend(state.releasing.iter().map(|(_, uses)| uses.clone()));
                if fences.is_empty() && state.pending_adopts.is_empty() {
                    state.waiting = false;
                    let wakers = if !state.is_releasing() {
                        std::mem::take(&mut state.wakers)
                    } else {
                        Vec::new()
                    };
                    Err(wakers)
                } else {
                    Ok(fences)
                }
            };
            match next {
                Ok(fences) => pool.spawn_await_owed(fences),
                Err(wakers) => {
                    for wake in wakers {
                        wake();
                    }
                }
            }
        });
        drop(handle);
    }

    /// Empty the block with the fewest live granules for outside demand:
    /// each live slab is moved into a free granule of another block, its
    /// copy and its store's repoint device work ordered after the work
    /// submitted before and before the work submitted after
    /// ([`Slots::adopt`], `native::moves`), one submission a store, and its
    /// old granule released behind them. The block is then returning
    /// (`GranulePool::vacated`): it returns as those copies complete
    /// ([`Self::await_owed`]), and its bytes, returned, pay what is owed now.
    /// None where no block can be emptied (too few granules free
    /// elsewhere), or the emptiest did not empty: where a slab stays (a view
    /// holds it, or its store's moves were refused) the block serves again,
    /// the slabs moved out staying at their new granules, the rest where
    /// they were; a refusal's error returns then.
    fn vacate_emptiest(&self, skip: &mut std::collections::BTreeSet<BlockId>) -> Result<VacateStep, TensorError> {
        let pool = &self.0;
        let vacating = {
            let mut state = pool.state();
            let Some(block) = state.granules.emptiest_excluding(skip) else {
                return Ok(VacateStep::None);
            };
            let Some(vacating) = state.granules.vacate(block) else {
                return Ok(VacateStep::None);
            };
            vacating
        };
        let block: BlockId = vacating.block();
        let mut by_store = std::collections::BTreeMap::<u64, Vec<Move<Holder>>>::new();
        for moved in vacating.moves() {
            by_store.entry(moved.holder.store).or_default().push(*moved);
        }
        let (mut failure, mut stays, mut deferred) = (None, false, false);
        for (store, moved) in by_store {
            if deferred {
                let mut state = pool.state();
                for m in &moved {
                    state.granules.release(m.to, None);
                }
                continue;
            }
            let slots = pool.state().stores.get(&store).and_then(Weak::upgrade);
            let adopted = match &slots {
                Some(slots) => slots.adopt(&moved),
                None => Ok(AdoptOutcome::Done(vec![Adopted::Left; moved.len()])),
            };
            match adopted {
                Ok(AdoptOutcome::Done(adopted)) => {
                    for (moved, adopted) in moved.iter().zip(adopted) {
                        match adopted {
                            Adopted::Moved => {}
                            // Its new granule goes back free.
                            Adopted::Left => pool.state().granules.release(moved.to, None),
                            Adopted::Viewed => {
                                pool.state().granules.release(moved.to, None);
                                stays = true;
                            }
                        }
                    }
                }
                Ok(AdoptOutcome::Deferred) => {
                    let mut state = pool.state();
                    for m in &moved {
                        state.granules.release(m.to, None);
                    }
                    deferred = true;
                    stays = true;
                }
                // The store's moves failed: release any destination granule not
                // already handed to a `GranuleHold` (which releases on drop).
                Err((error, owned)) => {
                    let mut state = pool.state();
                    for (moved, is_owned) in moved.iter().zip(owned) {
                        if !is_owned {
                            state.granules.release(moved.to, None);
                        }
                    }
                    failure = Some(error);
                    stays = true;
                }
            }
        }
        if stays {
            // A slab stayed in the block: it serves again, the slabs moved
            // out staying at their new granules. Skip this block in this
            // return pass so another block can still vacate (unless compaction
            // was deferred behind a parked host gate, in which case stop
            // vacating until the gate opens).
            pool.state().granules.unvacate(vacating);
            if deferred {
                return match failure {
                    Some(error) => Err(error),
                    None => Ok(VacateStep::Deferred),
                };
            }
            skip.insert(block);
            match failure {
                Some(error) => Err(error),
                None => Ok(VacateStep::Skipped),
            }
        } else {
            debug_assert!(failure.is_none());
            // A concurrent `region_view` during `Slots::adopt`'s unlocked
            // submission phase (or a detached view on a freed slot) may still
            // hold a source granule's `SlabHold`, keeping that granule
            // `Granule::Held` until the view drops.
            let mut state = pool.state();
            match state.granules.try_vacated(vacating) {
                Ok(bytes) => Ok(VacateStep::Vacated(bytes)),
                Err(vacating) => {
                    state.granules.unvacate(vacating);
                    skip.insert(block);
                    Ok(VacateStep::Skipped)
                }
            }
        }
    }
}

/// Outcome of one [`Pool::vacate_emptiest`] attempt.
enum VacateStep {
    /// A block was vacated and marked returning; its held bytes.
    Vacated(u64),
    /// The emptiest block had a viewed slab and was skipped; try another.
    Skipped,
    /// A host-gated submission is currently parked on the compute queue, so
    /// compaction defers without enqueueing an `AdoptFence` behind that gate.
    Deferred,
    /// No block can be vacated now.
    None,
}

/// A granule claimed for a slab, held while its slab or any view of it
/// lives ([`SlabHold`]): as the last drops it leaves the slab, free to claim
/// once the pool's work submitted by then completes. So a freed slab's bytes
/// outlive every view that could still reach them.
struct GranuleHold {
    pool: Arc<PoolShared>,
    granule: GranuleId,
}

/// Lifecycle of an adopted slab's asynchronous copy and table repoint
/// ([`Slots::adopt`]).
enum AdoptState {
    /// Phase 4 (`MoveStep::Word` table repoint) is still submitting.
    Pending,
    /// Table repoint submitted; `copy_done` is the `MoveStep::Copy` completion
    /// that must end before unordered queues or the host access the new granule.
    Submitted(Option<Arc<dyn DeviceCompletion>>),
    /// The copy has ended (or completed synchronously on submission).
    Settled,
    /// Phase 4 failed or aborted and the slot was rolled back to its source granule.
    Failed(String),
}

/// Deferred adoption completion attached to an adopted slab's [`SlabHold`].
///
/// [`Slots::region_view`] never queries, waits on, or destroys device
/// completions — it only clones `Arc<SlabHold>` under the `Slots::slabs` leaf
/// lock so callers holding `residency` or `NoBlockingAllocationGuard` (which
/// answer parked GPU kernels) can never block on the CUDA/Vulkan driver.
/// Consumers that access the slab outside the compute queue's hazard-domain
/// ordering (async transfer queues and direct host reads/writes) call
/// [`SlabHold::wait_adopted`] on their own non-blocking-free threads.
struct AdoptFence {
    settled: AtomicBool,
    state: Mutex<AdoptState>,
    changed: Condvar,
}

impl AdoptFence {
    fn pending() -> Self {
        Self {
            settled: AtomicBool::new(false),
            state: Mutex::new(AdoptState::Pending),
            changed: Condvar::new(),
        }
    }

    fn submitted(&self, copy_done: Option<Arc<dyn DeviceCompletion>>) {
        {
            let mut state = self.state.lock().expect("adopt fence lock poisoned");
            if copy_done.is_none() {
                *state = AdoptState::Settled;
                self.settled.store(true, Ordering::Release);
            } else {
                *state = AdoptState::Submitted(copy_done);
            }
        }
        self.changed.notify_all();
    }

    fn failed(&self, reason: String) {
        let stale = {
            let mut state = self.state.lock().expect("adopt fence lock poisoned");
            std::mem::replace(&mut *state, AdoptState::Failed(reason))
        };
        self.changed.notify_all();
        drop(stale);
    }

    fn is_settled(&self) -> bool {
        self.settled.load(Ordering::Acquire)
    }

    fn wait(&self) -> Result<(), ExecutionError> {
        if self.is_settled() {
            return Ok(());
        }
        seismic_memory::assert_blocking_allocation_allowed("AdoptFence::wait");
        let done = {
            let mut state = self.state.lock().expect("adopt fence lock poisoned");
            loop {
                match &*state {
                    AdoptState::Pending => {
                        state = self.changed.wait(state).expect("adopt fence lock poisoned");
                    }
                    AdoptState::Settled => return Ok(()),
                    AdoptState::Failed(reason) => {
                        return Err(ExecutionError::SubmissionFailed(reason.clone()));
                    }
                    AdoptState::Submitted(done) => break done.clone(),
                }
            }
        };
        if let Some(done) = done {
            done.ended()?;
        }
        let stale = {
            let mut state = self.state.lock().expect("adopt fence lock poisoned");
            if matches!(&*state, AdoptState::Submitted(_)) {
                self.settled.store(true, Ordering::Release);
                Some(std::mem::replace(&mut *state, AdoptState::Settled))
            } else {
                None
            }
        };
        drop(stale);
        Ok(())
    }
}

/// Test-only handle to an unsettled [`AdoptFence`] attached to a slab slot
/// ([`SlabStore::attach_pending_adopt_for_test`]).
#[cfg(feature = "fixtures")]
pub struct PendingAdoptGate(Arc<AdoptFence>);

#[cfg(feature = "fixtures")]
impl PendingAdoptGate {
    /// Settle the simulated adoption so `Tensor::is_adopted()` becomes `true`
    /// and any blocked `Tensor::wait_adopted()` returns `Ok(())`.
    pub fn settle(self) {
        self.0.submitted(None);
    }
}

static NEXT_SLAB_HOLD_ID: AtomicU64 = AtomicU64::new(1);

/// A slab's place, held by the slab and by every view of its regions
/// (`TensorInner::in_slab`): its store's slot, and its granule where it is
/// a pool's. A view's bytes are that slot's slab's, which no other store
/// holds, so binding's no-alias check finds the slot a view lies in without
/// a search (`api::tensor::Reaching`).
pub(crate) struct SlabHold {
    /// Monotonic lease identity unique to this slab hold (never reused even if
    /// the granule is later reassigned inside the same live `PoolBlock`).
    id: u64,
    /// The store's identity ([`Slots::id`]).
    store: u64,
    slot: usize,
    granule: Option<GranuleHold>,
    /// Present on slabs moved by [`Slots::adopt`]: defers waiting for the
    /// compute queue's `Copy(from -> to)` out of [`Slots::region_view`] and
    /// onto unordered consumers (`TransferInner::copy`, host reads/writes).
    adopt: Option<Arc<AdoptFence>>,
}

impl SlabHold {
    fn new(
        store: u64,
        slot: usize,
        granule: Option<GranuleHold>,
        adopt: Option<Arc<AdoptFence>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            id: NEXT_SLAB_HOLD_ID.fetch_add(1, Ordering::Relaxed),
            store,
            slot,
            granule,
            adopt,
        })
    }

    /// Monotonic identity of this slab lease.
    pub(crate) fn identity(&self) -> u64 {
        self.id
    }

    /// The identity of the store whose slot holds the slab.
    pub(crate) fn store(&self) -> u64 {
        self.store
    }

    /// The slot that holds the slab, as long as it is not freed.
    pub(crate) fn slot(&self) -> usize {
        self.slot
    }

    /// Wait for any pending slab-adoption copy (`Slots::adopt`) populating
    /// this slab to finish before unordered queues or direct host access
    /// touch its bytes. Lock-free no-op once settled or for non-adopted slabs.
    pub(crate) fn wait_adopted(&self) -> Result<(), ExecutionError> {
        match &self.adopt {
            Some(fence) => fence.wait(),
            None => Ok(()),
        }
    }

    /// Whether any pending slab-adoption copy (`Slots::adopt`) populating
    /// this slab has settled. Lock-free and driver-free; safe inside a
    /// no-blocking-allocation scope.
    pub(crate) fn is_adopted(&self) -> bool {
        self.adopt.as_ref().is_none_or(|fence| fence.is_settled())
    }
}

impl Drop for GranuleHold {
    /// Released behind the pool's newest uses; where the pool owes the OS
    /// bytes, they return as those uses end ([`Pool::await_owed`]).
    fn drop(&mut self) {
        let uses = Arc::new(self.pool.uses());
        self.pool.state().granules.release(self.granule, Some(uses));
        Pool(self.pool.clone()).await_owed();
    }
}

pub use seismic_memory::SlabFill;

/// How a store's slabs are laid out.
#[derive(Clone, Debug)]
pub struct SlabGeometry {
    pub rows_per_slab: u64,
    pub logical_rows: u64,
    pub capacity: usize,
    /// The bytes of one slab, its regions laid out within it.
    pub slab_bytes: u64,
    /// The least multiple of every region's alignment.
    pub slab_alignment: u64,
    /// Each region: its representation, the shape of one of its rows, and
    /// its byte offset in a slab.
    pub regions: Vec<(RepresentationId, Vec<u64>, u64)>,
}

/// One slot's slab.
struct Slab {
    /// Each region's allocation and byte offset in it.
    regions: Vec<(Arc<Allocation>, u64)>,
    /// Its place in the store, and its granule where it is a pool's: not
    /// for a lent slab, nor a copy's ([`Slots::copy`]).
    hold: Arc<SlabHold>,
    /// Monotonic count of [`Slots::region_view`] calls on this slab, so
    /// [`Slots::adopt`] detects any view created (and possibly written and
    /// dropped) during its unlocked copy phase.
    views: u64,
}

impl Slab {
    fn new(regions: Vec<(Arc<Allocation>, u64)>, hold: Arc<SlabHold>) -> Self {
        Self { regions, hold, views: 0 }
    }

    fn granule(&self) -> Option<GranuleId> {
        self.hold.granule.as_ref().map(|hold| hold.granule)
    }
}

/// The store's backed slabs keyed by slot index: O(backed) memory and
/// O(backed) ordered iteration instead of allocating or scanning all
/// `capacity` slots.
#[derive(Default)]
struct Slabs {
    slots: BTreeMap<usize, Slab>,
}

impl Slabs {
    fn from_map(slots: BTreeMap<usize, Slab>) -> Self {
        Self { slots }
    }

    fn insert(&mut self, slot: usize, slab: Slab) {
        self.slots.insert(slot, slab);
    }

    fn take(&mut self, slot: usize) -> Option<Slab> {
        self.slots.remove(&slot)
    }
}

/// What a slot did with a granule moved out of a vacating block
/// ([`Slots::adopt`]).
#[derive(Clone, Copy)]
enum Adopted {
    /// Its copy and repoint enqueued: the old granule is released behind
    /// them.
    Moved,
    /// The slot holds another granule now, or none: the old one left it.
    Left,
    /// A view of the slab holds the old granule, which stays where it is.
    Viewed,
}

/// Device-wide registry of slab stores whose [`SlabStore::free_slabs`] deferred
/// repointing freed slots' device address-table entries to `pool.absent` after
/// a device execution/capacity error.
///
/// Fast path: one `AtomicBool` load (`false` whenever no free encountered a
/// device error — zero lock overhead). Whenever `true`, device compute
/// submission paths call [`Self::flush`] before acquiring submission permits or
/// encoding GPU work so no kernel can ever execute while a freed slot's table
/// entry still holds a stale granule address.
#[derive(Default)]
pub(crate) struct PendingSlabRepairs {
    has_pending: AtomicBool,
    stores: Mutex<Vec<Weak<Slots>>>,
}

impl PendingSlabRepairs {
    pub(crate) fn register(&self, slots: Weak<Slots>) {
        let mut list = self.stores.lock().expect("pending slab repairs lock poisoned");
        list.retain(|existing| existing.strong_count() > 0);
        if !list.iter().any(|existing| Weak::ptr_eq(existing, &slots)) {
            list.push(slots);
        }
        self.has_pending.store(true, Ordering::Release);
    }

    pub(crate) fn flush(&self) -> Result<(), ExecutionError> {
        if !self.has_pending.load(Ordering::Acquire) {
            return Ok(());
        }
        // Snapshot live stores without clearing `has_pending` yet so concurrent
        // submitters also serialize through `Slots::flush_pending_absent()`
        // (`slots.mutate()`) and never submit ahead of the absent repoint.
        let snapshot: Vec<Weak<Slots>> = {
            let mut list = self.stores.lock().expect("pending slab repairs lock poisoned");
            list.retain(|weak| weak.strong_count() > 0);
            if list.is_empty() {
                self.has_pending.store(false, Ordering::Release);
                return Ok(());
            }
            list.clone()
        };
        for weak in &snapshot {
            if let Some(slots) = weak.upgrade() {
                slots.flush_pending_absent()?;
            }
        }
        let mut list = self.stores.lock().expect("pending slab repairs lock poisoned");
        list.retain(|weak| weak.upgrade().is_some_and(|slots| slots.has_pending_absent()));
        if list.is_empty() {
            self.has_pending.store(false, Ordering::Release);
        }
        Ok(())
    }

}

/// Outcome of [`Slots::adopt`] for one store's moves out of a vacating block.
enum AdoptOutcome {
    /// Per-move outcome (`Moved`, `Left`, or `Viewed`).
    Done(Vec<Adopted>),
    /// A host-gated submission is parked/active on the compute queue, so no
    /// copies were submitted and no slabs were relocated.
    Deferred,
}

/// A store's slots and its address table, shared by the store, the views of
/// its regions and its pool.
pub(crate) struct Slots {
    id: u64,
    device: Arc<DeviceInner>,
    /// The pool its slabs are granules of; none for a copy.
    pool: Option<Arc<PoolShared>>,
    /// A record table of `regions × capacity` entries, region-major
    /// ([`Self::entry`]): entry `(region, slot)` the device address of that
    /// region of that slot's slab, or of the absent slab. Kernels bind a
    /// region's entries as `[capacity, 2]` u32 ([`Self::region_bytes`]).
    table: Arc<Allocation>,
    capacity: usize,
    slab_bytes: u64,
    /// Each region's byte offset in a granule.
    offsets: Vec<u64>,
    /// Per region, a globally unique synthetic allocation identity
    /// (`fresh_allocation_identity`), disjoint from every physical
    /// `Allocation::identity()` and from every other `(Slots, region)`.
    region_ids: Vec<u64>,
    /// The device address every free slot names: a whole slab's bytes.
    absent: u64,
    /// The leading slots whose slabs are lent, never freed.
    lent: usize,
    /// Per region, where its lent slabs lie: the allocation they are lent
    /// from, each in its own hazard domain, and the byte offset of slot 0's
    /// region in it, slot `s`'s `s` of the region's slab bytes after; empty
    /// for a store that lends none.
    lent_regions: Vec<(Arc<Allocation>, u64)>,
    /// The table's generation: bumped inside `self.slabs()` after every
    /// mutation (`add_slabs`, `free_slab`, `adopt`) so `SlabView::reach()`
    /// never caches stale slabs under a new generation.
    generation: AtomicU64,
    /// Serializes mutations (`add_slabs`, `free_slab`, `adopt`) so `slabs`
    /// stays a leaf lock for `region_view` / `backed` / `backed_count` / `reach`
    /// and is never held across `pool.state()`, `granules.grow()`,
    /// `repointed()`, `moves::submit()`, or `point_many()`.
    mutate: Mutex<()>,
    slabs: Mutex<Slabs>,
    /// Lock-free mirror of `slabs.slots` membership and length, updated under
    /// `slabs` on every insertion and removal so `is_backed` and `backed_count`
    /// never acquire the `slabs` mutex.
    backed: Box<[AtomicBool]>,
    backed_count: AtomicUsize,
    /// The device work that last wrote the table ([`Self::adopt`] or
    /// [`Self::point_many`]), while it may still run: a later repoint is
    /// ordered after it, never a host write it could land over. Changed under
    /// the mutate lock.
    repointed: Mutex<Option<Arc<dyn DeviceCompletion>>>,
    /// Monotonic counter incremented whenever a table repoint was submitted to
    /// the device compute queue (`moves::submit`) rather than written
    /// synchronously on the host: lets live growth callers observe whether
    /// `add_slabs` deferred table visibility behind already-submitted GPU work
    /// without touching driver queries.
    device_repoints: AtomicU64,
    /// Fast-path mirror of `!pending_absent.is_empty()`.
    has_pending_absent: AtomicBool,
    /// Unbacked slots freed while `point_many` hit a device error (e.g. Vulkan
    /// `DeviceRefused` under memory pressure). Piggybacked onto the next
    /// `point_many` / `add_slabs` / `adopt`, or flushed before any compute
    /// submission or table inspection via [`PendingSlabRepairs::flush`].
    pending_absent: Mutex<BTreeSet<usize>>,
}

impl Slots {
    fn mutate(&self) -> MutexGuard<'_, ()> {
        seismic_memory::assert_blocking_allocation_allowed("Slots::mutate");
        self.mutate.lock().expect("slab store mutate lock poisoned")
    }

    fn slabs(&self) -> MutexGuard<'_, Slabs> {
        self.slabs.lock().expect("slab store lock poisoned")
    }

    pub(crate) fn device(&self) -> &Arc<DeviceInner> {
        &self.device
    }

    /// The store's identity, which its slabs' holds name
    /// ([`SlabHold::store`]).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// The unique logical allocation identity for region `region` of this store.
    pub(crate) fn region_identity(&self, region: usize) -> u64 {
        self.region_ids[region]
    }

    /// The leading slots whose slabs are lent: `0..lent`.
    pub(crate) fn lent(&self) -> usize {
        self.lent
    }

    /// Where region `region`'s lent slabs lie: the allocation they are lent
    /// from and slot 0's byte offset in it, each next slot's a slab of the
    /// region after; none where the store lends none.
    pub(crate) fn lent_region(&self, region: usize) -> Option<(&Arc<Allocation>, u64)> {
        self.lent_regions.get(region).map(|(lender, offset)| (lender, *offset))
    }

    pub(crate) fn table(&self) -> &Arc<Allocation> {
        &self.table
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    /// A table of `regions × capacity` entries in `access`, of `contract`
    /// through `charges`: record-table storage, aligned to its entry, as every
    /// reader of an entry (a native kernel's, [`Self::point_many`]'s atomic
    /// store) reads it whole.
    fn allocate_table(
        charges: &Charges,
        contract: Contract,
        regions: usize,
        capacity: usize,
        access: Option<Arc<AccessGroup>>,
    ) -> Result<Arc<Allocation>, TensorError> {
        let bytes = (regions as u64)
            .checked_mul(capacity as u64)
            .and_then(seismic_lang::registry::record_table_bytes)
            .ok_or_else(|| TensorError::SlabLayout("a slab table's bytes overflow".into()))?;
        Ok(charges.allocate_contract(contract, bytes, seismic_lang::registry::RECORD_TABLE_ENTRY_BYTES, access)?)
    }

    /// Where entry `(region, slot)` lies in the table, in bytes.
    pub(crate) fn entry(&self, region: usize, slot: usize) -> u64 {
        seismic_lang::registry::record_table_entry((region * self.capacity + slot) as u64)
    }

    /// The bytes of one region's entries.
    pub(crate) fn region_bytes(&self) -> u64 {
        self.entry(1, 0)
    }

    /// Where region `region`'s entries start in the table, in bytes.
    pub(crate) fn region_offset(&self, region: usize) -> u64 {
        self.entry(region, 0)
    }

    /// The allocations device work bound to a view of the store reaches
    /// besides the table's hazard domain, which every pooled slab shares:
    /// the lenders', each once.
    pub(crate) fn lenders(&self) -> impl Iterator<Item = &Arc<Allocation>> {
        let lent = &self.lent_regions;
        lent.iter()
            .enumerate()
            .filter(move |(region, (lender, _))| !lent[..*region].iter().any(|(earlier, _)| Arc::ptr_eq(earlier, lender)))
            .map(|(_, (lender, _))| lender)
    }

    /// The table's generation now: a view's reach read after it shows
    /// every slab change before it ([`Self::point`]).
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Point each `(slot, base_address)` pair's entries, region by region, at
    /// `base_address + self.offsets[region]`: one 8-byte store each, which
    /// device work in flight reads whole, old or new, and which never waits for
    /// device work. A host store where the host addresses the table and no
    /// device write of it may still run ([`Self::adopt`]), which the host store
    /// could land before; else one batched submission of ordered words
    /// (`native::moves`), after the work submitted before and before the work
    /// submitted after. Never a host write through staging (`Storage::write` of
    /// storage the host does not address): on a backend whose staging copy is a
    /// submission to the device's one queue (Vulkan), the host would wait
    /// behind every flight in flight, and behind a flight parked on a gate, for
    /// the gate, which the writing thread may be the one to answer.
    pub(crate) fn has_pending_absent(&self) -> bool {
        self.has_pending_absent.load(Ordering::Acquire)
    }

    fn pending_absent_excluding(&self, exclude: impl Fn(usize) -> bool) -> Vec<usize> {
        if !self.has_pending_absent() {
            return Vec::new();
        }
        let pending = self.pending_absent.lock().expect("slab pending absent lock poisoned");
        pending
            .iter()
            .copied()
            .filter(|&slot| !exclude(slot) && !self.is_backed(slot))
            .collect()
    }

    fn clear_pending_absent(&self, cleared: impl IntoIterator<Item = usize>) {
        if !self.has_pending_absent() {
            return;
        }
        let mut pending = self.pending_absent.lock().expect("slab pending absent lock poisoned");
        for slot in cleared {
            pending.remove(&slot);
        }
        // Also prune any slot that is currently backed (defensive).
        pending.retain(|&slot| !self.is_backed(slot));
        self.has_pending_absent.store(!pending.is_empty(), Ordering::Release);
    }

    fn defer_absent_repoints(self: &Arc<Self>, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        {
            let mut pending = self.pending_absent.lock().expect("slab pending absent lock poisoned");
            pending.extend(slots.iter().copied());
            self.has_pending_absent.store(true, Ordering::Release);
        }
        self.device.pending_slab_repairs.register(Arc::downgrade(self));
    }

    pub(crate) fn flush_pending_absent(&self) -> Result<(), ExecutionError> {
        if !self.has_pending_absent() {
            return Ok(());
        }
        let _mutate = self.mutate();
        if !self.has_pending_absent() {
            return Ok(());
        }
        self.point_many(&[])
    }

    fn point_many(&self, updates: &[(usize, u64)]) -> Result<(), ExecutionError> {
        let dirty = self.pending_absent_excluding(|slot| updates.iter().any(|&(u, _)| u == slot));
        if updates.is_empty() && dirty.is_empty() {
            self.clear_pending_absent(std::iter::empty());
            return Ok(());
        }
        let mut repointed = self.repointed();
        let pending = repointed.as_ref().is_some_and(|written| matches!(written.completed(), Ok(false)));
        match self.table.storage().host_address().filter(|_| !pending) {
            Some(base) => {
                let write_slot = |slot: usize, base_address: u64| {
                    for (region, &region_offset) in self.offsets.iter().enumerate() {
                        let offset = self.entry(region, slot);
                        // SAFETY: an 8-byte-aligned entry inside the table,
                        // which lives as `self` does; device work only reads it.
                        unsafe {
                            AtomicU64::from_ptr(base.as_ptr().add(offset as usize).cast())
                                .store(base_address + region_offset, Ordering::Release);
                        }
                    }
                };
                for &(slot, base_address) in updates {
                    write_slot(slot, base_address);
                }
                for &slot in &dirty {
                    write_slot(slot, self.absent);
                }
                // Drain per-core x86 write-combining buffers when `self.table`
                // lies in uncached `Contract::Upload` memory before returning
                // to callers that submit device work from another thread.
                std::sync::atomic::fence(Ordering::SeqCst);
            }
            None => {
                let mut words = Vec::with_capacity((updates.len() + dirty.len()) * self.offsets.len());
                for &(slot, base_address) in updates {
                    for (region, &region_offset) in self.offsets.iter().enumerate() {
                        words.push(MoveStep::Word {
                            destination: &self.table,
                            offset: self.entry(region, slot),
                            value: base_address + region_offset,
                        });
                    }
                }
                for &slot in &dirty {
                    for (region, &region_offset) in self.offsets.iter().enumerate() {
                        words.push(MoveStep::Word {
                            destination: &self.table,
                            offset: self.entry(region, slot),
                            value: self.absent + region_offset,
                        });
                    }
                }
                let completion = moves::submit(&self.device, &self.table, &words)?;
                if completion.is_some() {
                    self.device_repoints.fetch_add(1, Ordering::Release);
                }
                *repointed = completion;
            }
        }
        self.clear_pending_absent(updates.iter().map(|&(slot, _)| slot).chain(dirty));
        Ok(())
    }

    fn repointed(&self) -> MutexGuard<'_, Option<Arc<dyn DeviceCompletion>>> {
        self.repointed.lock().expect("slab table repoint lock poisoned")
    }

    /// Whether `slot` is currently backed by a slab, without acquiring locks,
    /// creating a view, or touching any driver state.
    pub(crate) fn is_backed(&self, slot: usize) -> bool {
        self.backed
            .get(slot)
            .is_some_and(|backed| backed.load(Ordering::Acquire))
    }

    /// A view of region `region` of slot `slot`'s slab as `representation`
    /// over `extents` (its rows), holding the slab's granule; none for a
    /// free slot.
    ///
    /// Strictly non-blocking and free of driver calls: acquires only the
    /// `Slots::slabs` leaf lock, so callers holding `residency` or a
    /// `NoBlockingAllocationGuard` (which answer parked GPU kernels) can
    /// never wait on the device or contend with driver context locks. Any
    /// pending adoption copy from [`Self::adopt`] is carried on the returned
    /// tensor's [`SlabHold`] and awaited by unordered consumers
    /// (`TransferInner::copy`, direct host reads/writes) outside those scopes.
    pub(crate) fn region_view(
        &self,
        slot: usize,
        region: usize,
        representation: RepresentationId,
        extents: &[u64],
    ) -> Result<Option<TensorInner>, TensorError> {
        let (allocation, offset, hold) = {
            let mut slabs = self.slabs();
            let Some(slab) = slabs.slots.get_mut(&slot) else {
                return Ok(None);
            };
            slab.views = slab.views.wrapping_add(1);
            let (allocation, offset) = slab.regions[region].clone();
            let hold = slab.hold.clone();
            (allocation, offset, hold)
        };
        TensorInner::in_slab(&self.device, allocation, offset, representation, extents, Some(hold)).map(Some)
    }

    /// The views of region `region` of `count` slots from `first`, as
    /// [`Self::region_view`].
    pub(crate) fn region_views(
        &self,
        region: usize,
        first: usize,
        count: usize,
        representation: RepresentationId,
        extents: &[u64],
    ) -> Result<Vec<Option<Arc<TensorInner>>>, TensorError> {
        (first..first + count)
            .map(|slot| Ok(self.region_view(slot, region, representation, extents)?.map(Arc::new)))
            .collect()
    }

    /// Where region `region` of each backed slot in `first..first + count` lies
    /// now as `(slot - first, (Allocation::identity, byte offset, bytes))`,
    /// sorted by relative slot index: what device work bound to a view of those
    /// slots reaches, in O(backed) time and space without keeping a removed
    /// slab's pool block alive inside a cached reach.
    pub(crate) fn reach(
        &self,
        region: usize,
        first: usize,
        count: usize,
        bytes: u64,
    ) -> Vec<(usize, (u64, u64, u64))> {
        self.slabs()
            .slots
            .range(first..first + count)
            .map(|(&slot, slab)| {
                let (allocation, offset) = &slab.regions[region];
                (slot - first, (allocation.identity(), *offset, bytes))
            })
            .collect()
    }

    /// Take each of `moved`, this store's moves out of a vacating block,
    /// where its slot's slab is still the granule it moves from and nothing
    /// but the slab holds it: copy the slab into its new granule and repoint
    /// the slot's entries, as device work ordered after the work submitted
    /// before and before the work submitted after (`native::moves`), so this
    /// never waits for device work (but on Metal); each old granule is then
    /// released behind it, and work in flight keeps reading and writing the
    /// old granules it names, whose bytes the copy follows. A view of a slab
    /// would read and write the old granule after the copy, so a viewed slab
    /// stays where it is.
    ///
    /// On error, returns `(error, owned)` where `owned[i]` is true when
    /// `moved[i].to` was already transferred to a [`GranuleHold`] (which
    /// releases it on drop) and must not be released again by the caller.
    fn adopt(&self, moved: &[Move<Holder>]) -> Result<AdoptOutcome, (TensorError, Vec<bool>)> {
        let pool = self.pool.as_ref().expect("a store whose granules move is a pool's");
        let _mutate = self.mutate();
        // Phase 1: classify candidate moves under a brief `slabs` leaf lock
        // and snapshot each candidate's `views` counter, then drop `slabs`
        // before touching `pool.state()`, `repointed()`, or `moves::submit()`
        // so concurrent `region_view` calls (for example `expert-requests`
        // answering a parked GPU kernel) never block behind device submission.
        let (mut adopted, recorded_views): (Vec<Adopted>, Vec<u64>) = {
            let slabs = self.slabs();
            moved
                .iter()
                .map(|moved| match slabs.slots.get(&moved.holder.slot) {
                    Some(slab) if slab.granule() == Some(moved.from) => {
                        match Arc::strong_count(&slab.hold) > 1 {
                            true => (Adopted::Viewed, 0),
                            false => (Adopted::Moved, slab.views),
                        }
                    }
                    Some(_) | None => (Adopted::Left, 0),
                })
                .unzip()
        };
        let moving: Vec<usize> = adopted
            .iter()
            .enumerate()
            .filter_map(|(i, status)| matches!(status, Adopted::Moved).then_some(i))
            .collect();
        if moving.is_empty() {
            return Ok(AdoptOutcome::Done(adopted));
        }
        let blocks: Vec<(Arc<Allocation>, Arc<Allocation>)> = {
            let state = pool.state();
            moving
                .iter()
                .map(|&i| {
                    let m = &moved[i];
                    (state.granules.block(m.from.block).allocation.clone(), state.granules.block(m.to.block).allocation.clone())
                })
                .collect()
        };
        // Phase 2 (no `slabs` lock held): submit ONLY `MoveStep::Copy`
        // (`from -> to`), leaving `self.table` and `self.slabs` pointing to
        // `from`. Any concurrent `region_view` during Phase 2 succeeds
        // immediately on `from` (no parked-kernel deadlock) and increments
        // `slab.views`, which Phase 3 detects so no write to `from` can ever
        // be orphaned behind a repointed table entry.
        //
        // Uses `try_prepare` + `try_submit_prepared` so compaction NEVER
        // enqueues `MoveStep::Copy` behind a parked host-gated submission on
        // Vulkan or blocks while holding `native.order` on CUDA; if a host
        // gate is parked/active, defer cleanly before touching `self.slabs`.
        let move_permit = match moves::try_prepare(&self.device, &self.table) {
            Ok(Some(permit)) => permit,
            Ok(None) => return Ok(AdoptOutcome::Deferred),
            Err(error) => return Err((error.into(), vec![false; moved.len()])),
        };
        let at = |granule: GranuleId| u64::from(granule.index) * pool.granule;
        let copies: Vec<MoveStep<'_>> = moving
            .iter()
            .zip(&blocks)
            .map(|(&i, (from, to))| MoveStep::Copy {
                source: from,
                source_offset: at(moved[i].from),
                destination: to,
                destination_offset: at(moved[i].to),
                bytes: self.slab_bytes,
            })
            .collect();
        let copy_written = {
            let _repointed = self.repointed();
            match moves::try_submit_prepared(&self.device, &self.table, &copies, &move_permit) {
                Ok(moves::MoveOutcome::Submitted(written)) => written,
                Ok(moves::MoveOutcome::Deferred) => return Ok(AdoptOutcome::Deferred),
                Err(error) => return Err((error.into(), vec![false; moved.len()])),
            }
        };
        // Phase 3 (brief `slabs` leaf lock): confirm which slots were NOT
        // viewed during Phase 2 and immediately install their destination
        // slabs carrying a pending `AdoptFence`. Any concurrent `region_view`
        // during Phase 4 returns the destination view immediately without
        // blocking or querying the driver, and any unordered consumer awaits
        // `AdoptFence` outside `residency` / `NoBlockingAllocationGuard`
        // before accessing `to`.
        let mut owned = vec![false; moved.len()];
        let mut confirmed: Vec<usize> = Vec::with_capacity(moving.len());
        let mut previous: Vec<(usize, Slab)> = Vec::with_capacity(moving.len());
        let mut fence: Option<Arc<AdoptFence>> = None;
        {
            let mut slabs = self.slabs();
            for (&i, (_, to)) in moving.iter().zip(blocks) {
                let m = &moved[i];
                let untouched = matches!(
                    slabs.slots.get(&m.holder.slot),
                    Some(slab)
                        if slab.granule() == Some(m.from)
                            && slab.views == recorded_views[i]
                            && Arc::strong_count(&slab.hold) == 1
                );
                if untouched {
                    let adopt_fence = fence.get_or_insert_with(|| Arc::new(AdoptFence::pending())).clone();
                    let new_slab = Slab::new(
                        self.offsets.iter().map(|offset| (to.clone(), at(m.to) + offset)).collect(),
                        SlabHold::new(
                            self.id,
                            m.holder.slot,
                            Some(GranuleHold { pool: pool.clone(), granule: m.to }),
                            Some(adopt_fence),
                        ),
                    );
                    let old_slab = std::mem::replace(
                        slabs.slots.get_mut(&m.holder.slot).expect("checked above"),
                        new_slab,
                    );
                    previous.push((m.holder.slot, old_slab));
                    owned[i] = true;
                    confirmed.push(i);
                } else {
                    adopted[i] = Adopted::Viewed;
                }
            }
            if !confirmed.is_empty() {
                self.generation.fetch_add(1, Ordering::AcqRel);
            }
        }
        let Some(fence) = fence else {
            return Ok(AdoptOutcome::Done(adopted));
        };
        // Restore `previous`, bump `generation`, fail `fence`, and drop the
        // rolled-back destination slabs outside `self.slabs()` if Phase 4
        // fails or unwinds.
        struct AdoptRollbackGuard<'a> {
            slots: &'a Slots,
            fence: Arc<AdoptFence>,
            previous: Vec<(usize, Slab)>,
        }
        impl AdoptRollbackGuard<'_> {
            fn disarm(mut self) -> Vec<(usize, Slab)> {
                std::mem::take(&mut self.previous)
            }

            fn rollback(mut self, reason: String) {
                self.restore(reason);
            }

            fn restore(&mut self, reason: String) {
                let previous = std::mem::take(&mut self.previous);
                if previous.is_empty() {
                    return;
                }
                let rolled_back = {
                    let mut slabs = self.slots.slabs();
                    let rolled_back: Vec<Option<Slab>> = previous
                        .into_iter()
                        .map(|(slot, old)| slabs.slots.insert(slot, old))
                        .collect();
                    self.slots.generation.fetch_add(1, Ordering::AcqRel);
                    rolled_back
                };
                self.fence.failed(reason);
                drop(rolled_back);
            }
        }
        impl Drop for AdoptRollbackGuard<'_> {
            fn drop(&mut self) {
                self.restore("slab adoption aborted".into());
            }
        }
        let guard = AdoptRollbackGuard { slots: self, fence: fence.clone(), previous };
        // Phase 4 (no `slabs` lock held): repoint `self.table` for confirmed
        // slots only, ordered after `copy_written` on the same queue, and
        // piggyback any deferred absent-slab repoints.
        let dirty = self.pending_absent_excluding(|slot| confirmed.iter().any(|&i| moved[i].holder.slot == slot));
        let mut words: Vec<MoveStep<'_>> = confirmed
            .iter()
            .flat_map(|&i| {
                let m = &moved[i];
                self.offsets.iter().enumerate().map(move |(region, offset)| MoveStep::Word {
                    destination: &self.table,
                    offset: self.entry(region, m.holder.slot),
                    value: m.to_address + offset,
                })
            })
            .collect();
        for &slot in &dirty {
            for (region, &offset) in self.offsets.iter().enumerate() {
                words.push(MoveStep::Word {
                    destination: &self.table,
                    offset: self.entry(region, slot),
                    value: self.absent + offset,
                });
            }
        }
        let submitted = {
            let mut repointed = self.repointed();
            match moves::submit_words_prepared(&self.device, &self.table, &words, &move_permit) {
                Ok(written) => {
                    *repointed = written.or_else(|| copy_written.clone());
                    Ok(())
                }
                Err(error) => Err(error),
            }
        };
        drop(move_permit);
        if let Err(error) = submitted {
            guard.rollback(error.to_string());
            return Err((error.into(), owned));
        }
        self.clear_pending_absent(confirmed.iter().map(|&i| moved[i].holder.slot).chain(dirty));
        // Phase 5 (outside `slabs` and `repointed`): disarm rollback, publish
        // `copy_written` on the `AdoptFence` so unordered consumers await the
        // copy, and drop old `SlabHold`s so each old granule releases behind
        // the pool's newest uses (the copy and repoint among them).
        let previous = guard.disarm();
        fence.submitted(copy_written);
        if !fence.is_settled() {
            pool.state().pending_adopts.push(fence);
        }
        drop(previous);
        Ok(AdoptOutcome::Done(adopted))
    }

    /// A store of fixed slabs, one region of `representation` over
    /// `extents` (a slab's rows) each, holding `images` (`None` a free
    /// slot), in storage of their own: a slab view's copy
    /// (`TensorInner::copy_of`). Its free slots name its first slab.
    pub(crate) fn copy(
        charges: &Charges,
        representation: RepresentationId,
        extents: &[u64],
        images: &[Option<Vec<u8>>],
    ) -> Result<Arc<Self>, TensorError> {
        let device = charges.device();
        let id = crate::driver::fresh_allocation_identity();
        let capacity = images.len();
        let table = Self::allocate_table(charges, Contract::DeviceOnly, 1, capacity, None)?;
        let slabs = images
            .iter()
            .enumerate()
            .map(|(slot, image)| {
                image
                    .as_ref()
                    .map(|bytes| {
                        let slab = TensorInner::from_host_in(charges, representation, extents, bytes, Some(table.access_group().clone()))?;
                        Ok::<_, TensorError>(Slab::new(
                            vec![(slab.allocation().clone(), 0)],
                            SlabHold::new(id, slot, None, None),
                        ))
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let address = |slab: &Slab| device.allocation_address(&slab.regions[0].0, 0);
        let absent = slabs.iter().flatten().next().map_or(0, address);
        let words = seismic_lang::registry::record_table(slabs.iter().map(|slab| slab.as_ref().map_or(absent, address)));
        // Fresh: nothing uses it yet.
        table.storage().write(0, &words)?;
        let backed: Box<[AtomicBool]> = slabs
            .iter()
            .map(|slab| AtomicBool::new(slab.is_some()))
            .collect();
        let backed_count = AtomicUsize::new(slabs.iter().filter(|slab| slab.is_some()).count());
        Ok(Arc::new(Self {
            id,
            device: device.clone(),
            pool: None,
            table,
            capacity,
            slab_bytes: crate::layout::canonical(representation, extents)?.byte_len,
            offsets: vec![0],
            region_ids: vec![crate::driver::fresh_allocation_identity()],
            absent,
            lent: 0,
            lent_regions: Vec::new(),
            generation: AtomicU64::new(0),
            mutate: Mutex::new(()),
            slabs: Mutex::new(Slabs::from_map(
                slabs
                    .into_iter()
                    .enumerate()
                    .filter_map(|(slot, slab)| slab.map(|slab| (slot, slab)))
                    .collect(),
            )),
            backed,
            backed_count,
            repointed: Mutex::new(None),
            device_repoints: AtomicU64::new(0),
            has_pending_absent: AtomicBool::new(false),
            pending_absent: Mutex::new(BTreeSet::new()),
        }))
    }
}

impl Drop for Slots {
    fn drop(&mut self) {
        if let Some(pool) = &self.pool {
            pool.state().stores.remove(&self.id);
        }
        // Each slab's granule leaves once no view of it remains.
    }
}

/// A slab store over a pool: each slab one of its granules, claimed in
/// process, its region addresses in the store's table.
pub struct SlabStore {
    slots: Arc<Slots>,
    geometry: SlabGeometry,
    /// Each region's logical tensor's alias identity.
    aliases: Vec<u64>,
}

impl SlabStore {
    /// A store of `geometry` over `pool`, its leading slabs lent: `lent`
    /// holds one tensor per region (none for a store with no lent slabs),
    /// each a contiguous canonical view on the pool's device of a whole
    /// number of the region's slab rows, all as many slabs, which the store
    /// views for its life and never frees. Every other slot is free. Refused
    /// where a slab is larger than a granule and some slot is not lent, its
    /// alignment is not one every granule has, a region does not lie in the
    /// slab apart from every other, or the lent tensors do not match the
    /// regions or lie in a slab's bytes. Its address table is allocated
    /// through `charges`.
    ///
    /// # Panics
    /// Where `charges` are of another device than the pool's.
    pub fn in_pool(charges: &Charges, pool: &Pool, geometry: SlabGeometry, lent: &[Arc<TensorInner>]) -> Result<Self, TensorError> {
        let shared = &pool.0;
        let refused = |why: String| TensorError::SlabLayout(why);
        if geometry.rows_per_slab == 0 {
            return Err(refused("a slab holds at least one row".into()));
        }
        if geometry.slab_alignment == 0 || BLOCK_ALIGNMENT % geometry.slab_alignment != 0 {
            return Err(refused(format!(
                "a slab aligned to {} bytes lies in no granule, each aligned to {BLOCK_ALIGNMENT}",
                geometry.slab_alignment
            )));
        }
        // Each region's bytes of a slab, which lie in it apart from every
        // other's: binding's no-alias check takes two regions of one slab
        // as sharing none (`api::tensor::Reaching`).
        let spans = geometry
            .regions
            .iter()
            .map(|(representation, row_shape, offset)| -> Result<std::ops::Range<u64>, TensorError> {
                let slab_extents = std::iter::once(geometry.rows_per_slab).chain(row_shape.iter().copied()).collect::<Vec<_>>();
                let bytes = crate::layout::canonical(*representation, &slab_extents)?.byte_len;
                offset
                    .checked_add(bytes)
                    .filter(|&end| end <= geometry.slab_bytes)
                    .map(|end| *offset..end)
                    .ok_or_else(|| refused(format!("a slab region of {bytes} bytes at {offset} exceeds its {}-byte slab", geometry.slab_bytes)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if spans.iter().enumerate().any(|(index, span)| spans[..index].iter().any(|earlier| crate::api::tensor::meet(earlier, span))) {
            return Err(refused("two regions of a slab share bytes".into()));
        }
        let device = &shared.device;
        charges.of_device(device);
        let id = crate::driver::fresh_allocation_identity();
        let capacity = geometry.capacity;
        let mut slabs = BTreeMap::new();
        let lent_slabs = match lent {
            [] => 0,
            lent if lent.len() != geometry.regions.len() => {
                return Err(refused("a store's lent slabs take one tensor per region".into()))
            }
            lent => {
                let mut count = None;
                for (tensor, (representation, row_shape, _)) in lent.iter().zip(&geometry.regions) {
                    let slab_extents = std::iter::once(geometry.rows_per_slab).chain(row_shape.iter().copied()).collect::<Vec<_>>();
                    let slab = crate::layout::canonical(*representation, &slab_extents)?;
                    let rows = tensor.extents().first().copied().unwrap_or(0);
                    let whole = rows % geometry.rows_per_slab == 0
                        && tensor.representation() == *representation
                        && tensor.extents()[1..] == row_shape[..]
                        && Arc::ptr_eq(tensor.device(), device)
                        && !tensor.is_slab_view()
                        && crate::layout::canonical(*representation, tensor.extents())?.strides == tensor.strides()
                        && tensor.byte_len() == rows / geometry.rows_per_slab * slab.byte_len
                        // A slab's bytes are its store's alone: a view of
                        // one is never lent to another.
                        && tensor.slab_hold().is_none();
                    let slabs_of = rows / geometry.rows_per_slab;
                    if !whole || count.is_some_and(|count| count != slabs_of) {
                        return Err(refused(
                            "a lent tensor is a contiguous canonical view of whole slab rows of its region, \
                             as many slabs as every other's, on the pool's device, of no slab's bytes"
                                .into(),
                        ));
                    }
                    count = Some(slabs_of);
                }
                // A store that lends lends at least one slab, so its lent
                // regions are exactly the bytes it reaches through them.
                let count = usize::try_from(count.unwrap_or(0)).ok().filter(|&count| (1..=capacity).contains(&count)).ok_or_else(|| {
                    refused(format!("a store lends from one slab up to its {capacity} slots"))
                })?;
                for slot in 0..count {
                    let regions = lent
                        .iter()
                        .zip(&geometry.regions)
                        .map(|(tensor, (representation, row_shape, _))| {
                            let slab_extents = std::iter::once(geometry.rows_per_slab).chain(row_shape.iter().copied()).collect::<Vec<_>>();
                            let bytes = crate::layout::canonical(*representation, &slab_extents)?.byte_len;
                            Ok::<_, TensorError>((tensor.allocation().clone(), tensor.byte_offset() + slot as u64 * bytes))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    slabs.insert(slot, Slab::new(regions, SlabHold::new(id, slot, None, None)));
                }
                count
            }
        };
        // A slot not lent is free, naming the pool's absent granule, and is
        // backed by one of its granules: its slab is one.
        if lent_slabs < capacity && geometry.slab_bytes > shared.granule {
            return Err(refused(format!(
                "a slab of {} bytes exceeds the pool's {}-byte granule",
                geometry.slab_bytes, shared.granule
            )));
        }
        let table_contract = if shared.absent.allocation.storage().host_address().is_some()
            && charges.entry(shared.contract).is_some()
            && charges.of(shared.contract, 0).is_ok()
        {
            shared.contract
        } else {
            Contract::DeviceOnly
        };
        let table = Slots::allocate_table(
            charges,
            table_contract,
            geometry.regions.len(),
            capacity,
            Some(shared.absent.allocation.access_group().clone()),
        )?;
        let offsets = geometry.regions.iter().map(|(_, _, offset)| *offset).collect::<Vec<_>>();
        let absent = device.allocation_address(&shared.absent.allocation, 0);
        let slots = Arc::new(Slots {
            id,
            device: device.clone(),
            pool: Some(shared.clone()),
            table,
            capacity,
            slab_bytes: geometry.slab_bytes,
            region_ids: (0..offsets.len())
                .map(|_| crate::driver::fresh_allocation_identity())
                .collect(),
            offsets,
            absent,
            lent: lent_slabs,
            lent_regions: lent.iter().map(|tensor| (tensor.allocation().clone(), tensor.byte_offset())).collect(),
            generation: AtomicU64::new(0),
            mutate: Mutex::new(()),
            slabs: Mutex::new(Slabs::default()),
            backed: (0..capacity)
                .map(|slot| AtomicBool::new(slot < lent_slabs))
                .collect(),
            backed_count: AtomicUsize::new(lent_slabs),
            repointed: Mutex::new(None),
            device_repoints: AtomicU64::new(0),
            has_pending_absent: AtomicBool::new(false),
            pending_absent: Mutex::new(BTreeSet::new()),
        });
        let words = seismic_lang::registry::record_table((0..slots.offsets.len()).flat_map(|region| {
            let slots = &slots;
            let slabs = &slabs;
            (0..capacity).map(move |slot| match slabs.get(&slot) {
                Some(slab) => {
                    let (allocation, offset) = &slab.regions[region];
                    slots.device.allocation_address(allocation, *offset)
                }
                None => slots.absent + slots.offsets[region],
            })
        }));
        // Fresh: nothing uses it yet.
        slots.table.storage().write(0, &words)?;
        *slots.slabs() = Slabs::from_map(slabs);
        shared.state().stores.insert(slots.id, Arc::downgrade(&slots));
        let aliases = (0..geometry.regions.len()).map(|_| crate::driver::fresh_allocation_identity()).collect();
        Ok(Self { slots, geometry, aliases })
    }

    pub fn geometry(&self) -> &SlabGeometry {
        &self.geometry
    }

    /// The slots whose slabs are lent.
    pub fn lent(&self) -> usize {
        self.slots.lent
    }

    /// The backed slots, in order.
    pub fn backed(&self) -> Vec<usize> {
        self.slots.slabs().slots.keys().copied().collect()
    }

    /// The number of backed slots, without allocating or locking.
    pub fn backed_count(&self) -> usize {
        self.slots.backed_count.load(Ordering::Acquire)
    }

    /// Whether `slot` is backed by a slab, without creating a view or
    /// bumping `Slab::views`.
    pub fn is_backed(&self, slot: usize) -> bool {
        self.slots.is_backed(slot)
    }

    /// Count of device-ordered table repoints (`moves::submit`) submitted for
    /// this store so far. Callers that grow slabs concurrently with in-flight
    /// GPU work compare this before and after [`Self::add_slabs`] to know
    /// whether the new table entries are queued behind already-submitted device
    /// work rather than immediately visible.
    pub fn device_repoints(&self) -> u64 {
        self.slots.device_repoints.load(Ordering::Acquire)
    }

    /// Region `region`'s table: `[capacity, 2]` u32, one 64-bit address an
    /// entry, what a record port binds the region's records through.
    pub fn table(&self, region: usize) -> Result<TensorInner, TensorError> {
        if region >= self.slots.offsets.len() {
            return Err(TensorError::SlabLayout("unknown slab region".into()));
        }
        self.slots.flush_pending_absent()?;
        let u32 = seismic_lang::registry::dense(seismic_lang::types::DType::U32);
        let capacity = self.slots.capacity as u64;
        let layout = crate::layout::canonical(u32, &[capacity, 2])?;
        assert_eq!(layout.byte_len, self.slots.region_bytes(), "invariant violated: a region's table view is its entries");
        Ok(TensorInner::new_view(
            self.slots.device.clone(),
            self.slots.table.clone(),
            self.slots.region_offset(region),
            layout.byte_len,
            u32,
            vec![capacity, 2],
            layout.strides,
        ))
    }

    /// The rows of region `region` of slot `slot`'s slab, holding its
    /// granule; none for a free slot.
    pub fn slab_region(&self, slot: usize, region: usize) -> Result<Option<TensorInner>, TensorError> {
        let (representation, row_shape, _) = self
            .geometry
            .regions
            .get(region)
            .ok_or_else(|| TensorError::SlabLayout("unknown slab region".into()))?;
        let extents = std::iter::once(self.geometry.rows_per_slab).chain(row_shape.iter().copied()).collect::<Vec<_>>();
        self.slots.region_view(slot, region, *representation, &extents)
    }

    /// Attach an unsettled [`AdoptFence`] to backed `slot` so downstream tests
    /// can deterministically exercise the window between `Slots::adopt` and
    /// copy settlement on any backend.
    #[cfg(feature = "fixtures")]
    pub fn attach_pending_adopt_for_test(&self, slot: usize) -> PendingAdoptGate {
        let fence = Arc::new(AdoptFence::pending());
        let mut guard = self.slots.slabs();
        let slab = guard.slots.get_mut(&slot).expect("backed slot for pending adopt test");
        Arc::get_mut(&mut slab.hold)
            .expect("unique slab hold when attaching pending adopt")
            .adopt = Some(fence.clone());
        PendingAdoptGate(fence)
    }

    /// The logical tensor of region `region`: its rows over every slot,
    /// bound through the region's table, which stays valid as slabs are
    /// added and freed.
    pub fn logical_region(&self, region: usize) -> Result<TensorInner, TensorError> {
        let (representation, row_shape, _) = self
            .geometry
            .regions
            .get(region)
            .ok_or_else(|| TensorError::SlabLayout("unknown slab region".into()))?;
        TensorInner::slabbed(
            &self.slots,
            region,
            *representation,
            self.geometry.rows_per_slab,
            self.geometry.logical_rows,
            row_shape,
            self.aliases[region],
        )
    }

    /// Back the lowest free slot with a granule of the pool, in process
    /// where one is free and otherwise by growing the pool, admitted by its
    /// entry (refused with its capacity error only where the entry refuses
    /// the block), its bytes as `fill` says. Never waits on device work.
    pub fn add_slab(&self, fill: SlabFill) -> Result<usize, TensorError> {
        self.add_slabs(1, fill).map(|slots| slots[0])
    }

    /// Like [`Self::add_slab`], skipping slots below `start_slot` (so leading
    /// read-only zero slots such as a recurrent store's zero-seed bank may
    /// remain unbacked and read the pool's zeroed absent granule).
    pub fn add_slab_from(&self, start_slot: usize, fill: SlabFill) -> Result<usize, TensorError> {
        self.add_slabs_from(start_slot, 1, fill).map(|slots| slots[0])
    }

    /// Back the `count` lowest free slots with granules of the pool in one
    /// batch, growing the pool outside locks as needed (admitted by its entry),
    /// with bytes as `fill` says. Zeroing of non-fresh device granules and
    /// table repointing are batched into a single submission. On refusal (too
    /// few free slots, or pool growth/submission failure), no slot is backed
    /// and any already-claimed granules are returned cleanly. Never waits on
    /// device work.
    pub fn add_slabs(&self, count: usize, fill: SlabFill) -> Result<Vec<usize>, TensorError> {
        self.add_slabs_from(0, count, fill)
    }

    /// Like [`Self::add_slabs`], skipping slots below `start_slot`.
    pub fn add_slabs_from(&self, start_slot: usize, count: usize, fill: SlabFill) -> Result<Vec<usize>, TensorError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let slots = &self.slots;
        let pool = slots.pool.as_ref().expect("a store that adds slabs is a pool's");
        // Serialize mutations under `mutate` while keeping `slabs` a leaf lock:
        // `region_view` (called by request service to answer parked GPU kernels)
        // only acquires `slabs`, so it never blocks behind `pool.grow_once()`,
        // `moves::submit()`, or `slots.point_many()` (which may wait on
        // `device.native.order` or CUDA driver allocation).
        let _mutate = slots.mutate();
        let free_slots: Vec<usize> = {
            let slabs = slots.slabs();
            (start_slot..slots.capacity)
                .filter(|slot| !slabs.slots.contains_key(slot))
                .take(count)
                .collect()
        };
        if free_slots.len() < count {
            return Err(TensorError::SlabLayout("all slab slots are backed".into()));
        }
        struct ClaimedSlab {
            slot: usize,
            address: u64,
            base: u64,
            fresh: bool,
            block: Arc<Allocation>,
            hold: Arc<SlabHold>,
        }
        // Any already-claimed granules drop their `SlabHold` -> `GranuleHold`
        // if a subsequent grow, zero, or repoint fails, returning them cleanly.
        let mut claimed = Vec::with_capacity(count);
        let mut next = 0;
        while next < free_slots.len() {
            {
                let mut state = pool.state();
                while next < free_slots.len() {
                    let slot = free_slots[next];
                    let holder = Holder { store: slots.id, slot };
                    let Some(Claimed { granule, address, zero: fresh }) = state.granules.take(holder) else {
                        break;
                    };
                    let block = state.granules.block(granule.block).allocation.clone();
                    let hold = SlabHold::new(
                        slots.id,
                        slot,
                        Some(GranuleHold { pool: pool.clone(), granule }),
                        None,
                    );
                    let base = u64::from(granule.index) * pool.granule;
                    claimed.push(ClaimedSlab { slot, address, base, fresh, block, hold });
                    next += 1;
                }
            }
            if next < free_slots.len() {
                // Neither `slots.slabs()` nor `pool.state()` is held while growing,
                // so no driver call runs under a lock. Growth is single-flight
                // through `PoolShared::grow_once`: concurrent callers wait for the
                // active growth to install and then re-check for a free granule
                // rather than over-admitting a second block.
                pool.grow_once(fill).map_err(TensorError::Execution)?;
            }
        }
        let mut copies = Vec::new();
        if fill == SlabFill::Zeroed {
            // No work in flight reads a claimed granule: its last reader ended.
            // The host zeroes storage it addresses; else the pool's absent
            // granule, zero, is copied over all non-fresh granules in one
            // batched submission together with the table repoint, never a
            // waited staging write.
            for item in &claimed {
                if !item.fresh {
                    match item.block.storage().host_address() {
                        Some(_) => crate::driver::write_zeros(item.block.storage(), item.base, slots.slab_bytes)?,
                        None => copies.push(MoveStep::Copy {
                            source: &pool.absent.allocation,
                            source_offset: 0,
                            destination: &item.block,
                            destination_offset: item.base,
                            bytes: slots.slab_bytes,
                        }),
                    }
                }
            }
        }
        if !copies.is_empty() {
            // Batch the zeroing copies before the table word writes in one
            // ordered submission and record its completion in `repointed` so
            // later host table writes cannot overtake it.
            let dirty = slots.pending_absent_excluding(|slot| claimed.iter().any(|item| item.slot == slot));
            copies.reserve((claimed.len() + dirty.len()) * slots.offsets.len());
            for item in &claimed {
                for (region, &region_offset) in slots.offsets.iter().enumerate() {
                    copies.push(MoveStep::Word {
                        destination: &slots.table,
                        offset: slots.entry(region, item.slot),
                        value: item.address + region_offset,
                    });
                }
            }
            for &slot in &dirty {
                for (region, &region_offset) in slots.offsets.iter().enumerate() {
                    copies.push(MoveStep::Word {
                        destination: &slots.table,
                        offset: slots.entry(region, slot),
                        value: slots.absent + region_offset,
                    });
                }
            }
            let mut repointed = slots.repointed();
            let completion = moves::submit(&slots.device, &slots.table, &copies)?;
            if completion.is_some() {
                slots.device_repoints.fetch_add(1, Ordering::Release);
            }
            *repointed = completion;
            slots.clear_pending_absent(claimed.iter().map(|item| item.slot).chain(dirty));
        } else {
            let updates: Vec<(usize, u64)> = claimed.iter().map(|item| (item.slot, item.address)).collect();
            slots.point_many(&updates)?;
        }
        {
            let mut slabs = slots.slabs();
            let added = claimed.len();
            for item in claimed {
                let slot = item.slot;
                slabs.insert(
                    slot,
                    Slab::new(
                        slots.offsets.iter().map(|offset| (item.block.clone(), item.base + offset)).collect(),
                        item.hold,
                    ),
                );
                slots.backed[slot].store(true, Ordering::Release);
            }
            slots.backed_count.fetch_add(added, Ordering::Release);
            slots.generation.fetch_add(1, Ordering::AcqRel);
        }
        Ok(free_slots)
    }

    /// Back `count` slots starting at `start_slot` by aliasing contiguous slices
    /// of `backing` (stride `slot_stride_bytes >= self.slab_bytes`).
    ///
    /// Aliased slots hold `Arc<Allocation>` references to `backing` with
    /// `granule: None` (outside the pool's granule tracker, never migrated or
    /// returned to the pool), and point their device address-table entries at
    /// `backing_address + i * slot_stride_bytes + region_offset`.
    ///
    /// Intended for flight-serialized scratch shared across multiple `SlabStore`
    /// groups that never execute concurrently.
    pub fn alias_buffer_from(
        &self,
        start_slot: usize,
        count: usize,
        backing: &TensorInner,
        slot_stride_bytes: u64,
    ) -> Result<Vec<usize>, TensorError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let slots = &self.slots;
        if !Arc::ptr_eq(backing.device(), &slots.device) {
            return Err(TensorError::SlabLayout("aliased backing tensor is on a different device".into()));
        }
        if backing.is_slab_view() || backing.slab_hold().is_some() {
            return Err(TensorError::SlabLayout("aliased backing tensor must not be a slab view".into()));
        }
        if slot_stride_bytes < slots.slab_bytes {
            return Err(TensorError::SlabLayout(format!(
                "aliased slot stride {slot_stride_bytes} is smaller than slab size {}",
                slots.slab_bytes
            )));
        }
        let end_slot = start_slot
            .checked_add(count)
            .ok_or_else(|| TensorError::SlabLayout("aliased slot range overflows".into()))?;
        if end_slot > slots.capacity {
            return Err(TensorError::SlabLayout(format!(
                "aliased slot range {start_slot}..{end_slot} exceeds slab capacity {}",
                slots.capacity
            )));
        }
        let needed = (count as u64)
            .checked_mul(slot_stride_bytes)
            .ok_or_else(|| TensorError::SlabLayout("aliased backing byte size overflows".into()))?;
        if backing.byte_len() < needed {
            return Err(TensorError::SlabLayout(format!(
                "aliased backing tensor has {} bytes but {count} x {slot_stride_bytes} = {needed} are required",
                backing.byte_len()
            )));
        }
        let _mutate = slots.mutate();
        {
            let slabs = slots.slabs();
            for slot in start_slot..end_slot {
                if slabs.slots.contains_key(&slot) {
                    return Err(TensorError::SlabLayout(format!("aliased slot {slot} is already backed")));
                }
            }
        }
        let allocation = backing.allocation().clone();
        let backing_offset = backing.byte_offset();
        let updates: Vec<(usize, u64)> = (0..count)
            .map(|i| {
                let slot = start_slot + i;
                let base = backing_offset + (i as u64) * slot_stride_bytes;
                let address = slots.device.allocation_address(&allocation, base);
                (slot, address)
            })
            .collect();
        slots.point_many(&updates)?;
        {
            let mut slabs = slots.slabs();
            for i in 0..count {
                let slot = start_slot + i;
                let base = backing_offset + (i as u64) * slot_stride_bytes;
                let hold = SlabHold::new(slots.id, slot, None, None);
                slabs.insert(
                    slot,
                    Slab::new(
                        slots.offsets.iter().map(|offset| (allocation.clone(), base + offset)).collect(),
                        hold,
                    ),
                );
                slots.backed[slot].store(true, Ordering::Release);
            }
            slots.backed_count.fetch_add(count, Ordering::Release);
            slots.generation.fetch_add(1, Ordering::AcqRel);
        }
        Ok((start_slot..end_slot).collect())
    }

    /// Permute backed slots according to `moves` (`(from_slot, to_slot)` pairs)
    /// while no device work or external views hold those slots.
    ///
    /// - Chains and cycles consisting strictly of pool-backed slots (`>= lent`)
    ///   are permuted in O(1) with **zero weight-byte copies** by swapping slab
    ///   ownership, rebinding pool granule holders, and issuing one batched
    ///   table repoint (`point_many`).
    /// - Chains and cycles touching fixed lent slots (`< lent`) copy region
    ///   bytes in hazard-free waves via `moves::submit_multi_domain` (working
    ///   across CUDA, Metal, Vulkan, and CPU), using `scratch_slot` when a
    ///   closed cycle needs a scratch slab or a single transient `slab_bytes`
    ///   allocation through `charges` if no free slot exists.
    pub fn permute_slots(
        &self,
        moves: &[(usize, usize)],
        scratch_slot: Option<usize>,
        charges: &Charges,
    ) -> Result<(), TensorError> {
        let never_stop = AtomicBool::new(false);
        let _ = self.permute_slots_until(moves, scratch_slot, charges, &never_stop)?;
        Ok(())
    }

    /// Preemptible variant of [`Self::permute_slots`]: polls `stop` before
    /// starting, between `<= 16 MiB` copy-chain waves, and between copy-cycle
    /// steps, waiting for each submitted wave to complete before returning the
    /// exact `(from_slot, to_slot)` moves physically completed on the device.
    ///
    /// When a `< lent` closed cycle is preempted mid-way and `scratch_slot` is
    /// a free backed slot not in `moves`, the cycle's tail occupant is left
    /// parked in `scratch_slot` and reported as `(tail, scratch_slot)` alongside
    /// the completed backwards shifts so the caller's slot map stays 100%
    /// consistent and resumes as an open chain on the next idle pass.
    pub fn permute_slots_until(
        &self,
        moves: &[(usize, usize)],
        scratch_slot: Option<usize>,
        charges: &Charges,
        stop: &AtomicBool,
    ) -> Result<Vec<(usize, usize)>, TensorError> {
        self.permute_slots_with_stop(moves, scratch_slot, charges, || stop.load(Ordering::Acquire))
    }

    fn permute_slots_with_stop(
        &self,
        moves: &[(usize, usize)],
        scratch_slot: Option<usize>,
        charges: &Charges,
        mut should_stop: impl FnMut() -> bool,
    ) -> Result<Vec<(usize, usize)>, TensorError> {
        let filtered: Vec<(usize, usize)> = moves.iter().copied().filter(|&(from, to)| from != to).collect();
        if filtered.is_empty() {
            return Ok(Vec::new());
        }
        let slots = &self.slots;
        let mut forward: BTreeMap<usize, usize> = BTreeMap::new();
        let mut incoming: BTreeSet<usize> = BTreeSet::new();
        for &(from, to) in &filtered {
            if from >= slots.capacity || to >= slots.capacity {
                return Err(TensorError::SlabLayout(format!(
                    "permute_slots ({from} -> {to}) exceeds slab capacity {}",
                    slots.capacity
                )));
            }
            if forward.insert(from, to).is_some() {
                return Err(TensorError::SlabLayout(format!("duplicate permute_slots source {from}")));
            }
            if !incoming.insert(to) {
                return Err(TensorError::SlabLayout(format!("duplicate permute_slots destination {to}")));
            }
        }
        if should_stop() {
            return Ok(Vec::new());
        }
        // Decompose into disjoint open chains (from not in incoming) and closed cycles.
        let mut visited: BTreeSet<usize> = BTreeSet::new();
        let mut pointer_cycles: Vec<Vec<usize>> = Vec::new();
        let mut copy_chains: Vec<Vec<usize>> = Vec::new();
        let mut copy_cycles: Vec<Vec<usize>> = Vec::new();
        for &start in forward.keys() {
            if incoming.contains(&start) || visited.contains(&start) {
                continue;
            }
            let mut chain = vec![start];
            visited.insert(start);
            let mut cur = start;
            while let Some(&next) = forward.get(&cur) {
                chain.push(next);
                visited.insert(next);
                cur = next;
            }
            if chain.iter().all(|&s| s >= slots.lent) && slots.pool.is_some() {
                // Close open chain `s_0 -> ... -> s_k` (where `s_k` is free) into
                // a zero-copy granule rotation `s_0 -> ... -> s_k -> s_0`.
                pointer_cycles.push(chain);
            } else {
                copy_chains.push(chain);
            }
        }
        for &start in forward.keys() {
            if visited.contains(&start) {
                continue;
            }
            let mut cycle = Vec::new();
            let mut cur = start;
            while visited.insert(cur) {
                cycle.push(cur);
                cur = forward[&cur];
            }
            if cycle.len() >= 2 {
                if cycle.iter().all(|&s| s >= slots.lent) && slots.pool.is_some() {
                    pointer_cycles.push(cycle);
                } else {
                    copy_cycles.push(cycle);
                }
            }
        }

        let _mutate = slots.mutate();

        // Wait for any pending adopt fences on touched slots outside `slabs`.
        let adopt_fences: Vec<Arc<AdoptFence>> = {
            let slabs = slots.slabs();
            visited
                .iter()
                .filter_map(|slot| slabs.slots.get(slot)?.hold.adopt.clone())
                .collect()
        };
        for fence in adopt_fences {
            if should_stop() {
                return Ok(Vec::new());
            }
            fence.wait()?;
        }

        let mut completed: Vec<(usize, usize)> = Vec::with_capacity(filtered.len());

        // Phase 1: Zero-copy pointer-table swaps for all pure `>= lent` cycles.
        if !pointer_cycles.is_empty() {
            if should_stop() {
                return Ok(completed);
            }
            let pool = slots.pool.as_ref().expect("pointer_cycles require a pool");
            let mut rebinds: Vec<(GranuleId, usize)> = Vec::new();
            let mut updates: Vec<(usize, u64)> = Vec::new();
            {
                let slabs = slots.slabs();
                for cycle in &pointer_cycles {
                    for (i, &from) in cycle.iter().enumerate() {
                        let to = cycle[(i + 1) % cycle.len()];
                        let slab = slabs.slots.get(&from).ok_or_else(|| {
                            TensorError::SlabLayout(format!("permute_slots slot {from} is not backed"))
                        })?;
                        if Arc::strong_count(&slab.hold) != 1 {
                            return Err(TensorError::SlabLayout(format!(
                                "permute_slots slot {from} still has active views"
                            )));
                        }
                        let granule = slab.granule().ok_or_else(|| {
                            TensorError::SlabLayout(format!(
                                "permute_slots slot {from} is not pool-backed"
                            ))
                        })?;
                        let base_address = slots
                            .device
                            .allocation_address(&slab.regions[0].0, slab.regions[0].1 - slots.offsets[0]);
                        rebinds.push((granule, to));
                        updates.push((to, base_address));
                    }
                }
            }
            // Repoint the slab address table first so any `point_many` error
            // leaves `pool` granule holders, `slabs`, and `generation`
            // completely untouched.
            slots.point_many(&updates)?;
            // Update pool granule holder records (leaf lock, never nested with `slabs`).
            {
                let mut state = pool.state();
                for &(granule, to) in &rebinds {
                    state.granules.rebind_holder(granule, Holder { store: slots.id, slot: to });
                }
            }
            // Rotate `Slab` ownership in `slabs` without dropping any `GranuleHold`.
            {
                let mut slabs = slots.slabs();
                for cycle in &pointer_cycles {
                    let taken: Vec<Slab> = cycle
                        .iter()
                        .map(|&slot| slabs.take(slot).expect("validated backed above"))
                        .collect();
                    for (i, slab) in taken.into_iter().enumerate() {
                        let to = cycle[(i + 1) % cycle.len()];
                        let inner = Arc::try_unwrap(slab.hold)
                            .ok()
                            .expect("validated strong_count == 1 under mutate lock");
                        let hold = SlabHold::new(inner.store, to, inner.granule, inner.adopt);
                        slabs.insert(to, Slab::new(slab.regions, hold));
                    }
                }
                slots.generation.fetch_add(1, Ordering::AcqRel);
            }
            for cycle in &pointer_cycles {
                for (i, &from) in cycle.iter().enumerate() {
                    let to = cycle[(i + 1) % cycle.len()];
                    if forward.get(&from) == Some(&to) {
                        completed.push((from, to));
                    }
                }
            }
        }

        // Phase 2: Hazard-free, `<= 16 MiB` preemptible wave copies for any chains/cycles touching `0..lent`.
        if !copy_chains.is_empty() || !copy_cycles.is_empty() {
            const MAX_COPY_WAVE_BYTES: u64 = 16 * 1024 * 1024;
            let region_bytes: Vec<u64> = self
                .geometry
                .regions
                .iter()
                .map(|(rep, row_shape, _)| {
                    let mut extents = Vec::with_capacity(row_shape.len() + 1);
                    extents.push(self.geometry.rows_per_slab);
                    extents.extend_from_slice(row_shape);
                    crate::layout::canonical(*rep, &extents).map(|layout| layout.byte_len)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let slot_copy_bytes = region_bytes.iter().copied().sum::<u64>().max(1);
            let max_pairs_per_wave = (MAX_COPY_WAVE_BYTES / slot_copy_bytes).max(1) as usize;

            let usable_scratch = scratch_slot.filter(|&s| s < slots.capacity && !visited.contains(&s));
            let mut slot_regions: BTreeMap<usize, Vec<(Arc<Allocation>, u64)>> = BTreeMap::new();
            {
                let slabs = slots.slabs();
                for &slot in copy_chains.iter().flatten().chain(copy_cycles.iter().flatten()) {
                    if slot_regions.contains_key(&slot) {
                        continue;
                    }
                    let slab = slabs.slots.get(&slot).ok_or_else(|| {
                        TensorError::SlabLayout(format!("permute_slots copy slot {slot} is not backed"))
                    })?;
                    slot_regions.insert(slot, slab.regions.clone());
                }
                if let Some(scratch) = usable_scratch {
                    if let Some(slab) = slabs.slots.get(&scratch) {
                        slot_regions.insert(scratch, slab.regions.clone());
                    }
                }
            }
            let scratch_is_slot = usable_scratch.is_some_and(|s| slot_regions.contains_key(&s));

            let submit_copy_wave = |pairs: &[(&[(Arc<Allocation>, u64)], &[(Arc<Allocation>, u64)])]| -> Result<Option<Arc<dyn DeviceCompletion>>, TensorError> {
                let mut domains: Vec<&Arc<Allocation>> = Vec::new();
                let mut steps: Vec<MoveStep<'_>> = Vec::with_capacity(pairs.len() * region_bytes.len());
                for &(src, dst) in pairs {
                    for (r, &bytes) in region_bytes.iter().enumerate() {
                        if bytes == 0 {
                            continue;
                        }
                        domains.push(&src[r].0);
                        domains.push(&dst[r].0);
                        steps.push(MoveStep::Copy {
                            source: &src[r].0,
                            source_offset: src[r].1,
                            destination: &dst[r].0,
                            destination_offset: dst[r].1,
                            bytes,
                        });
                    }
                }
                Ok(moves::submit_multi_domain(&slots.device, &domains, &steps)?)
            };

            let mut stopped = false;
            // Open chains: copy backwards in bounded `<= 16 MiB` waves, waiting on each
            // wave before recording its edges and polling `should_stop`.
            let max_chain_steps = copy_chains.iter().map(|c| c.len().saturating_sub(1)).max().unwrap_or(0);
            'chains: for step in 0..max_chain_steps {
                let mut step_edges: Vec<(usize, usize)> = Vec::new();
                for chain in &copy_chains {
                    let edges = chain.len() - 1;
                    if step < edges {
                        let idx = edges - 1 - step;
                        step_edges.push((chain[idx], chain[idx + 1]));
                    }
                }
                for chunk in step_edges.chunks(max_pairs_per_wave) {
                    if should_stop() {
                        stopped = true;
                        break 'chains;
                    }
                    let wave: Vec<(&[(Arc<Allocation>, u64)], &[(Arc<Allocation>, u64)])> = chunk
                        .iter()
                        .map(|&(src, dst)| (slot_regions[&src].as_slice(), slot_regions[&dst].as_slice()))
                        .collect();
                    if let Some(completion) = submit_copy_wave(&wave)? {
                        completion.ended()?;
                    }
                    completed.extend_from_slice(chunk);
                }
            }
            // Closed cycles touching `< lent`: save last -> scratch, shift backwards, restore scratch -> first.
            // When `scratch_is_slot`, preemption can stop after any single slab copy by leaving `last`
            // parked in `usable_scratch` and reporting `(last, scratch)` + the completed shifts.
            if !stopped && !copy_cycles.is_empty() {
                let transient_scratch: Option<Vec<(Arc<Allocation>, u64)>> = if !scratch_is_slot {
                    if should_stop() {
                        return Ok(completed);
                    }
                    let alloc = charges.allocate_contract(
                        Contract::DeviceOnly,
                        slots.slab_bytes,
                        self.geometry.slab_alignment,
                        None,
                    )?;
                    Some(slots.offsets.iter().map(|&offset| (alloc.clone(), offset)).collect())
                } else {
                    None
                };
                let scratch_regions: &[(Arc<Allocation>, u64)] = match &transient_scratch {
                    Some(regs) => regs.as_slice(),
                    None => slot_regions[&usable_scratch.expect("validated above")].as_slice(),
                };
                'cycles: for cycle in &copy_cycles {
                    if should_stop() {
                        break 'cycles;
                    }
                    let last = cycle[cycle.len() - 1];
                    if let Some(completion) =
                        submit_copy_wave(&[(slot_regions[&last].as_slice(), scratch_regions)])?
                    {
                        completion.ended()?;
                    }
                    let mut shifted: Vec<(usize, usize)> = Vec::with_capacity(cycle.len() - 1);
                    let mut cycle_preempted = false;
                    for idx in (0..cycle.len() - 1).rev() {
                        if scratch_is_slot && should_stop() {
                            cycle_preempted = true;
                            break;
                        }
                        let src = cycle[idx];
                        let dst = cycle[idx + 1];
                        if let Some(completion) =
                            submit_copy_wave(&[(slot_regions[&src].as_slice(), slot_regions[&dst].as_slice())])?
                        {
                            completion.ended()?;
                        }
                        shifted.push((src, dst));
                    }
                    if cycle_preempted || (scratch_is_slot && should_stop()) {
                        let scratch = usable_scratch.expect("scratch_is_slot implies usable_scratch");
                        completed.push((last, scratch));
                        completed.extend(shifted);
                        break 'cycles;
                    }
                    if let Some(completion) =
                        submit_copy_wave(&[(scratch_regions, slot_regions[&cycle[0]].as_slice())])?
                    {
                        completion.ended()?;
                    }
                    completed.push((last, cycle[0]));
                    completed.extend(shifted);
                }
            }
        }
        Ok(completed)
    }

    /// Free slot `slot`: its entries name the absent slab from now, and its
    /// granule leaves the store once no view of it remains, claimable once
    /// the pool's work submitted by then completes. Never waits on device
    /// work; work in flight may still read the slab, which stays whole until
    /// it completes. False for a free slot; refused for a lent one.
    pub fn free_slab(&self, slot: usize) -> Result<bool, TensorError> {
        self.free_slabs(&[slot]).map(|freed| freed > 0)
    }

    /// Free every backed slot in `indices` in one batched table repoint: each
    /// slot's entries name the absent slab and its granule leaves the store
    /// once no view of it remains, claimable once the pool's work submitted by
    /// then completes.
    ///
    /// If repointing the device address table fails with a device/driver error
    /// (for example a Vulkan `DeviceRefused` under memory pressure), the
    /// absent-slab table repoint is deferred onto `Slots::pending_absent` and
    /// registered with `DeviceInner::pending_slab_repairs` (flushed before the
    /// next device compute submission, table read, or table repoint), while the
    /// slabs and their granules are freed immediately so empty pool blocks can
    /// be returned to relieve memory pressure. Refused (`SlabLayout`) if any
    /// index is a lent slot.
    pub fn free_slabs(&self, indices: &[usize]) -> Result<usize, TensorError> {
        let slots = &self.slots;
        for &slot in indices {
            if slot < slots.lent {
                return Err(TensorError::SlabLayout(format!("slab {slot} is lent, never freed")));
            }
        }
        if indices.is_empty() {
            return Ok(0);
        }
        let _mutate = slots.mutate();
        let present: Vec<usize> = {
            let slabs = slots.slabs();
            let mut unique = BTreeSet::new();
            for &slot in indices {
                if slabs.slots.contains_key(&slot) {
                    unique.insert(slot);
                }
            }
            unique.into_iter().collect()
        };
        if present.is_empty() {
            return Ok(0);
        }
        let updates: Vec<(usize, u64)> = present.iter().map(|&slot| (slot, slots.absent)).collect();
        if let Err(error) = slots.point_many(&updates) {
            tracing::warn!(
                slots = present.len(),
                "deferring absent-slab table repoint for freed slots after device error: {error}"
            );
            slots.defer_absent_repoints(&present);
        }
        let removed: Vec<Slab> = {
            let mut slabs = slots.slabs();
            let mut removed = Vec::with_capacity(present.len());
            for &slot in &present {
                if let Some(slab) = slabs.take(slot) {
                    slots.backed[slot].store(false, Ordering::Release);
                    removed.push(slab);
                }
            }
            if !removed.is_empty() {
                slots.backed_count.fetch_sub(removed.len(), Ordering::Release);
                slots.generation.fetch_add(1, Ordering::AcqRel);
            }
            removed
        };
        let count = removed.len();
        drop(removed);
        Ok(count)
    }
}
