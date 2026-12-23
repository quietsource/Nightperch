//! Host storage for one global allocation.
//!
//! A `Buffer` this crate allocates is a range of one [`PageBlock`]: host
//! pages of its own, never the heap's. A buffer over
//! [`CARVED_LIMIT`] has its block alone; any other is carved from the one
//! block its ledger entry is filling ([`Carver`]), as fresh pages of its own
//! cost a page fault and a zeroing per allocation, tens to hundreds of
//! times a heap allocation of the same size, which is why the carver holds
//! the block it fills across buffers. A block of its own returns to the OS at once as its last
//! buffer drops, so a free reads at once as the process's memory falling,
//! never as others' rising behind an allocator that keeps them; a carved
//! block's return with its entry; and a block's charge is its whole pages,
//! exactly what the OS holds for it.
//!
//! Kernels receive a buffer's address through the launch frame; the runtime
//! reads and writes it through `DeviceService`. The runtime's submission
//! discipline is single-threaded per device: no host access overlaps a
//! launch that binds the buffer, which is what makes the raw address a
//! valid kernel operand.
//!
//! Every byte a buffer takes from the host is charged to the ledger entry
//! its allocation names, and freed from it as the buffer's last handle
//! drops.

use seismic_compiler::errors::ExecutionError;
use seismic_memory::entry::{Backed, Entry, Wiring};
use seismic_memory::{AllocationFailure, HostBlock, PageSize};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock};

/// The pages a [`Carver`] block holds at least: what an entry's small
/// buffers share before it fills another.
const CARVED_BLOCK_PAGES: u64 = 16;

/// The largest buffer carved from an entry's held block; a larger one takes
/// pages of its own. Faulting fresh pages costs far more than zeroing held
/// ones, so every buffer a heap serves from memory it keeps is carved, and
/// the heap keeps what is under its mmap threshold ceiling (32 MiB); this
/// is 1 MiB because the block an entry holds idle is as large as the
/// largest buffer carved, and a buffer of more (weights, state) lives long
/// enough for its faults to amortize.
const CARVED_LIMIT: u64 = 1 << 20;

/// The least alignment of every buffer's first byte, whatever its request:
/// the widest SIMD register the backend emits, as the heap's `max_align_t`
/// and every device's allocation base are a floor no request lowers, so
/// host code that reads a buffer's base in words wider than its elements
/// (an i32 tensor's u64 pairs, a vector of lanes) reads it aligned, and no
/// two buffers share one such word.
pub(crate) const LEAST_ALIGNMENT: u64 = crate::profile::SimdTier::Bits512.bits() as u64 / 8;

/// A host allocation the OS refused, or one no host layout represents.
pub(crate) fn allocation_error(error: AllocationFailure) -> ExecutionError {
    ExecutionError::AllocationFailed(error.to_string())
}

enum Allocation {
    /// Whole host pages of their own ([`WritableBuffer::pages`]), never
    /// tracked by [`Carver`].
    Whole { block: Arc<PageBlock>, bytes: u64 },
    /// A range carved from an entry's filling block ([`Carver`]).
    Carved(PageRange),
    /// Host memory another owner holds ([`Buffer::borrowed`]).
    Borrowed(BorrowedRegion),
}

/// Host pages of their own, every one backed and zero, charged whole to the
/// entry they name and returned to the OS when the last range over them
/// drops: the pages unmap, then their charge is freed, in one change
/// ([`Backed`]).
struct PageBlock(Backed<HostBlock>);

impl PageBlock {
    /// `bytes` (whole host pages) charged to `entry` and allocated, in one
    /// change.
    fn allocate(bytes: u64, entry: &Arc<dyn Entry>) -> Result<Arc<Self>, ExecutionError> {
        let block = Backed::take(entry, bytes, Wiring::Pageable, |_| {
            let block = HostBlock::allocate(bytes, PageSize::Host).map_err(allocation_error)?;
            assert_eq!(block.bytes() as u64, bytes, "invariant violated: a block of whole host pages is that many bytes");
            Ok::<_, ExecutionError>(block)
        })?;
        Ok(Arc::new(Self(block)))
    }

    fn base(&self) -> NonNull<u8> {
        self.0.base()
    }

    fn bytes(&self) -> u64 {
        self.0.bytes() as u64
    }

    fn entry(&self) -> &Arc<dyn Entry> {
        self.0.entry()
    }
}

/// `bytes` logical bytes at `offset` in a block, which the range keeps
/// alive.
struct PageRange {
    /// Taken as the range drops ([`Carver::returned`]).
    block: Option<Arc<PageBlock>>,
    offset: u64,
    /// The logical bytes exposed to the runtime and transfer methods.
    bytes: u64,
}

/// The one owner of how a small buffer takes pages: the block each entry
/// is filling, in which each buffer lies after the one before it. The
/// carver holds the block, so a buffer made and dropped with no sibling
/// alive reuses its pages instead of mapping, faulting and unmapping a
/// block of its own (the cost pooling exists to remove). A full block is
/// replaced and returns as its buffers drop; an idle one is rewound and
/// zeroed in place for the next buffer. The block's charge is the entry's
/// whole pages while the carver holds it; it returns as the entry's holder
/// is gone ([`Entry::on_close`]) with no buffer in the block, or as the
/// last buffer drops once it is, inside that free, never left until an
/// unrelated carve. An entry with no holder (a tally) is closed from the
/// start, so its block returns with its last buffer and nothing idles for
/// the process's life.
#[derive(Default)]
struct Carver {
    filling: Mutex<HashMap<usize, Filling>>,
}

struct Filling {
    block: Arc<PageBlock>,
    /// The bytes of the block already handed out.
    used: u64,
}

impl Drop for PageRange {
    fn drop(&mut self) {
        if let Some(block) = self.block.take() {
            Carver::process().returned(block);
        }
    }
}

impl PageRange {
    fn block(&self) -> &Arc<PageBlock> {
        self.block.as_ref().expect("a range holds its block until it drops")
    }
}

impl Filling {
    /// No buffer lies in the block: the carver holds the only handle, and
    /// handles are only cloned under its lock.
    fn idle(&self) -> bool {
        Arc::strong_count(&self.block) == 1
    }
}

impl Carver {
    fn process() -> &'static Self {
        static CARVER: OnceLock<Carver> = OnceLock::new();
        CARVER.get_or_init(Self::default)
    }

    /// An entry's identity: its block's charge holds it, so a held block's
    /// key is never another entry's.
    fn key(entry: &Arc<dyn Entry>) -> usize {
        Arc::as_ptr(entry).cast::<()>() as usize
    }

    /// `entry`'s holder is gone: its idle block returns now, the free it
    /// makes inside the entry's change. A block with buffers returns as
    /// the last of them drops ([`PageRange`]).
    fn closed(&self, key: usize) {
        let idle = {
            let mut filling = self.filling.lock().expect("the carver's lock is never held across a panic");
            filling.get(&key).is_some_and(Filling::idle).then(|| filling.remove(&key))
        };
        drop(idle);
    }

    /// A range's handle on its block dropped, under the lock, so the
    /// count of handles is whole: where the entry's holder is gone
    /// already and the carver's idle block is all that is left of it, the
    /// block returns with this handle, inside this free; the entry's
    /// closing returns it otherwise ([`Self::closed`]).
    fn returned(&self, block: Arc<PageBlock>) {
        let key = Self::key(block.entry());
        let mut to_drop = None;
        {
            let mut filling = self
                .filling
                .lock()
                .expect("the carver's lock is never held across a panic");
            if filling
                .get(&key)
                .is_some_and(|held| Arc::ptr_eq(&held.block, &block))
            {
                if block.entry().closed() && Arc::strong_count(&block) == 2 {
                    to_drop = Some((filling.remove(&key), block));
                } else {
                    // `filling` holds another handle to `block` while the lock
                    // is held, so dropping `block` here only decrements the
                    // refcount (never running `PageBlock::drop`) and makes
                    // `Filling::idle()` visible before releasing the lock.
                    drop(block);
                }
            } else {
                to_drop = Some((None, block));
            }
        }
        drop(to_drop);
    }

    /// `bytes` (at most [`CARVED_LIMIT`], at least one byte's room) at
    /// `alignment` from `entry`'s filling block, a new one (of the larger of
    /// the request's whole pages and [`CARVED_BLOCK_PAGES`]) when it has no
    /// room. Where buffers keep the filling block, it stays the entry's
    /// filling block unless the new one has more room left, so a block a
    /// buffer fills alone never retires the room of one whose buffers keep
    /// it (the weights' 64 KiB blocks held 1.28 MB idle behind 128 and 160
    /// KiB buffers that each took a block of their own); an idle one, which
    /// returns whole as it is replaced, is replaced, so a buffer made and
    /// dropped with nothing beside it reuses its block.
    fn carve(&self, bytes: u64, alignment: u64, page: u64, entry: &Arc<dyn Entry>) -> Result<PageRange, ExecutionError> {
        let key = Self::key(entry);
        {
            let mut filling = self.filling.lock().expect("the carver's lock is never held across a panic");
            if let Some(current) = filling.get_mut(&key) {
                if current.idle() && current.used != 0 {
                    // Every byte of a buffer reads zero.
                    // In the block, which nothing else holds.
                    unsafe { std::ptr::write_bytes(current.block.base().as_ptr(), 0, current.used as usize) };
                    current.used = 0;
                }
                let offset = current.used.next_multiple_of(alignment);
                if offset + bytes.max(1) <= current.block.bytes() {
                    current.used = offset + bytes;
                    return Ok(PageRange { block: Some(current.block.clone()), offset, bytes });
                }
            }
        }
        let pages = bytes.max(1).div_ceil(page).max(CARVED_BLOCK_PAGES);
        let block = PageBlock::allocate(pages * page, entry)?;
        let room = |held: &Filling| held.block.bytes() - held.used;
        let fresh = Filling { block: block.clone(), used: bytes };
        let (first, discarded) = {
            let mut filling = self.filling.lock().expect("the carver's lock is never held across a panic");
            match filling.get(&key) {
                Some(current) if !current.idle() && room(current) >= room(&fresh) => (false, Some(fresh)),
                current => {
                    let first = current.is_none();
                    let replaced = filling.insert(key, fresh);
                    (first, replaced)
                }
            }
        };
        drop(discarded);
        // Run at once where the holder is gone already: the range below
        // keeps the block, which returns as it drops ([`Self::returned`]).
        if first {
            entry.on_close(Box::new(move || Self::process().closed(key)));
        }
        Ok(PageRange { block: Some(block), offset: 0, bytes })
    }
}

/// `len` bytes at `pointer` that `_owner` keeps alive.
struct BorrowedRegion {
    pointer: NonNull<u8>,
    len: u64,
    _owner: Arc<dyn std::any::Any + Send + Sync>,
}

// The bytes are the owner's, which is `Send + Sync`; every access goes
// through the raw address under the submission discipline documented at the
// module level, as for the heap's.
unsafe impl Send for BorrowedRegion {}
unsafe impl Sync for BorrowedRegion {}

/// One host allocation, shared by handle: what device work binds and the
/// host reads. The host writes only a [`WritableBuffer`], the form of the
/// memory this crate allocates; a buffer over borrowed read-only memory
/// ([`Buffer::borrowed`]) is never one, so it has no host write path.
#[derive(Clone)]
pub struct Buffer {
    inner: Arc<Allocation>,
}

/// A [`Buffer`] over memory this crate allocated, which the host also
/// writes.
#[derive(Clone)]
pub struct WritableBuffer(Buffer);

impl WritableBuffer {
    /// `bytes` at `alignment` (a power of two, at most the host page), and
    /// at least [`LEAST_ALIGNMENT`]: host pages of its own, every one backed and zero before it returns
    /// and charged whole to `entry` before they are allocated: the bytes in
    /// whole host pages, at least one, so an empty allocation still has a
    /// live address for typed native views, or, where they are at most
    /// [`CARVED_LIMIT`], a range of the entry's filling block ([`Carver`]). Returned to
    /// the OS when the last handle over the pages drops. Nothing is wired:
    /// the OS may compress or page it as any memory of the process.
    ///
    /// # Panics
    /// Where `alignment` is not a power of two dividing the host page: no
    /// profile asks for more than a page.
    pub fn new(bytes: u64, alignment: u64, entry: &Arc<dyn Entry>) -> Result<Self, ExecutionError> {
        let page = seismic_memory::host_page().map_err(allocation_error)?;
        assert!(
            alignment.is_power_of_two() && page % alignment == 0,
            "invariant violated: a CPU allocation aligned to {alignment} bytes, which a {page}-byte host page is not"
        );
        if bytes > CARVED_LIMIT {
            return Self::pages(bytes, entry);
        }
        let range = Carver::process().carve(bytes, alignment.max(LEAST_ALIGNMENT), page, entry)?;
        Ok(Self(Buffer { inner: Arc::new(Allocation::Carved(range)) }))
    }

    /// `bytes` in whole host pages of its own, at least one, never carved:
    /// at the page, every one backed and zero, charged whole to `entry`
    /// before they are allocated and returned to the OS as the last handle
    /// drops. What a buffer needing the page's alignment takes (a granule
    /// pool's block), whatever its size.
    pub fn pages(bytes: u64, entry: &Arc<dyn Entry>) -> Result<Self, ExecutionError> {
        let page = seismic_memory::host_page().map_err(allocation_error)?;
        let whole = bytes
            .max(1)
            .checked_next_multiple_of(page)
            .ok_or_else(|| allocation_error(AllocationFailure::Unrepresentable))?;
        let block = PageBlock::allocate(whole, entry)?;
        Ok(Self(Buffer { inner: Arc::new(Allocation::Whole { block, bytes }) }))
    }

    /// Copies `bytes` into the buffer at `offset`. The range lies inside the
    /// allocation: the runtime sizes every transfer from the schema, so an
    /// out-of-range transfer is a violated precondition of this wrapper
    /// (§13.3.3).
    pub fn write(&self, offset: u64, bytes: &[u8]) {
        let range = self.range(offset, bytes.len());
        // In-range by `range`; the source is a separate host slice.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data_pointer().add(range), bytes.len())
        };
    }
}

impl std::ops::Deref for WritableBuffer {
    type Target = Buffer;
    fn deref(&self) -> &Buffer {
        &self.0
    }
}

impl std::borrow::Borrow<Buffer> for WritableBuffer {
    fn borrow(&self) -> &Buffer {
        &self.0
    }
}

impl Buffer {
    /// A buffer over `len` bytes of host memory at `pointer`, which `owner`
    /// holds: no bytes are copied or allocated, and the host only reads
    /// them.
    ///
    /// # Safety
    /// The bytes are readable for as long as `owner` lives, and nothing
    /// writes the ones a launch binding the buffer reads while it runs.
    pub unsafe fn borrowed(pointer: NonNull<u8>, len: u64, owner: Arc<dyn std::any::Any + Send + Sync>) -> Self {
        Self {
            inner: Arc::new(Allocation::Borrowed(BorrowedRegion { pointer, len, _owner: owner })),
        }
    }

    /// Logical bytes.
    pub fn len(&self) -> u64 {
        match &*self.inner {
            Allocation::Whole { bytes, .. } => *bytes,
            Allocation::Carved(range) => range.bytes,
            Allocation::Borrowed(region) => region.len,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The host address of byte 0. Valid while any handle is alive.
    pub fn data_pointer(&self) -> *mut u8 {
        match &*self.inner {
            Allocation::Whole { block, .. } => block.base().as_ptr(),
            // In the block by construction.
            Allocation::Carved(range) => unsafe { range.block().base().as_ptr().add(range.offset as usize) },
            Allocation::Borrowed(region) => region.pointer.as_ptr(),
        }
    }

    /// Copies bytes out of the buffer at `offset` (same precondition as
    /// [`WritableBuffer::write`]).
    pub fn read(&self, offset: u64, into: &mut [u8]) {
        let range = self.range(offset, into.len());
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.data_pointer().add(range),
                into.as_mut_ptr(),
                into.len(),
            )
        };
    }

    fn range(&self, offset: u64, len: usize) -> usize {
        let end = offset.checked_add(len as u64);
        match end {
            Some(end) if end <= self.len() => offset as usize,
            _ => panic!(
                "Buffer precondition violated: transfer of {len} bytes at offset {offset} exceeds the {}-byte allocation",
                self.len()
            ),
        }
    }
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Buffer")
            .field("bytes", &self.len())
            .finish()
    }
}
